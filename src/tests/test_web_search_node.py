"""What `WebSearchNode` returns for the sources it summarizes.

A local server answers in place of the provider, and a stub in place of the web
search. Nothing is sent to OpenRouter, to OpenAI or to Tavily. The message's
content is a string on the first provider and a list of blocks on the second.
"""
import asyncio
import json
import re
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import NamedTuple

import pytest
from pydantic import BaseModel, SecretStr

from ai_common import CfgBase, SearchQuery, TavilySearchCategory, TavilySearchDepth
from ai_common.components import WebSearchNode
from ai_common.enums import LlmServers, ModelNames

_SUMMARY = 'Agentic RAG lets the model decide what to retrieve.'
_REASONING = 'Thinking about the source.'

# Different numbers, so that one count given for the other shows.
_INPUT_TOKENS = 321
_OUTPUT_TOKENS = 54

_READ_SOURCE = {
    'title': 'A page that was read',
    'content': 'The snippet of the page that was read.',
    'raw_content': 'The whole text of the page that was read.',
    'score': 0.9,
}
# The search gives no raw content for a page it could not read.
_UNREAD_SOURCE = {
    'title': 'A page that was not read',
    'content': 'The snippet of the page that was not read.',
    'raw_content': None,
    'score': 0.4,
}


class Configuration(CfgBase):
    """The search settings, which `run_async()` imports from this module."""
    search_category: TavilySearchCategory = TavilySearchCategory.GENERAL
    search_depth: TavilySearchDepth = TavilySearchDepth.BASIC
    chunks_per_source: int = 3
    number_of_days_back: int = 30
    max_results_per_query: int = 2
    max_tokens_per_source: int = 5000
    include_images: bool = False
    include_image_descriptions: bool = False
    include_favicon: bool = False


class _State(BaseModel):
    topic: str
    search_queries: list[SearchQuery]
    token_usage: dict[ModelNames, dict[str, int]]
    steps: list[str] = []
    source_str: str = ''
    unique_sources: dict = {}


def _openrouter_response():
    return {
        'id': 'gen-1',
        'object': 'chat.completion',
        'created': 0,
        'model': 'deepseek/deepseek-v3.2',
        'system_fingerprint': None,
        'choices': [{
            'index': 0,
            'finish_reason': 'stop',
            'message': {'role': 'assistant', 'content': _SUMMARY},
        }],
        'usage': {
            'prompt_tokens': _INPUT_TOKENS,
            'completion_tokens': _OUTPUT_TOKENS,
            'total_tokens': _INPUT_TOKENS + _OUTPUT_TOKENS,
        },
    }


def _openai_response():
    reasoning = {
        'type': 'reasoning',
        'id': 'rs_1',
        'summary': [{'type': 'summary_text', 'text': _REASONING}],
    }
    message = {
        'type': 'message',
        'id': 'msg_1',
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'output_text', 'text': _SUMMARY, 'annotations': []}],
    }
    return {
        'id': 'resp_1',
        'object': 'response',
        'created_at': 0,
        'status': 'completed',
        'model': 'gpt-5.1',
        'output': [reasoning, message],
        'parallel_tool_calls': True,
        'tool_choice': 'auto',
        'tools': [],
        'usage': {
            'input_tokens': _INPUT_TOKENS,
            'input_tokens_details': {'cached_tokens': 0},
            'output_tokens': _OUTPUT_TOKENS,
            'output_tokens_details': {'reasoning_tokens': 0},
            'total_tokens': _INPUT_TOKENS + _OUTPUT_TOKENS,
        },
    }


class _Provider(NamedTuple):
    model_name: ModelNames
    model_provider: LlmServers
    # Builds what the provider answers.
    response: Callable[[], dict]


_PROVIDERS = {
    'OpenRouter': _Provider(ModelNames.DEEPSEEK_V_3_2, LlmServers.OPENROUTER, _openrouter_response),
    'OpenAI': _Provider(ModelNames.GPT_5_1, LlmServers.OPENAI, _openai_response),
}


@pytest.fixture
def server():
    """A local server that keeps each request and answers it with `server.response`."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = self.rfile.read(int(self.headers['Content-Length']))
            self.server.requests.append(json.loads(request))
            body = json.dumps(self.server.response).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        server.requests = []
        server.url = f'http://127.0.0.1:{server.server_port}'
        # The default poll interval would add half a second to each test.
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        yield server
        server.shutdown()


def _node(server, provider):
    model_name, model_provider, _ = _PROVIDERS[provider]
    return WebSearchNode(
        web_search_api_key=SecretStr('tvly-test'),
        model_params={
            'model': model_name,
            'model_provider': model_provider,
            'api_key': SecretStr('sk-test'),
            'model_args': {'base_url': server.url},
        },
        configuration_module_prefix=__name__,
    )


def _summarize(server, provider, source):
    node = _node(server, provider)
    return asyncio.run(node.summarize_source(topic='agentic RAG', source_dict=source))


_SUMMARIZED = {
    'content': _SUMMARY,
    'token_usage': {'input_tokens': _INPUT_TOKENS, 'output_tokens': _OUTPUT_TOKENS},
}


@pytest.mark.parametrize('provider', _PROVIDERS)
def test_returns_the_summary_as_text_and_the_token_usage(server, provider):
    server.response = _PROVIDERS[provider].response()

    assert _summarize(server, provider, _READ_SOURCE) == _SUMMARIZED


@pytest.mark.parametrize('provider', _PROVIDERS)
def test_usage_is_read_when_the_response_names_another_model(server, provider):
    # A provider may answer with a dated name, which is not the one requested.
    server.response = _PROVIDERS[provider].response()
    server.response['model'] += '-2025-11-13'

    assert _summarize(server, provider, _READ_SOURCE) == _SUMMARIZED


@pytest.mark.parametrize('provider', _PROVIDERS)
def test_a_response_without_usage_is_refused(server, provider):
    model_name, _, response = _PROVIDERS[provider]
    server.response = response()
    del server.response['usage']

    with pytest.raises(ValueError, match=f'{re.escape(model_name.value)}.*no token usage'):
        _summarize(server, provider, _READ_SOURCE)


def test_a_source_without_raw_content_keeps_its_own_content(server):
    result = _summarize(server, 'OpenAI', _UNREAD_SOURCE)

    assert result == {
        'content': _UNREAD_SOURCE['content'],
        'token_usage': {'input_tokens': 0, 'output_tokens': 0},
    }
    assert server.requests == []


def _search(server, sources):
    """Run `run_async()` over `sources`, keyed by URL, in place of a web search."""
    class Search:
        async def search(self, **kwargs):
            return sources

    node = _node(server, 'OpenAI')
    node.web_search = Search()
    state = _State(
        topic='agentic RAG',
        search_queries=[SearchQuery(search_query='agentic RAG survey')],
        token_usage={ModelNames.GPT_5_1: {'input_tokens': 1000, 'output_tokens': 2000}},
    )
    return asyncio.run(node.run_async(state, {'configurable': {'thread_id': 'thread'}}))


def test_run_async_keeps_text_only_and_adds_up_the_token_usage(server):
    server.response = _openai_response()

    state = _search(server, {'https://read.example': _READ_SOURCE, 'https://unread.example': _UNREAD_SOURCE})

    assert state.unique_sources == {
        'https://read.example': {'title': _READ_SOURCE['title'], 'content': _SUMMARY, 'score': 0.9},
        'https://unread.example': {
            'title': _UNREAD_SOURCE['title'],
            'content': _UNREAD_SOURCE['content'],
            'score': 0.4,
        },
    }
    for content in (_SUMMARY, _UNREAD_SOURCE['content']):
        assert f'Most relevant content from source:\n{content}\n==' in state.source_str
    assert _REASONING not in state.source_str
    assert state.token_usage[ModelNames.GPT_5_1] == {
        'input_tokens': 1000 + _INPUT_TOKENS,
        'output_tokens': 2000 + _OUTPUT_TOKENS,
    }


def test_run_async_fails_when_a_response_has_no_usage(server):
    server.response = _openai_response()
    del server.response['usage']

    with pytest.raises(ValueError, match=f'{re.escape(ModelNames.GPT_5_1.value)}.*no token usage'):
        _search(server, {'https://read.example': _READ_SOURCE, 'https://unread.example': _UNREAD_SOURCE})
