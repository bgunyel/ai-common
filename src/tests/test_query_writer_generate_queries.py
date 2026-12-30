"""What `QueryWriter.generate_queries()` sends, and what it returns.

A local server answers in place of the provider. Nothing is sent to OpenRouter or
to OpenAI. The message's content is a string on the first and a list of blocks on
the second.
"""
import asyncio
import datetime
import itertools
import json
import re
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import NamedTuple

import pytest
from pydantic import SecretStr

from ai_common import SearchQuery
from ai_common.components import QueryWriter
from ai_common.enums import LlmServers, ModelNames
from openai_stream import event_stream
from refusal_shapes import ANSWER, EMPTY, NO_FINAL_ANSWER, ROWS, response_output

_QUERIES = [
    {'search_query': 'agentic RAG survey', 'aspect': 'overview', 'rationale': 'to start broad'},
    {'search_query': 'agentic RAG benchmarks', 'aspect': 'evaluation', 'rationale': 'to compare'},
]
_ANSWER = json.dumps({'queries': _QUERIES})
_COMMENTARY = 'I will write two queries.'

# Different numbers, so that one count given for the other shows.
_INPUT_TOKENS = 321
_OUTPUT_TOKENS = 54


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
            'message': {'role': 'assistant', 'content': _ANSWER},
        }],
        'usage': {
            'prompt_tokens': _INPUT_TOKENS,
            'completion_tokens': _OUTPUT_TOKENS,
            'total_tokens': _INPUT_TOKENS + _OUTPUT_TOKENS,
        },
    }


_REASONING_ITEM = {
    'type': 'reasoning',
    'id': 'rs_1',
    'summary': [{'type': 'summary_text', 'text': 'Thinking about the queries.'}],
}


_MESSAGE_NUMBERS = itertools.count(1)


def _message_item(*texts, phase=None):
    """One message of an OpenAI response, with a text block for each of `texts`."""
    item = {
        'type': 'message',
        'id': f'msg_{next(_MESSAGE_NUMBERS)}',
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'output_text', 'text': text, 'annotations': []} for text in texts],
    }
    return item if phase is None else {**item, 'phase': phase}


_REFUSAL_ITEM = {
    **_message_item(phase='final_answer'),
    'content': [{'type': 'refusal', 'refusal': 'I cannot help with that.'}],
}


def _openai_response(*output):
    """An OpenAI response holding `output`, or the answer alone when that is left out."""
    return {
        'id': 'resp_1',
        'object': 'response',
        'created_at': 0,
        'status': 'completed',
        'model': 'gpt-5.1',
        'output': list(output) or [_message_item(_ANSWER)],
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
    # Reads, from a request, the messages and the answer format asked for.
    asked: Callable[[dict], tuple[list, dict]]


_PROVIDERS = {
    'OpenRouter': _Provider(
        ModelNames.DEEPSEEK_V_3_2,
        LlmServers.OPENROUTER,
        _openrouter_response,
        lambda request: (request['messages'], request['response_format']),
    ),
    'OpenAI': _Provider(
        ModelNames.GPT_5_1,
        LlmServers.OPENAI,
        _openai_response,
        lambda request: (request['input'], request['text']['format']),
    ),
}


@pytest.fixture
def server():
    """A local server that keeps each request and answers it with `server.response`."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = self.rfile.read(int(self.headers['Content-Length']))
            request = json.loads(request)
            self.server.requests.append(request)
            if request.get('stream'):
                content_type, body = 'text/event-stream', event_stream(self.server.response)
            else:
                content_type, body = 'application/json', json.dumps(self.server.response).encode()
            self.send_response(200)
            self.send_header('Content-Type', content_type)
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


def _generate(server, provider, **model_args):
    model_name, model_provider, *_ = _PROVIDERS[provider]
    query_writer = QueryWriter(
        model_params={
            'model': model_name,
            'model_provider': model_provider,
            'api_key': SecretStr('sk-test'),
            'model_args': {'base_url': server.url, **model_args},
        },
        configuration_module_prefix='unused',
    )
    return asyncio.run(query_writer.generate_queries(topic='agentic RAG', number_of_queries=2))


def _assert_queries_and_usage(result):
    assert result == {
        'search_queries': [SearchQuery(**query) for query in _QUERIES],
        'token_usage': {'input_tokens': _INPUT_TOKENS, 'output_tokens': _OUTPUT_TOKENS},
    }


@pytest.mark.parametrize('provider', _PROVIDERS)
def test_asks_for_queries_on_the_topic_as_a_json_object(server, provider):
    server.response = _PROVIDERS[provider].response()
    # The date before and after, for a run that passes midnight.
    before = datetime.date.today()
    _generate(server, provider)
    after = datetime.date.today()

    [request] = server.requests
    [message], answer_format = _PROVIDERS[provider].asked(request)
    assert message['role'] == 'user'
    assert 'agentic RAG' in message['content']
    assert 'exactly 2 queries' in message['content']
    assert any(day.isoformat() in message['content'] for day in (before, after))
    assert answer_format == {'type': 'json_object'}


@pytest.mark.parametrize('provider', _PROVIDERS)
def test_returns_the_queries_and_the_token_usage(server, provider):
    server.response = _PROVIDERS[provider].response()

    _assert_queries_and_usage(_generate(server, provider))


@pytest.mark.parametrize('provider', _PROVIDERS)
def test_usage_is_read_when_the_response_names_another_model(server, provider):
    # A provider may answer with a dated name, which is not the one requested.
    server.response = _PROVIDERS[provider].response()
    server.response['model'] += '-2025-11-13'

    _assert_queries_and_usage(_generate(server, provider))


def test_reasoning_before_the_text_is_left_out(server):
    server.response = _openai_response(_REASONING_ITEM, _message_item(_ANSWER))

    _assert_queries_and_usage(_generate(server, 'OpenAI'))


@pytest.mark.parametrize('provider', _PROVIDERS)
def test_a_response_without_usage_is_refused(server, provider):
    model_name, _, response, _ = _PROVIDERS[provider]
    server.response = response()
    del server.response['usage']

    with pytest.raises(ValueError, match=f'{re.escape(model_name.value)}.*no token usage'):
        _generate(server, provider)


_HALVES = (_ANSWER[:20], _ANSWER[20:])
_COMMENTARY_HALVES = (_COMMENTARY[:10], _COMMENTARY[10:])

# The ways in which a response reaches LangChain's message. A streamed one gives a
# message's `phase` on its first text block only.
_TRANSPORTS = [
    pytest.param({}, id='whole'),
    pytest.param({'streaming': True}, id='streamed'),
    pytest.param({'output_version': 'v1'}, id='whole, v1'),
    pytest.param({'streaming': True, 'output_version': 'v1'}, id='streamed, v1'),
]


@pytest.mark.parametrize('output', [
    [
        _message_item(_COMMENTARY, phase='commentary'),
        _message_item(_ANSWER, phase='final_answer'),
    ],
    [
        _REASONING_ITEM,
        _message_item(_COMMENTARY, phase='commentary'),
        _message_item(_ANSWER, phase='final_answer'),
    ],
    [
        _message_item(_COMMENTARY, phase='a_phase_added_later'),
        _message_item(_ANSWER, phase='final_answer'),
    ],
    [_message_item(*_HALVES, phase='final_answer')],
    [_message_item(*_HALVES)],
    [
        _message_item(*_COMMENTARY_HALVES, phase='commentary'),
        _message_item(*_HALVES, phase='final_answer'),
    ],
    [
        _message_item(*_COMMENTARY_HALVES, phase='commentary'),
        _message_item(*_HALVES),
    ],
], ids=['commentary', 'reasoning, commentary', 'unknown phase', 'split final answer',
        'split answer without a phase', 'split commentary',
        'split commentary, answer without a phase'])
@pytest.mark.parametrize('transport', _TRANSPORTS)
def test_reads_the_queries_from_the_final_answer(server, transport, output):
    server.response = _openai_response(*output)

    _assert_queries_and_usage(_generate(server, 'OpenAI', **transport))

    [request] = server.requests
    assert request.get('stream', False) == transport.get('streaming', False)


# The second and third commentary would parse, and give queries: in the third, the
# second block does.
@pytest.mark.parametrize('commentary', [
    (_COMMENTARY,), (_ANSWER,), (_COMMENTARY, _ANSWER),
], ids=['plain text', 'valid JSON', 'valid JSON in a second block'])
@pytest.mark.parametrize('transport', _TRANSPORTS)
def test_a_response_with_commentary_and_no_final_answer_is_refused(server, transport, commentary):
    server.response = _openai_response(_message_item(*commentary, phase='commentary'))

    # The message is matched because a `JSONDecodeError` is a `ValueError` too.
    with pytest.raises(ValueError, match=f'{re.escape(ModelNames.GPT_5_1.value)}.*no final answer'):
        _generate(server, 'OpenAI', **transport)


@pytest.mark.parametrize('output', [
    [_message_item()],
    [_REASONING_ITEM],
    [_REFUSAL_ITEM],
], ids=['an empty message', 'only reasoning', 'only a refusal'])
@pytest.mark.parametrize('transport', _TRANSPORTS)
def test_a_response_without_text_does_not_parse(server, transport, output):
    server.response = _openai_response(*output)

    with pytest.raises(json.JSONDecodeError):
        _generate(server, 'OpenAI', **transport)


@pytest.mark.parametrize('items, expected', ROWS)
@pytest.mark.parametrize('transport', _TRANSPORTS)
def test_each_row_of_issue_96_reads_the_same_streamed(server, transport, items, expected):
    server.response = _openai_response(*response_output(items, _ANSWER, _COMMENTARY))

    if expected == ANSWER:
        _assert_queries_and_usage(_generate(server, 'OpenAI', **transport))
    elif expected == EMPTY:
        with pytest.raises(json.JSONDecodeError):
            _generate(server, 'OpenAI', **transport)
    else:
        assert expected == NO_FINAL_ANSWER
        # The message is matched because a `JSONDecodeError` is a `ValueError` too.
        with pytest.raises(ValueError, match=f'{re.escape(ModelNames.GPT_5_1.value)}.*no final answer'):
            _generate(server, 'OpenAI', **transport)


def test_a_response_with_no_output_does_not_parse(server):
    server.response = {**_openai_response(), 'output': []}

    with pytest.raises(json.JSONDecodeError):
        _generate(server, 'OpenAI')


def test_missing_usage_is_reported_before_a_missing_final_answer(server):
    server.response = _openai_response(_message_item(_COMMENTARY, phase='commentary'))
    del server.response['usage']

    with pytest.raises(ValueError, match='no token usage'):
        _generate(server, 'OpenAI')
