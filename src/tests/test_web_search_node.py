"""What `WebSearchNode` sends for its sources, what it returns, and how it is called.

A local server answers in place of the provider. In place of the web search there
is a stub, or Tavily's own client pointed at that server. Nothing is sent to
OpenRouter, to OpenAI or to Tavily. The message's content is a string on the first
provider and a list of blocks on the second.
"""
import asyncio
import gc
import itertools
import json
import re
import threading
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import NamedTuple

import pytest
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, SecretStr
from tavily import AsyncTavilyClient

from ai_common import CfgBase, SearchQuery, TavilySearchCategory, TavilySearchDepth
from ai_common.components import WebSearchNode
from ai_common.enums import LlmServers, ModelNames
from openai_stream import event_stream
from refusal_shapes import ANSWER, EMPTY, NO_FINAL_ANSWER, ROWS, response_output

_TOPIC = 'agentic RAG'
_SUMMARY = 'Agentic RAG lets the model decide what to retrieve.'
_SECOND_SUMMARY = 'A reranker orders what was retrieved.'
_REASONING = 'Thinking about the source.'
_COMMENTARY = 'I will summarize the source.'

# Different numbers, so that one count given for the other shows.
_INPUT_TOKENS = 321
_OUTPUT_TOKENS = 54
_SECOND_INPUT_TOKENS = 40
_SECOND_OUTPUT_TOKENS = 7

_READ_SOURCE = {
    'title': 'A page that was read',
    'content': 'The snippet of the page that was read.',
    'raw_content': 'The whole text of the page that was read.',
    'score': 0.9,
}
_SECOND_READ_SOURCE = {
    'title': 'Another page that was read',
    'content': 'The snippet of the other page that was read.',
    'raw_content': 'The whole text of the other page that was read.',
    'score': 0.7,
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


_REASONING_ITEM = {
    'type': 'reasoning',
    'id': 'rs_1',
    'summary': [{'type': 'summary_text', 'text': _REASONING}],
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


def _openai_response(summary=_SUMMARY, input_tokens=_INPUT_TOKENS, output_tokens=_OUTPUT_TOKENS,
                     output=None):
    """An OpenAI response holding `output`, or reasoning and `summary` without one."""
    if output is None:
        output = [_REASONING_ITEM, _message_item(summary)]
    return {
        'id': 'resp_1',
        'object': 'response',
        'created_at': 0,
        'status': 'completed',
        'model': 'gpt-5.1',
        'output': output,
        'parallel_tool_calls': True,
        'tool_choice': 'auto',
        'tools': [],
        'usage': {
            'input_tokens': input_tokens,
            'input_tokens_details': {'cached_tokens': 0},
            'output_tokens': output_tokens,
            'output_tokens_details': {'reasoning_tokens': 0},
            'total_tokens': input_tokens + output_tokens,
        },
    }


class _Provider(NamedTuple):
    model_name: ModelNames
    model_provider: LlmServers
    # Builds what the provider answers.
    response: Callable[[], dict]
    # Reads, from a request, the messages sent to the model.
    messages: Callable[[dict], list]


_PROVIDERS = {
    'OpenRouter': _Provider(
        ModelNames.DEEPSEEK_V_3_2,
        LlmServers.OPENROUTER,
        _openrouter_response,
        lambda request: request['messages'],
    ),
    'OpenAI': _Provider(
        ModelNames.GPT_5_1,
        LlmServers.OPENAI,
        _openai_response,
        lambda request: request['input'],
    ),
}


@contextmanager
def _serve(protocol):
    """A local server that keeps each request and answers it with `server.response`.

    That is the response's body, or a function that builds it from the request.
    `server.connections` holds, for each request, the connection it came on.
    """
    class Handler(BaseHTTPRequestHandler):
        protocol_version = protocol
        # Ends the thread of a connection that is kept open and left idle.
        timeout = 30

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            self.server.requests.append(request)
            self.server.connections.append(self.client_address)
            response = self.server.response
            if callable(response):
                response = response(request)
            if request.get('stream'):
                content_type, body = 'text/event-stream', event_stream(response)
            else:
                content_type, body = 'application/json', json.dumps(response).encode()
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        server.requests = []
        server.connections = []
        server.url = f'http://127.0.0.1:{server.server_port}'
        # The default poll interval would add half a second to each test.
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        yield server
        server.shutdown()


@pytest.fixture
def server():
    """A server that closes each connection after its answer."""
    with _serve('HTTP/1.0') as server:
        yield server


@pytest.fixture
def keep_alive_server():
    """A server that keeps each connection open.

    Only a connection that is still open ties a client to its event loop, so a
    call from a second loop fails against this server and not against `server`.
    """
    with _serve('HTTP/1.1') as server:
        yield server


def _node(server, provider, **model_args):
    model_name, model_provider, *_ = _PROVIDERS[provider]
    return WebSearchNode(
        web_search_api_key=SecretStr('tvly-test'),
        model_params={
            'model': model_name,
            'model_provider': model_provider,
            'api_key': SecretStr('sk-test'),
            'model_args': {'base_url': server.url, **model_args},
        },
        configuration_module_prefix=__name__,
    )


def _summarize(server, provider, source, **model_args):
    node = _node(server, provider, **model_args)
    return asyncio.run(node.summarize_source(topic=_TOPIC, source_dict=source))


_SUMMARIZED = {
    'content': _SUMMARY,
    'token_usage': {'input_tokens': _INPUT_TOKENS, 'output_tokens': _OUTPUT_TOKENS},
}


@pytest.mark.parametrize('provider', _PROVIDERS)
def test_asks_for_a_summary_of_the_raw_content_up_to_the_limit(server, provider):
    server.response = _PROVIDERS[provider].response()
    # One character longer than what is sent. The last character that is sent
    # and the one that is not are unlike, so a cut one off either way shows.
    sent = 'a' * 102_399 + 'b'

    _summarize(server, provider, {**_READ_SOURCE, 'raw_content': sent + 'c'})

    [request] = server.requests
    [message] = _PROVIDERS[provider].messages(request)
    assert message['role'] == 'user'
    assert _TOPIC in message['content']
    assert sent in message['content']
    assert sent + 'c' not in message['content']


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
    model_name, _, response, _ = _PROVIDERS[provider]
    server.response = response()
    del server.response['usage']

    with pytest.raises(ValueError, match=f'{re.escape(model_name.value)}.*no token usage'):
        _summarize(server, provider, _READ_SOURCE)


_HALVES = (_SUMMARY[:20], _SUMMARY[20:])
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
        _message_item(_SUMMARY, phase='final_answer'),
    ],
    [
        _REASONING_ITEM,
        _message_item(_COMMENTARY, phase='commentary'),
        _message_item(_SUMMARY, phase='final_answer'),
    ],
    [
        _message_item(_COMMENTARY, phase='a_phase_added_later'),
        _message_item(_SUMMARY, phase='final_answer'),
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
def test_the_summary_is_the_final_answer(server, transport, output):
    server.response = _openai_response(output=output)

    assert _summarize(server, 'OpenAI', _READ_SOURCE, **transport) == _SUMMARIZED

    [request] = server.requests
    assert request.get('stream', False) == transport.get('streaming', False)


@pytest.mark.parametrize('commentary', [(_COMMENTARY,), _COMMENTARY_HALVES],
                         ids=['one block', 'split'])
@pytest.mark.parametrize('transport', _TRANSPORTS)
def test_a_response_with_commentary_and_no_final_answer_is_refused(server, transport, commentary):
    server.response = _openai_response(output=[_message_item(*commentary, phase='commentary')])

    with pytest.raises(ValueError, match=f'{re.escape(ModelNames.GPT_5_1.value)}.*no final answer'):
        _summarize(server, 'OpenAI', _READ_SOURCE, **transport)


class _GraphState(BaseModel):
    content: str = ''


async def _run_as_messages(graph):
    """The graph's final state, from a run that also streams the model's messages."""
    state = None
    async for mode, chunk in graph.astream(_GraphState(), stream_mode=['messages', 'values']):
        if mode == 'values':
            state = chunk
    return state


async def _run_as_events(graph):
    """The graph's final state, from a run that reports its events."""
    async for event in graph.astream_events(_GraphState(), version='v2'):
        if event['event'] == 'on_chain_end' and not event['parent_ids']:
            state = event['data']['output']
    return state


# Both make the model stream its response, though `streaming` is not set.
@pytest.mark.parametrize('run', [_run_as_messages, _run_as_events],
                         ids=['stream_mode messages', 'astream_events'])
def test_the_summary_is_the_final_answer_in_a_graph_that_streams(server, run):
    server.response = _openai_response(output=[
        _message_item(*_COMMENTARY_HALVES, phase='commentary'),
        _message_item(_SUMMARY, phase='final_answer'),
    ])
    node = _node(server, 'OpenAI')

    async def summarize(state: _GraphState):
        summary = await node.summarize_source(topic=_TOPIC, source_dict=_READ_SOURCE)
        return {'content': summary['content']}

    builder = StateGraph(_GraphState)
    builder.add_node('summarize', summarize)
    builder.add_edge(START, 'summarize')
    builder.add_edge('summarize', END)

    state = asyncio.run(run(builder.compile()))

    assert state['content'] == _SUMMARY
    [request] = server.requests
    assert request['stream'] is True


@pytest.mark.parametrize('output', [
    [],
    [_message_item()],
    [_REASONING_ITEM],
    [_REFUSAL_ITEM],
], ids=['no output', 'an empty message', 'only reasoning', 'only a refusal'])
@pytest.mark.parametrize('transport', _TRANSPORTS)
def test_a_response_without_text_gives_an_empty_summary(server, transport, output):
    server.response = _openai_response(output=output)

    result = _summarize(server, 'OpenAI', _READ_SOURCE, **transport)

    assert result == {**_SUMMARIZED, 'content': ''}


@pytest.mark.parametrize('items, expected', ROWS)
@pytest.mark.parametrize('transport', _TRANSPORTS)
def test_each_row_of_issue_96_reads_the_same_streamed(server, transport, items, expected):
    server.response = _openai_response(output=response_output(items, _SUMMARY, _COMMENTARY))

    if expected == NO_FINAL_ANSWER:
        with pytest.raises(ValueError, match=f'{re.escape(ModelNames.GPT_5_1.value)}.*no final answer'):
            _summarize(server, 'OpenAI', _READ_SOURCE, **transport)
        return

    result = _summarize(server, 'OpenAI', _READ_SOURCE, **transport)

    assert result == {**_SUMMARIZED, 'content': {ANSWER: _SUMMARY, EMPTY: ''}[expected]}


def test_missing_usage_is_reported_before_a_missing_final_answer(server):
    server.response = _openai_response(output=[_message_item(_COMMENTARY, phase='commentary')])
    del server.response['usage']

    with pytest.raises(ValueError, match='no token usage'):
        _summarize(server, 'OpenAI', _READ_SOURCE)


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
        topic=_TOPIC,
        search_queries=[SearchQuery(search_query='retrieval survey')],
        token_usage={ModelNames.GPT_5_1: {'input_tokens': 1000, 'output_tokens': 2000}},
    )
    return asyncio.run(node.run_async(state, {'configurable': {'thread_id': 'thread'}}))


# The unread source is between the two that are read.
_SOURCES = {
    'https://read.example': _READ_SOURCE,
    'https://unread.example': _UNREAD_SOURCE,
    'https://second.example': _SECOND_READ_SOURCE,
}


def _asks_about_the_second_source(request):
    [message] = _PROVIDERS['OpenAI'].messages(request)
    return _SECOND_READ_SOURCE['raw_content'] in message['content']


def _answer_each_source(request):
    """A summary and token counts that differ between the two read sources."""
    if _asks_about_the_second_source(request):
        return _openai_response(_SECOND_SUMMARY, _SECOND_INPUT_TOKENS, _SECOND_OUTPUT_TOKENS)
    return _openai_response()


def test_run_async_keeps_each_summary_as_text_and_adds_up_the_token_usage(server):
    server.response = _answer_each_source

    state = _search(server, _SOURCES)

    contents = {
        'https://read.example': _SUMMARY,
        'https://unread.example': _UNREAD_SOURCE['content'],
        'https://second.example': _SECOND_SUMMARY,
    }
    assert state.unique_sources == {
        url: {'title': _SOURCES[url]['title'], 'content': content, 'score': _SOURCES[url]['score']}
        for url, content in contents.items()
    }
    for content in contents.values():
        assert f'Most relevant content from source:\n{content}\n==' in state.source_str
    assert _REASONING not in state.source_str
    assert state.token_usage[ModelNames.GPT_5_1] == {
        'input_tokens': 1000 + _INPUT_TOKENS + _SECOND_INPUT_TOKENS,
        'output_tokens': 2000 + _OUTPUT_TOKENS + _SECOND_OUTPUT_TOKENS,
    }
    # One request for each read source, each about the topic.
    assert len(server.requests) == 2
    for request in server.requests:
        [message] = _PROVIDERS['OpenAI'].messages(request)
        assert _TOPIC in message['content']


def test_run_async_keeps_no_commentary(server):
    server.response = _openai_response(output=[
        _message_item(_COMMENTARY, phase='commentary'),
        _message_item(_SUMMARY, phase='final_answer'),
    ])

    state = _search(server, _SOURCES)

    assert state.unique_sources['https://read.example']['content'] == _SUMMARY
    assert _COMMENTARY not in str(state.unique_sources)
    assert _COMMENTARY not in state.source_str


def test_run_async_fails_when_one_response_of_two_has_no_final_answer(server):
    def answer(request):
        if _asks_about_the_second_source(request):
            return _openai_response(output=[_message_item(_COMMENTARY, phase='commentary')])
        return _openai_response()

    server.response = answer

    with pytest.raises(ValueError, match=f'{re.escape(ModelNames.GPT_5_1.value)}.*no final answer'):
        _search(server, _SOURCES)


def test_run_async_fails_when_one_response_of_two_has_no_usage(server):
    def answer(request):
        response = _answer_each_source(request)
        if _asks_about_the_second_source(request):
            del response['usage']
        return response

    server.response = answer

    with pytest.raises(ValueError, match=f'{re.escape(ModelNames.GPT_5_1.value)}.*no token usage'):
        _search(server, _SOURCES)


def _node_that_searches(server, provider):
    """A node whose model and Tavily client both send to `server`."""
    def answer(request):
        if 'query' in request:
            results = [{'url': url, **source} for url, source in _SOURCES.items()]
            return {'query': request['query'], 'results': results}
        return _PROVIDERS[provider].response()

    server.response = answer
    node = _node(server, provider)
    node.web_search.client = AsyncTavilyClient(api_key='tvly-test', api_base_url=server.url)
    return node


def _new_state(provider):
    return _State(
        topic=_TOPIC,
        search_queries=[SearchQuery(search_query='retrieval survey')],
        token_usage={_PROVIDERS[provider].model_name: {'input_tokens': 0, 'output_tokens': 0}},
    )


_CONFIG = {'configurable': {'thread_id': 'thread'}}


async def _run_async(node, provider):
    # The time limit makes a call that hangs fail instead.
    return await asyncio.wait_for(node.run_async(_new_state(provider), _CONFIG), timeout=30)


def _assert_summarized(state, provider):
    assert {url: source['content'] for url, source in state.unique_sources.items()} == {
        'https://read.example': _SUMMARY,
        'https://unread.example': _UNREAD_SOURCE['content'],
        'https://second.example': _SUMMARY,
    }
    assert state.token_usage[_PROVIDERS[provider].model_name] == {
        'input_tokens': 2 * _INPUT_TOKENS,
        'output_tokens': 2 * _OUTPUT_TOKENS,
    }


@pytest.mark.parametrize('provider', _PROVIDERS)
def test_run_async_works_again_and_again_on_one_node_in_one_event_loop(keep_alive_server, provider):
    node = _node_that_searches(keep_alive_server, provider)

    async def three_calls():
        return [await _run_async(node, provider) for _ in range(3)]

    for state in asyncio.run(three_calls()):
        _assert_summarized(state, provider)

    # For each call, one search and two summaries.
    assert len(keep_alive_server.requests) == 9
    # Both clients kept their connections open between the calls: the three searches
    # came on one, and the six summaries, two at a time, on no more than two.
    searches, summaries = set(), set()
    for request, connection in zip(keep_alive_server.requests, keep_alive_server.connections):
        (searches if 'query' in request else summaries).add(connection)
    assert len(searches) == 1
    assert len(summaries) <= 2


@pytest.mark.parametrize('provider', _PROVIDERS)
def test_run_async_works_on_a_new_node_in_each_event_loop(keep_alive_server, provider):
    for _ in range(3):
        node = _node_that_searches(keep_alive_server, provider)
        _assert_summarized(asyncio.run(_run_async(node, provider)), provider)

    # A retry would hide a connection left over from an earlier loop, and add a request.
    assert len(keep_alive_server.requests) == 9


@pytest.mark.parametrize('provider', _PROVIDERS)
def test_run_async_works_in_calls_at_the_same_time_on_one_node(keep_alive_server, provider):
    node = _node_that_searches(keep_alive_server, provider)

    async def three_calls_at_once():
        return await asyncio.gather(*[_run_async(node, provider) for _ in range(3)])

    for state in asyncio.run(three_calls_at_once()):
        _assert_summarized(state, provider)

    assert len(keep_alive_server.requests) == 9


def test_run_is_refused_on_the_first_call(keep_alive_server, monkeypatch):
    node = _node_that_searches(keep_alive_server, 'OpenAI')
    # Run now what earlier tests left to be finalized: a finalizer in OpenRouter's
    # SDK makes an event loop of its own.
    gc.collect()

    # Every one of asyncio's ways to make an event loop goes through this.
    loops = []
    init = asyncio.base_events.BaseEventLoop.__init__

    def record(loop, *args, **kwargs):
        loops.append(loop)
        init(loop, *args, **kwargs)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        # A collection can also close a socket that was left open.
        warnings.simplefilter('ignore', ResourceWarning)
        with monkeypatch.context() as patched:
            patched.setattr(asyncio.base_events.BaseEventLoop, '__init__', record)
            with pytest.raises(NotImplementedError, match=r'run_async\(\)'):
                node.run(_new_state('OpenAI'), _CONFIG)
        # A coroutine that was never awaited warns when it is collected.
        gc.collect()

    assert [str(warning.message) for warning in caught] == []
    assert loops == []
    assert keep_alive_server.requests == []
