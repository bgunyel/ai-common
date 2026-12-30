"""The app attribution that `QueryWriter` and `WebSearchNode` take in `model_params`.

The header tests read what a local server receives. Nothing is sent to
OpenRouter or to Tavily.
"""
import copy
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from openrouter.errors import BadRequestResponseError
from pydantic import SecretStr

from ai_common.components import QueryWriter, WebSearchNode
from ai_common.enums import LlmServers, ModelNames

_ATTRIBUTION_HEADERS = ('HTTP-Referer', 'X-Title', 'X-OpenRouter-Title')


@pytest.fixture(autouse=True)
def _no_attribution_env(monkeypatch):
    # A value in the shell would be sent instead of what a test expects.
    for name in (
        'OPENROUTER_APP_URL',
        'OPENROUTER_APP_TITLE',
        'OPENROUTER_HTTP_REFERER',
        'OPENROUTER_X_OPEN_ROUTER_TITLE',
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def server():
    """A local server that keeps each request's attribution headers and answers 400."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            # Joined, so that a header sent twice shows.
            self.server.requests.append({
                name: ', '.join(self.headers.get_all(name))
                for name in _ATTRIBUTION_HEADERS
                if name in self.headers
            })
            self.rfile.read(int(self.headers['Content-Length']))
            body = b'{"error": {"code": 400, "message": "always fails"}}'
            self.send_response(400)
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


def _openrouter_params(server, **attribution):
    return {
        'model': ModelNames.DEEPSEEK_V_3_2,
        'model_provider': LlmServers.OPENROUTER,
        'api_key': SecretStr('sk-or-test'),
        'model_args': {'base_url': server.url},
    } | attribution


def _query_writer_model(model_params):
    query_writer = QueryWriter(model_params=model_params, configuration_module_prefix='unused')
    return query_writer.base_llm


def _web_search_node_model(model_params):
    node = WebSearchNode(
        web_search_api_key=SecretStr('tvly-test'),
        model_params=model_params,
        configuration_module_prefix='unused',
    )
    return node.base_llm


# Each builds a component from `model_params` and returns the component's model.
@pytest.fixture(params=[_query_writer_model, _web_search_node_model], ids=['QueryWriter', 'WebSearchNode'])
def component_model(request):
    return request.param


def _sent_headers(server, llm):
    """The attribution headers of the one request the model sends."""
    with pytest.raises(BadRequestResponseError):
        llm.invoke('hi')

    [headers] = server.requests
    return headers


def test_both_given_values_are_sent(server, component_model):
    llm = component_model(
        _openrouter_params(server, app_url='https://mine.example', app_title='mine')
    )

    assert _sent_headers(server, llm) == {'HTTP-Referer': 'https://mine.example', 'X-Title': 'mine'}


# `ChatOpenRouter`'s own defaults, sent for what is not given.
_DEFAULTS = {'HTTP-Referer': 'https://docs.langchain.com', 'X-Title': 'LangChain'}


@pytest.mark.parametrize(
    'attribution, expected',
    [
        ({'app_url': 'https://mine.example'}, _DEFAULTS | {'HTTP-Referer': 'https://mine.example'}),
        ({'app_title': 'mine'}, _DEFAULTS | {'X-Title': 'mine'}),
        ({}, _DEFAULTS),
        ({'app_url': None, 'app_title': None}, _DEFAULTS),
        ({'app_url': '', 'app_title': ''}, {}),
    ],
    ids=['app_url only', 'app_title only', 'left out', 'None', 'empty'],
)
def test_what_is_sent_for_each_way_to_give_the_values(server, component_model, attribution, expected):
    llm = component_model(_openrouter_params(server, **attribution))

    assert _sent_headers(server, llm) == expected


@pytest.mark.parametrize('parameter', ['app_url', 'app_title'])
@pytest.mark.parametrize(
    'value, problem',
    [('Günlük', 'has a non-ASCII character'), ('mine\n', 'has a NUL, a line break')],
    ids=['non-ASCII', 'newline at the end'],
)
def test_a_value_that_cannot_be_a_header_is_refused_at_the_build(server, component_model, parameter, value, problem):
    with pytest.raises(ValueError, match=f'^{parameter} {problem}'):
        component_model(_openrouter_params(server, **{parameter: value}))


def test_model_params_is_not_changed(server, component_model):
    # One `model_params` may build both components, as in the README.
    model_params = _openrouter_params(server, app_url='https://mine.example', app_title='mine')
    given = copy.deepcopy(model_params)

    component_model(model_params)

    assert model_params == given


@pytest.mark.parametrize(
    'model_name, model_provider',
    [
        (ModelNames.GPT_5_1, LlmServers.ANTHROPIC),  # no Claude model in ModelNames
        (ModelNames.GPT_OSS_120B, LlmServers.GROQ),
    ],
    ids=['Anthropic', 'Groq'],
)
def test_other_providers_ignore_the_values(component_model, model_name, model_provider):
    llm = component_model({
        'model': model_name,
        'model_provider': model_provider,
        'api_key': SecretStr('test'),
        'model_args': {},
        'app_url': 'https://mine.example',
        'app_title': 'mine',
    })

    assert not {'app_url', 'app_title'} & llm.model_kwargs.keys()
