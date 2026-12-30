"""The app attribution headers that an OpenRouter model from `get_llm` sends.

The OpenRouter SDK reads three environment variables of its own when its client
is built, and puts their values on each request. `get_llm` has to make a given
`app_url`, `app_title` or `app_categories` win over its variable. The tests
read the headers that a local server receives, so an SDK change that breaks
this shows here. Nothing is sent to OpenRouter.
"""
import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openrouter
import pytest
from openrouter.errors import BadRequestResponseError
from pydantic import SecretStr

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm

_ATTRIBUTION_HEADERS = ('HTTP-Referer', 'X-Title', 'X-OpenRouter-Title', 'X-OpenRouter-Categories')

_SDK_VARIABLES = {
    'OPENROUTER_HTTP_REFERER': 'https://env.example',
    'OPENROUTER_X_OPEN_ROUTER_TITLE': 'env-title',
    'OPENROUTER_X_OPEN_ROUTER_CATEGORIES': 'env-category',
}


@pytest.fixture(autouse=True)
def _no_attribution_env(monkeypatch):
    # A value in the shell would be sent instead of what a test expects.
    for name in ('OPENROUTER_APP_URL', 'OPENROUTER_APP_TITLE', *_SDK_VARIABLES):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def sdk_variables(monkeypatch):
    for name, value in _SDK_VARIABLES.items():
        monkeypatch.setenv(name, value)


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


async def _astream(llm):
    async for _ in llm.astream('hi'):
        pass


_CALLS = {
    'invoke': lambda llm: llm.invoke('hi'),
    'ainvoke': lambda llm: asyncio.run(llm.ainvoke('hi')),
    'stream': lambda llm: list(llm.stream('hi')),
    'astream': lambda llm: asyncio.run(_astream(llm)),
}


def _sent_headers(server, model_args=None, call='invoke', **parameters):
    """The attribution headers of the one request a model built by `get_llm` sends."""
    llm = get_llm(
        model_name=ModelNames.DEEPSEEK_V_3_2,
        model_provider=LlmServers.OPENROUTER,
        api_key=SecretStr('sk-or-test'),
        model_args={'base_url': server.url} | (model_args or {}),
        **parameters,
    )

    with pytest.raises(BadRequestResponseError):
        _CALLS[call](llm)

    [headers] = server.requests
    return headers


@pytest.mark.parametrize('call', _CALLS)
def test_given_values_win_over_the_sdk_variables(server, sdk_variables, call):
    headers = _sent_headers(
        server,
        {'app_categories': ['a', 'b']},
        call,
        app_url='https://mine.example',
        app_title='mine',
    )

    assert headers == {
        'HTTP-Referer': 'https://mine.example',
        'X-Title': 'mine',
        'X-OpenRouter-Categories': 'a,b',
    }


@pytest.mark.parametrize('call', _CALLS)
def test_given_empty_values_send_no_attribution_header(server, sdk_variables, call):
    headers = _sent_headers(server, {'app_categories': []}, call, app_url='', app_title='')

    assert headers == {}


# What each variable makes a model send when nothing is given. `X-Title` is
# ChatOpenRouter's own default.
_FROM_THE_VARIABLES = {
    'HTTP-Referer': 'https://env.example',
    'X-Title': 'LangChain',
    'X-OpenRouter-Title': 'env-title',
    'X-OpenRouter-Categories': 'env-category',
}


@pytest.mark.parametrize(
    'model_args, parameters, expected',
    [
        (
            {},
            {'app_url': 'https://mine.example'},
            _FROM_THE_VARIABLES | {'HTTP-Referer': 'https://mine.example'},
        ),
        (
            {},
            {'app_title': 'mine'},
            {
                'HTTP-Referer': 'https://env.example',
                'X-Title': 'mine',
                'X-OpenRouter-Categories': 'env-category',
            },
        ),
        (
            {'app_categories': ['a']},
            {},
            _FROM_THE_VARIABLES | {'X-OpenRouter-Categories': 'a'},
        ),
    ],
    ids=['app_url', 'app_title', 'app_categories'],
)
def test_a_given_setting_cancels_only_its_own_variable(server, sdk_variables, model_args, parameters, expected):
    assert _sent_headers(server, model_args, **parameters) == expected


@pytest.mark.parametrize(
    'model_args, parameters',
    [
        ({}, {}),
        ({'app_categories': None}, {'app_url': None, 'app_title': None}),
    ],
    ids=['left out', 'None'],
)
def test_the_variables_apply_to_a_setting_that_is_not_given(server, sdk_variables, model_args, parameters):
    assert _sent_headers(server, model_args, **parameters) == _FROM_THE_VARIABLES


@pytest.mark.parametrize(
    'categories, sent',
    [('a', {'X-OpenRouter-Categories': 'a'}), ('', {})],
    ids=['a string', 'empty'],
)
def test_x_open_router_categories_wins_over_its_variable(server, sdk_variables, categories, sent):
    others = {name: value for name, value in _FROM_THE_VARIABLES.items() if name != 'X-OpenRouter-Categories'}

    assert _sent_headers(server, {'x_open_router_categories': categories}) == others | sent


def test_a_client_of_none_is_the_same_as_none_given(server, sdk_variables):
    headers = _sent_headers(
        server,
        {'client': None, 'app_categories': ['a']},
        app_url='https://mine.example',
        app_title='mine',
    )

    assert headers == {
        'HTTP-Referer': 'https://mine.example',
        'X-Title': 'mine',
        'X-OpenRouter-Categories': 'a',
    }


@pytest.mark.parametrize(
    'client_arguments, expected',
    [
        # All three read from the variables.
        (
            {},
            {
                'HTTP-Referer': 'https://env.example',
                'X-OpenRouter-Title': 'env-title',
                'X-OpenRouter-Categories': 'env-category',
            },
        ),
        # All three given to the client.
        (
            {
                'http_referer': 'https://client.example',
                'x_open_router_title': 'client-title',
                'x_open_router_categories': 'client-category',
            },
            {
                'HTTP-Referer': 'https://client.example',
                'X-OpenRouter-Title': 'client-title',
                'X-OpenRouter-Categories': 'client-category',
            },
        ),
    ],
    ids=['from the variables', 'given to the client'],
)
def test_the_callers_own_client_is_left_alone(server, sdk_variables, client_arguments, expected):
    client = openrouter.OpenRouter(api_key='sk-or-test', server_url=server.url, **client_arguments)

    headers = _sent_headers(
        server,
        {'client': client, 'app_categories': ['a']},
        app_url='https://mine.example',
        app_title='mine',
    )

    assert headers == expected


_HEADER_BY_PARAMETER = {'app_url': 'HTTP-Referer', 'app_title': 'X-Title'}

# What `ChatOpenRouter` sends for a setting that is not given.
_DEFAULTS = {'HTTP-Referer': 'https://docs.langchain.com', 'X-Title': 'LangChain'}


@pytest.mark.parametrize('parameter', _HEADER_BY_PARAMETER)
@pytest.mark.parametrize(
    'value',
    ['a b', 'a\tb', 'a\x01b', 'a\x7fb', '\x01mine\x7f', 'G%C3%BCnl%C3%BCk'],
    ids=['inner space', 'inner tab', 'inner x01', 'inner x7f', 'x01 and x7f at the ends', 'percent-encoded'],
)
def test_a_value_that_can_be_a_header_is_sent_unchanged(server, parameter, value):
    headers = _sent_headers(server, **{parameter: value})

    assert headers == _DEFAULTS | {_HEADER_BY_PARAMETER[parameter]: value}
