"""On OpenRouter, a `max_retries` of 0 or below in `model_args` means no retries.

The tests that make a call count the requests that reach a local server which
always answers 500, rather than read the client's retry config: they have to
pass unchanged when langchain-openrouter handles 0 itself and the workaround in
`get_llm` is removed. Nothing is sent to OpenRouter.
"""
import asyncio
import signal
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openrouter
import pytest
from openrouter.errors import InternalServerResponseError
from openrouter.utils import BackoffStrategy, RetryConfig
from pydantic import SecretStr

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm

# Long enough for the second request of a client that retries, which comes
# within about 1.5 seconds of the first.
_TIME_LIMIT_SECONDS = 5


def _build(model_args):
    return get_llm(
        model_name=ModelNames.DEEPSEEK_V_3_2,
        model_provider=LlmServers.OPENROUTER,
        api_key=SecretStr('sk-or-test'),
        model_args=model_args,
    )


@pytest.fixture
def failing_server():
    """A local server that answers every request with 500 and keeps its path."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.server.requests.append(self.path)
            self.rfile.read(int(self.headers['Content-Length']))
            body = b'{"error": {"code": 500, "message": "always fails"}}'
            self.send_response(500)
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


@contextmanager
def _time_limit():
    """Fail a call that is still running, which could retry for an hour."""
    def stop(signum, frame):
        # Not a TimeoutError: raised inside a socket read, httpcore turns it into
        # a ReadTimeout, which the SDK retries. pytest.fail raises a
        # BaseException, which neither of them catches.
        pytest.fail(f'still running after {_TIME_LIMIT_SECONDS} seconds')

    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(_TIME_LIMIT_SECONDS)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


_CALLS = {
    'invoke': lambda llm: llm.invoke('hi'),
    'stream': lambda llm: list(llm.stream('hi')),
    'ainvoke': lambda llm: asyncio.run(llm.ainvoke('hi')),
}


@pytest.mark.parametrize('call', _CALLS)
@pytest.mark.parametrize('max_retries', [0, -1])
def test_zero_or_below_sends_one_request_and_raises(failing_server, max_retries, call):
    llm = _build({'max_retries': max_retries, 'base_url': failing_server.url})

    with _time_limit(), pytest.raises(InternalServerResponseError):
        _CALLS[call](llm)

    assert len(failing_server.requests) == 1
    assert llm.max_retries == max_retries


@pytest.mark.parametrize(
    'model_args',
    [
        # pydantic makes both of these 0.
        {'max_retries': '0'},
        {'max_retries': False},
        # The same as no client given.
        {'max_retries': 0, 'client': None},
    ],
)
def test_other_ways_to_ask_for_no_retries(failing_server, model_args):
    llm = _build(model_args | {'base_url': failing_server.url})

    with _time_limit(), pytest.raises(InternalServerResponseError):
        llm.invoke('hi')

    assert len(failing_server.requests) == 1


@pytest.mark.parametrize(
    'model_args, max_elapsed_time',
    [({'max_retries': 1}, 150_000), ({}, 300_000)],
)
def test_one_or_more_and_not_given_keep_chatopenrouters_limit(model_args, max_elapsed_time):
    retry_config = _build(model_args).client.sdk_configuration.retry_config

    assert retry_config.strategy == 'backoff'
    assert retry_config.backoff.max_elapsed_time == max_elapsed_time


def test_the_callers_own_client_is_left_alone():
    retry_config = RetryConfig(
        strategy='backoff',
        backoff=BackoffStrategy(
            initial_interval=1, max_interval=2, exponent=1.5, max_elapsed_time=3,
        ),
        retry_connection_errors=False,
    )
    client = openrouter.OpenRouter(api_key='sk-or-test', retry_config=retry_config)
    before = dict(vars(retry_config)), dict(vars(retry_config.backoff))

    llm = _build({'max_retries': 0, 'client': client})

    assert llm.client is client
    assert client.sdk_configuration.retry_config is retry_config
    assert (vars(retry_config), vars(retry_config.backoff)) == before
