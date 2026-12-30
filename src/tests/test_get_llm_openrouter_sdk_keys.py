"""The OpenRouter SDK's `server_url`, `timeout_ms` and `retries` in `model_args`.

`get_llm` refuses each of them beside the `ChatOpenRouter` field that sets the
same thing. Alone, each has to reach the request, with a model's own client and
with a `client` of the caller's own. The tests look at what local servers
receive. Nothing is sent to OpenRouter.
"""
import asyncio
import signal
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import openrouter
import pytest
from openrouter.errors import BadRequestResponseError, InternalServerResponseError
from openrouter.utils import BackoffStrategy, RetryConfig
from pydantic import SecretStr

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm

# Under the 5 seconds after which the HTTP client of a built model gives up by
# itself, so that only `timeout_ms` can end a call in time.
_TIME_LIMIT_SECONDS = 3


def _build(model_args):
    return get_llm(
        model_name=ModelNames.DEEPSEEK_V_3_2,
        model_provider=LlmServers.OPENROUTER,
        api_key=SecretStr('sk-or-test'),
        model_args=model_args,
    )


async def _astream(llm):
    async for _ in llm.astream('hi'):
        pass


_CALLS = {
    'invoke': lambda llm: llm.invoke('hi'),
    'ainvoke': lambda llm: asyncio.run(llm.ainvoke('hi')),
    'stream': lambda llm: list(llm.stream('hi')),
    'astream': lambda llm: asyncio.run(_astream(llm)),
}


@contextmanager
def _serve(status):
    """A local server that keeps each request's path and answers `status`.

    With no status it does not answer until the test is over.
    """
    over = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.server.requests.append(self.path)
            self.rfile.read(int(self.headers['Content-Length']))
            if status is None:
                over.wait()
                return
            body = b'{"error": {"code": %d, "message": "always fails"}}' % status
            self.send_response(status)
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
        try:
            yield server
        finally:
            over.set()
            server.shutdown()


@contextmanager
def _time_limit():
    """Fail a call that is still running, which could retry for an hour."""
    def stop(signum, frame):
        # Not a TimeoutError: see test_get_llm_openrouter_max_retries.py.
        pytest.fail(f'still running after {_TIME_LIMIT_SECONDS} seconds')

    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(_TIME_LIMIT_SECONDS)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.parametrize('call', _CALLS)
@pytest.mark.parametrize('own_client', [False, True], ids=['no client', 'own client'])
def test_server_url_decides_where_the_request_goes(monkeypatch, own_client, call):
    with _serve(400) as named, _serve(400) as other:
        # Where the request would go without `server_url`.
        if own_client:
            model_args = {'client': openrouter.OpenRouter(api_key='sk-or-test', server_url=other.url)}
        else:
            monkeypatch.setenv('OPENROUTER_API_BASE', other.url)
            model_args = {}
        llm = _build(model_args | {'server_url': named.url})

        with _time_limit(), pytest.raises(BadRequestResponseError):
            _CALLS[call](llm)

        assert (len(named.requests), len(other.requests)) == (1, 0)


@pytest.mark.parametrize('call', _CALLS)
@pytest.mark.parametrize('own_client', [False, True], ids=['no client', 'own client'])
def test_timeout_ms_ends_a_slow_call(own_client, call):
    with _serve(status=None) as server:
        # A retry of the call that timed out would only be a second wait.
        if own_client:
            model_args = {'client': openrouter.OpenRouter(api_key='sk-or-test', server_url=server.url, retry_config=None)}
        else:
            model_args = {'base_url': server.url, 'max_retries': 0}
        llm = _build(model_args | {'timeout_ms': 200})

        with _time_limit(), pytest.raises(httpx.ReadTimeout):
            _CALLS[call](llm)

        assert len(server.requests) == 1


@pytest.mark.parametrize('call', _CALLS)
@pytest.mark.parametrize('own_client', [False, True], ids=['no client', 'own client'])
def test_retries_of_none_sends_one_request(own_client, call):
    with _serve(500) as server:
        if own_client:
            # A client that retries, soon enough to be seen within the time limit.
            retry_config = RetryConfig(
                strategy='backoff',
                backoff=BackoffStrategy(initial_interval=1, max_interval=10, exponent=1.5, max_elapsed_time=200),
                retry_connection_errors=False,
            )
            model_args = {
                'client': openrouter.OpenRouter(api_key='sk-or-test', server_url=server.url, retry_config=retry_config),
            }
        else:
            model_args = {'base_url': server.url}
        llm = _build(model_args | {'retries': None})

        with _time_limit(), pytest.raises(InternalServerResponseError):
            _CALLS[call](llm)

        assert len(server.requests) == 1


@pytest.mark.parametrize('call', _CALLS)
@pytest.mark.parametrize('own_client', [False, True], ids=['no client', 'own client'])
def test_retries_of_a_retry_config_sends_the_request_again(own_client, call):
    # Waits of about a second or less, and none once half a second is over.
    retry_config = RetryConfig(
        strategy='backoff',
        backoff=BackoffStrategy(initial_interval=1, max_interval=10, exponent=1.5, max_elapsed_time=500),
        retry_connection_errors=False,
    )
    with _serve(500) as server:
        if own_client:
            # A client that does not retry by itself.
            model_args = {'client': openrouter.OpenRouter(api_key='sk-or-test', server_url=server.url, retry_config=None)}
        else:
            # Its client retries for much longer than the time limit.
            model_args = {'base_url': server.url}
        llm = _build(model_args | {'retries': retry_config})

        with _time_limit(), pytest.raises(InternalServerResponseError):
            _CALLS[call](llm)

        assert len(server.requests) > 1
