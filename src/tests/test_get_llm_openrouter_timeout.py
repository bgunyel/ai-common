"""On OpenRouter, `get_llm` gives every request a read timeout of 120 seconds.

`ChatOpenRouter` sets none, and httpx then applies its own 5 seconds. OpenRouter
often sends nothing before the model starts to answer, which takes longer than
that, so requests were cut off and sent again. The timeout is read off the
request as httpx is about to send it. Nothing leaves this machine.
"""
import asyncio

import httpx
import pytest
from openrouter import OpenRouter
from pydantic import SecretStr

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm

ANSWER = {
    'id': 'gen-1',
    'object': 'chat.completion',
    'created': 1,
    'model': 'deepseek/deepseek-v3.2',
    'system_fingerprint': None,
    'choices': [{
        'index': 0,
        'finish_reason': 'stop',
        'logprobs': None,
        'message': {'role': 'assistant', 'content': 'ok'},
    }],
    'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
}


@pytest.fixture
def timeouts(monkeypatch):
    """The timeout of each request, in seconds, as httpx was about to apply it."""
    seen = []

    def answer(request):
        seen.append(request.extensions['timeout'])
        return httpx.Response(200, json=ANSWER, request=request)

    async def answer_async(self, request):
        return answer(request)

    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', lambda self, request: answer(request))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', answer_async)
    return seen


def _build(model_args):
    return get_llm(
        model_name=ModelNames.DEEPSEEK_V_3_2,
        model_provider=LlmServers.OPENROUTER,
        api_key=SecretStr('sk-or-test'),
        model_args=model_args,
    )


def _every_phase(seconds):
    return {'connect': seconds, 'read': seconds, 'write': seconds, 'pool': seconds}


CALLS = [
    pytest.param(lambda llm: llm.invoke('Hi'), id='invoke'),
    pytest.param(lambda llm: asyncio.run(llm.ainvoke('Hi')), id='ainvoke'),
]


@pytest.mark.parametrize('call', CALLS)
@pytest.mark.parametrize(
    'model_args',
    [
        {},
        {'timeout': None},
        {'request_timeout': None},
        {'timeout_ms': None},
        {'model_kwargs': {'timeout_ms': None}},
        {'client': None},
    ],
    ids=str,
)
def test_without_a_timeout_a_request_gets_120_seconds(timeouts, model_args, call):
    call(_build(model_args))

    assert timeouts == [_every_phase(120)]


@pytest.mark.parametrize('call', CALLS)
@pytest.mark.parametrize(
    'model_args',
    [
        {'timeout': 7000},
        {'request_timeout': 7000},
        {'timeout_ms': 7000},
        {'model_kwargs': {'timeout_ms': 7000}},
    ],
    ids=str,
)
def test_a_given_timeout_is_passed_along(timeouts, model_args, call):
    call(_build(model_args))

    assert timeouts == [_every_phase(7)]


def test_the_callers_dictionary_is_not_changed():
    model_args = {'timeout': None}

    _build(model_args)

    assert model_args == {'timeout': None}


def test_the_callers_own_client_keeps_its_timeout(timeouts):
    llm = _build({'client': OpenRouter(api_key='sk-or-test', timeout_ms=9000)})

    llm.invoke('Hi')

    assert timeouts == [_every_phase(9)]
    assert llm.request_timeout is None
