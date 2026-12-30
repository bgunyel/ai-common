"""On OpenRouter, a `retries` in `model_args` that the SDK does not understand is refused.

The SDK retries only for a `RetryConfig`, and takes any other value without an
error, so a `retries` of 3 would build a model that never retries. The tests
build the model without calling it, and nothing is sent to OpenRouter.
"""
import copy

import openrouter
import pytest
from openrouter.types import UNSET
from openrouter.utils import BackoffStrategy, RetryConfig
from pydantic import SecretStr, ValidationError

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm

_TAKES = "model_args holds 'retries'{where}: `retries` takes a `RetryConfig` (from `openrouter.utils`), or `None` for no retries."
_NUMBER = ' For a number, pass `max_retries` directly in model_args instead.'


def _build(model_args, **parameters):
    return get_llm(
        model_name=ModelNames.DEEPSEEK_V_3_2,
        model_provider=LlmServers.OPENROUTER,
        api_key=SecretStr('sk-or-test'),
        model_args=model_args,
        **parameters,
    )


def _refusal(model_args, **parameters):
    """The message of the `ValueError` that `get_llm` raises itself."""
    with pytest.raises(ValueError) as raised:
        _build(model_args, **parameters)

    # pydantic's `ValidationError` is a `ValueError` too.
    assert not isinstance(raised.value, ValidationError)
    return str(raised.value)


# The two places a `retries` can be given in, each with what the error calls it.
_PLACES = {
    'direct': (lambda value: {'retries': value}, ''),
    'nested': (lambda value: {'model_kwargs': {'retries': value}}, " in its 'model_kwargs'"),
}

# The clients there can be, each with what the error adds for it.
_CLIENTS = {
    'no client': (dict, _NUMBER),
    'client None': (lambda: {'client': None}, _NUMBER),
    # `max_retries` has no effect on it.
    'own client': (lambda: {'client': openrouter.OpenRouter(api_key='sk-or-test')}, ''),
}


@pytest.mark.parametrize('client', _CLIENTS)
@pytest.mark.parametrize('place', _PLACES)
def test_the_refusal_says_where_it_was_and_what_to_pass(place, client):
    model_args, where = _PLACES[place]
    client_args, ending = _CLIENTS[client]

    message = _refusal(model_args(3) | client_args())

    assert message == _TAKES.format(where=where) + ending


# Let through, each of these builds a model whose calls never retry.
_REFUSED = {
    '3': 3,
    '1': 1,
    '0': 0,
    'True': True,
    'False': False,
    "'3'": '3',
    'an empty dict': {},
    'a dict': {'strategy': 'backoff'},
    'a BackoffStrategy': BackoffStrategy(initial_interval=1, max_interval=2, exponent=1.5, max_elapsed_time=3),
    'the RetryConfig class': RetryConfig,
}


@pytest.mark.parametrize('client', _CLIENTS)
@pytest.mark.parametrize('place', _PLACES)
@pytest.mark.parametrize('value', _REFUSED.values(), ids=_REFUSED.keys())
def test_what_the_sdk_does_not_understand_is_refused(value, place, client):
    model_args, where = _PLACES[place]
    client_args, ending = _CLIENTS[client]

    message = _refusal(model_args(value) | client_args())

    assert message == _TAKES.format(where=where) + ending


class _OwnRetryConfig(RetryConfig):
    pass


_NO_RETRIES = {'strategy': 'none', 'backoff': None, 'retry_connection_errors': False}


@pytest.mark.parametrize('client', _CLIENTS)
@pytest.mark.parametrize('place', _PLACES)
@pytest.mark.parametrize(
    'value',
    # The SDK takes a copy of `UNSET` as not given too.
    [RetryConfig(**_NO_RETRIES), _OwnRetryConfig(**_NO_RETRIES), None, UNSET, copy.deepcopy(UNSET)],
    ids=['RetryConfig', 'a subclass', 'None', 'UNSET', 'a copy of UNSET'],
)
def test_what_the_sdk_understands_is_passed_on_unchanged(value, place, client):
    model_args, _ = _PLACES[place]
    client_args, _ = _CLIENTS[client]

    llm = _build(model_args(value) | client_args())

    assert llm.model_kwargs.keys() == {'retries'}
    assert llm.model_kwargs['retries'] is value


@pytest.mark.parametrize('client', _CLIENTS)
@pytest.mark.parametrize(
    'model_args, first, second',
    [
        ({'retries': 3, 'model_kwargs': {'retries': 3}}, "'retries'", "'retries' in its 'model_kwargs'"),
        ({'max_retries': 3, 'retries': 3}, "'max_retries'", "'retries'"),
    ],
    ids=['directly and nested', 'beside max_retries'],
)
def test_a_refused_value_given_twice_is_refused_as_twice(model_args, first, second, client):
    client_args, _ = _CLIENTS[client]

    message = _refusal(model_args | client_args())

    # With a client of the caller's own, and a field beside the SDK's key, the
    # message goes on to say which of the two has no effect.
    assert message.startswith(f'model_args sets one thing twice, with {first} and with {second}: ')


@pytest.mark.parametrize(
    'model_args, parameters, message',
    [
        ({'stream': True}, {}, "model_args holds 'stream': "),
        ({'app_title': 'mine'}, {}, "model_args holds 'app_title': "),
        ({'http_referer': 'mine'}, {}, "model_args holds 'http_referer': "),
        ({'model_kwargs': {'reasoning_effort': 'low'}}, {}, "model_args holds 'reasoning_effort' in its 'model_kwargs': "),
        ({}, {'app_title': 'Günlük'}, 'app_title has a non-ASCII character'),
    ],
    ids=['stream', 'a parameter', 'an SDK key', 'a nested reasoning_effort', 'a header value'],
)
def test_what_was_already_refused_keeps_its_message(model_args, parameters, message):
    assert _refusal(model_args | {'retries': 3}, **parameters).startswith(message)
