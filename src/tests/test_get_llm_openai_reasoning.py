"""`get_llm` on OpenAI, with and without a reasoning effort.

`temperature` and `top_p` are kept only when the effort is `"none"`, so a
missing effort drops them. A `logprobs` given directly is dropped at every
effort, because the Responses API has no such argument. A setting is dropped
without a warning. A model that is called sends its request to a stubbed
transport. Nothing is sent to OpenAI.
"""
import json
import logging

import httpx
import pytest
from pydantic import SecretStr

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm

pytestmark = pytest.mark.filterwarnings('error')


def _build(model_args):
    return get_llm(
        model_name=ModelNames.GPT_5_1,
        model_provider=LlmServers.OPENAI,
        api_key=SecretStr('sk-test'),
        model_args=model_args,
    )


_WITHOUT_EFFORT = [
    {},
    {'reasoning': None},
    {'reasoning': {}},
    {'reasoning': {'summary': 'auto'}},
]


@pytest.mark.parametrize('model_args', _WITHOUT_EFFORT + [{'max_tokens': 100}])
def test_builds_without_a_reasoning_effort(model_args):
    llm = _build(model_args)

    # No effort and no block are added: what the caller gave is what is set.
    assert llm.reasoning == model_args.get('reasoning')
    assert llm.reasoning_effort is None


# Unless the effort is `"none"`, `ChatOpenAI` removes any other `temperature` on
# a `gpt-5` model by itself, so only 1 shows what `get_llm` drops.
_SAMPLING = {'temperature': 1, 'top_p': 0.9, 'logprobs': True}


@pytest.mark.parametrize('model_args', _WITHOUT_EFFORT)
def test_sampling_settings_are_dropped_without_a_reasoning_effort(model_args):
    llm = _build(model_args | _SAMPLING)

    assert (llm.temperature, llm.top_p, llm.logprobs) == (None, None, None)


_EFFORT_NONE = [
    {'reasoning_effort': 'none'},
    {'reasoning': {'effort': 'none'}},
]


@pytest.mark.parametrize('model_args', _EFFORT_NONE)
def test_effort_none_keeps_temperature_and_top_p_but_not_logprobs(model_args):
    llm = _build(model_args | _SAMPLING)

    assert (llm.temperature, llm.top_p, llm.logprobs) == (1, 0.9, None)


# `False` would make a call raise the same `TypeError` as `True`.
@pytest.mark.parametrize('model_args', _EFFORT_NONE)
def test_effort_none_drops_a_false_logprobs_too(model_args):
    llm = _build(model_args | {'logprobs': False})

    assert llm.logprobs is None


@pytest.mark.parametrize('effort', ['high', None])
def test_reasoning_effort_other_than_the_string_none_drops_sampling_settings(effort):
    llm = _build({'reasoning_effort': effort} | _SAMPLING)

    assert (llm.temperature, llm.top_p, llm.logprobs) == (None, None, None)
    assert llm.reasoning == {'effort': effort, 'summary': 'auto'}


# With a `reasoning` key, even `reasoning: None`, the effort is read only there.
@pytest.mark.parametrize('reasoning', [None, {}, {'effort': 'high'}])
def test_reasoning_effort_none_beside_a_reasoning_key_does_not_keep_sampling_settings(reasoning):
    llm = _build({'reasoning': reasoning, 'reasoning_effort': 'none'} | _SAMPLING)

    assert (llm.temperature, llm.top_p) == (None, None)


@pytest.mark.parametrize('model_args', _WITHOUT_EFFORT + _EFFORT_NONE + [{'reasoning_effort': 'high'}])
def test_a_dropped_setting_is_not_logged(model_args, caplog):
    _build(model_args | _SAMPLING)

    assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []


def _call(model_args):
    """The requests sent by one call of the model built from `model_args`."""
    requests = []

    def answer(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            'id': 'resp_1',
            'object': 'response',
            'created_at': 0,
            'status': 'completed',
            'model': 'gpt-5.1',
            'output': [],
            'parallel_tool_calls': True,
            'tool_choice': 'auto',
            'tools': [],
        })

    with httpx.Client(transport=httpx.MockTransport(answer)) as http_client:
        _build(model_args | {'http_client': http_client}).invoke('hi')

    return requests


def test_a_call_with_effort_none_sends_temperature_and_top_p_without_logprobs():
    [request] = _call({'reasoning_effort': 'none'} | _SAMPLING)

    assert (request['temperature'], request['top_p']) == (1, 0.9)
    assert 'logprobs' not in request


# The Responses API's own ways to ask for logprobs. Both are sent at any effort.
_ASKS_IN_THE_REQUEST = {'top_logprobs': 2, 'include': ['reasoning.encrypted_content']}


# `logprobs` is not turned into another setting, neither added to one that the
# caller gave nor put where the caller gave none.
@pytest.mark.parametrize('given', [{}, _ASKS_IN_THE_REQUEST])
@pytest.mark.parametrize('effort', [{'reasoning_effort': 'none'}, {'reasoning_effort': 'high'}, {}])
def test_a_logprobs_changes_nothing_in_the_request(effort, given):
    model_args = effort | _SAMPLING | given
    without_logprobs = {key: value for key, value in model_args.items() if key != 'logprobs'}

    [request] = _call(model_args)
    [expected] = _call(without_logprobs)

    assert request == expected
    assert {key: request[key] for key in given} == given
