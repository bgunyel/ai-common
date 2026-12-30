"""`get_llm` on OpenAI, with and without a reasoning effort.

`temperature` and `top_p` are kept only when the effort is `"none"`, so a
missing effort drops them. A `logprobs` given directly is dropped at every
effort, because the Responses API has no such argument. A setting is dropped
without a warning. `reasoning` and `reasoning_effort` set one thing, so
both together are refused, and so is either one inside a nested
`model_kwargs`. A model that is called sends its request to a stubbed
transport. Nothing is sent to OpenAI. Models of other providers are only
built, to show that these two refusals do not reach them.
"""
import copy
import json
import logging
import warnings

import httpx
import pytest
from pydantic import SecretStr, ValidationError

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


def _refusal(model_args):
    """The message of the `ValueError` that building from `model_args` raises."""
    with pytest.raises(ValueError) as error:
        _build(model_args)
    return str(error.value)


def _twice(first, second):
    return f'model_args sets one thing twice, with {first} and with {second}: pass only one of them.'


# `None` counts as given: the check goes by the keys, not the values.
@pytest.mark.parametrize('effort', [None, 'none', 'high'])
@pytest.mark.parametrize(
    'reasoning', [None, {}, {'summary': 'auto'}, {'effort': 'none'}, {'effort': 'high'}])
def test_reasoning_and_reasoning_effort_together_are_refused(reasoning, effort):
    message = _refusal({'reasoning': reasoning, 'reasoning_effort': effort})

    assert message == _twice("'reasoning'", "'reasoning_effort'")


_NESTED = " in its 'model_kwargs'"


# A direct key is named first, whatever the order of `model_args`.
@pytest.mark.parametrize(
    'model_args, first, second',
    [
        # Each direct key with each nested key.
        ({'reasoning': None, 'model_kwargs': {'reasoning': {'effort': 'high'}}},
         "'reasoning'", "'reasoning'" + _NESTED),
        ({'reasoning': {'effort': 'none'}, 'model_kwargs': {'reasoning_effort': 'high'}},
         "'reasoning'", "'reasoning_effort'" + _NESTED),
        ({'model_kwargs': {'reasoning': {'effort': 'high'}}, 'reasoning_effort': 'none'},
         "'reasoning_effort'", "'reasoning'" + _NESTED),
        ({'reasoning_effort': 'none', 'model_kwargs': {'reasoning_effort': None}},
         "'reasoning_effort'", "'reasoning_effort'" + _NESTED),
        # Both nested, none directly.
        ({'model_kwargs': {'reasoning': {'effort': 'high'}, 'reasoning_effort': None}},
         "'reasoning'" + _NESTED, "'reasoning_effort'" + _NESTED),
        # More than two: the direct ones come first.
        ({'model_kwargs': {'reasoning': None}, 'reasoning_effort': 'high', 'reasoning': None},
         "'reasoning_effort'", "'reasoning'"),
        ({'model_kwargs': {'reasoning_effort': 'low', 'reasoning': None}, 'reasoning': None},
         "'reasoning'", "'reasoning_effort'" + _NESTED),
    ],
)
def test_a_reasoning_setting_given_twice_with_one_nested_is_refused(model_args, first, second):
    assert _refusal(model_args) == _twice(first, second)


@pytest.mark.parametrize(
    'key, value',
    [
        ('reasoning', {'effort': 'none'}),
        ('reasoning', {'effort': 'high'}),
        ('reasoning', None),
        ('reasoning_effort', 'none'),
        ('reasoning_effort', 'high'),
        ('reasoning_effort', None),
    ],
)
def test_a_reasoning_setting_in_model_kwargs_is_refused(key, value):
    message = _refusal({'model_kwargs': {key: value}})

    assert message == f"model_args holds '{key}' in its 'model_kwargs': pass it directly in model_args instead."


@pytest.mark.parametrize(
    'stream_args', [{'stream': True}, {'model_kwargs': {'stream': True, 'reasoning_effort': 'high'}}])
def test_a_stream_is_refused_before_a_reasoning_setting(stream_args):
    message = _refusal({'reasoning': None, 'reasoning_effort': 'high'} | stream_args)

    assert message.startswith("model_args holds 'stream'")


@pytest.mark.parametrize(
    'model_args',
    [
        {'reasoning': {'effort': 'high'}, 'reasoning_effort': 'none'},
        {'model_kwargs': {'reasoning_effort': 'high'}},
        {'reasoning_effort': 'none', 'model_kwargs': {'reasoning': None, 'text': {'verbosity': 'low'}}},
    ],
)
def test_a_refusal_leaves_model_args_unchanged(model_args):
    passed = copy.deepcopy(model_args)

    _refusal(passed)

    assert passed == model_args


# The nested key is `reasoning`, because `ChatGroq` itself refuses a nested
# `reasoning_effort`.
@pytest.mark.parametrize(
    'model_name, model_provider',
    [
        (ModelNames.GPT_5_1, LlmServers.ANTHROPIC),
        (ModelNames.GEMINI_3_1_FLASH_LITE, LlmServers.GOOGLE),
        (ModelNames.GPT_OSS_120B, LlmServers.GROQ),
        (ModelNames.GPT_OSS_120B, LlmServers.OLLAMA),
    ],
)
@pytest.mark.parametrize(
    'model_args',
    [{'reasoning': 'low', 'reasoning_effort': 'low'}, {'model_kwargs': {'reasoning': None}}],
)
def test_the_openai_refusals_do_not_reach_other_providers(model_name, model_provider, model_args):
    with warnings.catch_warnings():
        # Anthropic and Groq warn as they move a direct `reasoning` into
        # `model_kwargs`. A mark cannot override this module's `error` filter.
        warnings.filterwarnings('ignore', message='.*is not default parameter')
        get_llm(model_name=model_name, model_provider=model_provider, api_key=SecretStr('sk-test'), model_args=model_args)


# OpenRouter refuses the pair and a nested `reasoning_effort` in the same words,
# so only a nested `reasoning` shows that the check does not run there. Its error
# is `ChatOpenRouter`'s own, as `get_llm` always sets a `reasoning` there.
def test_openrouter_keeps_its_own_error_for_a_nested_reasoning():
    with pytest.raises(ValidationError, match='Found reasoning supplied twice'):
        get_llm(
            model_name=ModelNames.DEEPSEEK_V_3_2,
            model_provider=LlmServers.OPENROUTER,
            api_key=SecretStr('sk-test'),
            model_args={'model_kwargs': {'reasoning': None}},
        )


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


@pytest.mark.parametrize('model_args', _EFFORT_NONE)
def test_a_call_with_effort_none_sends_temperature_and_top_p_without_logprobs(model_args):
    [request] = _call(model_args | _SAMPLING)

    assert request['reasoning']['effort'] == 'none'
    assert (request['temperature'], request['top_p']) == (1, 0.9)
    assert 'logprobs' not in request


def test_a_call_with_effort_high_sends_neither_temperature_nor_top_p():
    [request] = _call({'reasoning_effort': 'high'} | _SAMPLING)

    assert request['reasoning']['effort'] == 'high'
    assert not {'temperature', 'top_p'} & request.keys()


@pytest.mark.parametrize('effort', [{'reasoning_effort': 'none'}, {'reasoning': {'effort': 'none'}}, {}])
def test_model_kwargs_without_a_reasoning_setting_is_still_sent(effort):
    [request] = _call(effort | {'model_kwargs': {'text': {'verbosity': 'low'}}})

    assert request['text']['verbosity'] == 'low'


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
