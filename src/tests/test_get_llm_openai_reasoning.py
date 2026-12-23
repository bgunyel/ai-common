"""`get_llm` on OpenAI, with and without a reasoning effort.

`temperature`, `top_p` and `logprobs` are kept only when the effort is
`"none"`, so a missing effort drops them. The models are built here and never
called.
"""
import pytest
from pydantic import SecretStr

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm


def _build(model_args):
    return get_llm(
        model_name=ModelNames.GPT_5_1,
        model_provider=LlmServers.OPENAI,
        api_key=SecretStr('sk-test'),
        model_args=model_args,
    )


@pytest.mark.parametrize(
    'model_args',
    [
        {},
        {'max_tokens': 100},
        {'reasoning': None},
        {'reasoning': {}},
        {'reasoning': {'summary': 'auto'}},
    ],
)
def test_builds_without_a_reasoning_effort(model_args):
    llm = _build(model_args)

    # No effort and no block are added: what the caller gave is what is set.
    assert llm.reasoning == model_args.get('reasoning')
    assert llm.reasoning_effort is None


# `ChatOpenAI` removes any other `temperature` on a `gpt-5` model by itself, so
# only 1 shows what `get_llm` drops.
_SAMPLING = {'temperature': 1, 'top_p': 0.9, 'logprobs': True}


@pytest.mark.parametrize(
    'model_args',
    [
        {},
        {'reasoning': None},
        {'reasoning': {}},
        {'reasoning': {'summary': 'auto'}},
    ],
)
def test_sampling_settings_are_dropped_without_a_reasoning_effort(model_args):
    llm = _build(model_args | _SAMPLING)

    assert (llm.temperature, llm.top_p, llm.logprobs) == (None, None, None)


@pytest.mark.parametrize(
    'model_args',
    [
        {'reasoning_effort': 'none'},
        {'reasoning': {'effort': 'none'}},
    ],
)
def test_sampling_settings_are_kept_with_effort_none(model_args):
    llm = _build(model_args | _SAMPLING)

    assert (llm.temperature, llm.top_p, llm.logprobs) == (1, 0.9, True)


@pytest.mark.parametrize('effort', ['high', None])
def test_sampling_settings_are_dropped_with_another_effort(effort):
    llm = _build({'reasoning_effort': effort} | _SAMPLING)

    assert (llm.temperature, llm.top_p, llm.logprobs) == (None, None, None)
    assert llm.reasoning == {'effort': effort, 'summary': 'auto'}
