"""What `get_llm` does with Groq's `model_args`, and the `service_tier` it sets.

`top_p` goes into `model_kwargs`, beside the caller's own keys, `reasoning`
given alone becomes `reasoning_effort`, and `service_tier` is `"auto"`.

`ChatGroq` has no `top_p` field, so `top_p` has to travel in `model_kwargs`,
which langchain passes to the Groq SDK as keyword arguments. The SDK refuses a
name it does not know, such as the `q` used here, but only when the model is
called. The models are built here and never called.
"""
import pytest
from pydantic import SecretStr

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm

# ChatGroq would move `top_p` into `model_kwargs` itself, with a warning. The
# result is the same, so only the warning tells that apart from `get_llm`'s move.
pytestmark = pytest.mark.filterwarnings('error')


def _build(model_args):
    return get_llm(
        model_name=ModelNames.GPT_OSS_120B,
        model_provider=LlmServers.GROQ,
        api_key=SecretStr('gsk-test'),
        model_args=model_args,
    )


def test_top_p_is_merged_into_the_callers_model_kwargs():
    llm = _build({'top_p': 0.5, 'model_kwargs': {'q': 1}})

    assert llm.model_kwargs == {'top_p': 0.5, 'q': 1}


@pytest.mark.parametrize('nested', [0.9, 0.5])
def test_top_p_given_twice_is_refused_even_with_equal_values(nested):
    with pytest.raises(ValueError, match="twice, with 'top_p' and with 'top_p' in its 'model_kwargs'"):
        _build({'top_p': 0.5, 'model_kwargs': {'top_p': nested}})


@pytest.mark.parametrize(
    'model_args, model_kwargs',
    [
        ({'top_p': 0.5}, {'top_p': 0.5}),
        ({'top_p': 0.5, 'model_kwargs': None}, {'top_p': 0.5}),
        ({'model_kwargs': {'q': 1}}, {'q': 1}),
    ],
)
def test_top_p_or_model_kwargs_alone_is_kept_as_given(model_args, model_kwargs):
    llm = _build(model_args)

    assert llm.model_kwargs == model_kwargs


def test_reasoning_alone_becomes_reasoning_effort():
    llm = _build({'reasoning': 'high'})

    assert llm.reasoning_effort == 'high'
    assert llm.model_kwargs == {}


def test_service_tier_is_auto():
    llm = _build({})

    assert llm.service_tier == 'auto'
