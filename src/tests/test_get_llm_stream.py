"""`get_llm` refuses `stream` on Anthropic, Groq, OpenAI and OpenRouter.

None of their chat models has a `stream` field (theirs is `streaming`), so a
`stream` would go into the request, where a true value makes `invoke` fail.
The models are built here and never called.
"""
import pytest
from pydantic import SecretStr

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm

_REFUSING = [
    (ModelNames.GPT_5_1, LlmServers.ANTHROPIC, {}),
    (ModelNames.GPT_OSS_120B, LlmServers.GROQ, {}),
    # The OpenAI branch needs a reasoning setting to build at all.
    (ModelNames.GPT_5_1, LlmServers.OPENAI, {'reasoning_effort': 'high'}),
    (ModelNames.DEEPSEEK_V_3_2, LlmServers.OPENROUTER, {}),
]


def _build(model_name, model_provider, model_args):
    return get_llm(
        model_name=model_name,
        model_provider=model_provider,
        api_key=SecretStr('sk-test'),
        model_args=model_args,
    )


@pytest.mark.parametrize('model_name, model_provider, model_args', _REFUSING)
@pytest.mark.parametrize('value', [True, False, None])
def test_stream_is_refused_whatever_its_value(model_name, model_provider, model_args, value):
    with pytest.raises(ValueError, match="'stream'.*'streaming'"):
        _build(model_name, model_provider, model_args | {'stream': value})


@pytest.mark.parametrize('model_name, model_provider, model_args', _REFUSING)
@pytest.mark.parametrize('value', [True, False, None])
def test_stream_in_model_kwargs_is_refused(model_name, model_provider, model_args, value):
    with pytest.raises(ValueError, match="'stream' in its 'model_kwargs'.*'streaming'"):
        _build(model_name, model_provider, model_args | {'model_kwargs': {'stream': value}})


@pytest.mark.parametrize('model_name, model_provider, model_args', _REFUSING)
def test_model_kwargs_of_none_does_not_break_the_check(model_name, model_provider, model_args):
    with pytest.raises(ValueError, match="'stream'.*'streaming'"):
        _build(model_name, model_provider, model_args | {'model_kwargs': None, 'stream': True})


@pytest.mark.parametrize('model_name, model_provider, model_args', _REFUSING)
def test_streaming_is_set_on_the_model(model_name, model_provider, model_args):
    llm = _build(model_name, model_provider, model_args | {'streaming': True})

    assert llm.streaming is True


# Neither one sends the `stream` it is given to the server.
@pytest.mark.filterwarnings('ignore:.*is not default parameter')
@pytest.mark.parametrize(
    'model_name, model_provider',
    [
        (ModelNames.GEMINI_3_1_FLASH_LITE, LlmServers.GOOGLE),
        (ModelNames.GPT_OSS_120B, LlmServers.OLLAMA),
    ],
)
@pytest.mark.parametrize('model_args', [{'stream': True}, {'model_kwargs': {'stream': True}}])
def test_google_and_ollama_do_not_refuse_stream(model_name, model_provider, model_args):
    _build(model_name, model_provider, model_args)
