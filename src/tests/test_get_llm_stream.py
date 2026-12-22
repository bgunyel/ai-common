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
    with pytest.raises(ValueError, match="'stream'.*remove it.*'streaming': True"):
        _build(model_name, model_provider, model_args | {'stream': value})


@pytest.mark.parametrize('model_name, model_provider, model_args', _REFUSING)
@pytest.mark.parametrize('value', [True, False, None])
def test_stream_in_model_kwargs_is_refused(model_name, model_provider, model_args, value):
    with pytest.raises(ValueError, match="'stream' in its 'model_kwargs'.*remove it.*'streaming': True"):
        _build(model_name, model_provider, model_args | {'model_kwargs': {'stream': value}})


def _fail_the_test(**kwargs):
    pytest.fail('the model was built')


@pytest.mark.parametrize('model_name, model_provider, model_args', _REFUSING)
@pytest.mark.parametrize('stream_args', [{'stream': True}, {'model_kwargs': {'stream': True}}])
def test_stream_is_refused_before_the_model_is_built(monkeypatch, model_name, model_provider, model_args, stream_args):
    for constructor in ('ChatAnthropic', 'ChatGroq', 'ChatOpenAI', 'ChatOpenRouter'):
        monkeypatch.setattr(f'ai_common.llm.{constructor}', _fail_the_test)

    with pytest.raises(ValueError, match="'stream'"):
        _build(model_name, model_provider, model_args | stream_args)


@pytest.mark.parametrize('model_name, model_provider, model_args', _REFUSING)
def test_streaming_is_set_on_the_model(model_name, model_provider, model_args):
    llm = _build(model_name, model_provider, model_args | {'streaming': True})

    assert llm.streaming is True
    # The refusal rests on this: a `stream` field would be a valid argument.
    assert 'stream' not in type(llm).model_fields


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
