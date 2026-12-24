"""`get_llm` never changes the caller's `model_args`, whatever the provider.

One `model_params` dictionary builds several models (`QueryWriter` and
`WebSearchNode` share one), so a key taken out by the first build would be
missing from the second. A `model_kwargs` nested in it needs the same care:
the Anthropic, Google, Groq, OpenAI and OpenRouter constructors write unknown
keys into the dictionary they are given.
"""
import copy

import pytest
from pydantic import SecretStr

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm

_SAMPLING = {'temperature': 0.5, 'top_p': 0.9, 'reasoning_effort': 'high'}
_NESTED_AND_UNKNOWN = {'model_kwargs': {'nested_key': 1}, 'unknown_key': 2}


@pytest.mark.filterwarnings('ignore:.*is not default parameter')
@pytest.mark.parametrize(
    'model_name, model_provider, model_args',
    [
        # GPT_5_1 has no alias entry: it falls through to its own value.
        (ModelNames.GPT_5_1, LlmServers.ANTHROPIC, {'temperature': 0.5}),
        (ModelNames.GPT_5_1, LlmServers.ANTHROPIC, _NESTED_AND_UNKNOWN),
        # An empty nested dictionary is still the caller's.
        (ModelNames.GPT_5_1, LlmServers.ANTHROPIC, {'model_kwargs': {}, 'unknown_key': 2}),
        (ModelNames.GEMINI_3_1_FLASH_LITE, LlmServers.GOOGLE, _SAMPLING),
        (ModelNames.GEMINI_3_1_FLASH_LITE, LlmServers.GOOGLE, {'reasoning': 'high'}),
        (ModelNames.GEMINI_3_1_FLASH_LITE, LlmServers.GOOGLE, _NESTED_AND_UNKNOWN),
        (ModelNames.GPT_OSS_120B, LlmServers.GROQ, _SAMPLING),
        (ModelNames.GPT_OSS_120B, LlmServers.GROQ, {'reasoning': 'high'}),
        (ModelNames.GPT_OSS_120B, LlmServers.GROQ, _NESTED_AND_UNKNOWN),
        (ModelNames.GPT_OSS_120B, LlmServers.GROQ, _SAMPLING | _NESTED_AND_UNKNOWN),
        (ModelNames.GPT_5_1, LlmServers.OPENAI, _SAMPLING),
        (ModelNames.GPT_5_1, LlmServers.OPENAI, _SAMPLING | _NESTED_AND_UNKNOWN),
        (ModelNames.GPT_5_1, LlmServers.OPENAI, {'reasoning_effort': 'none', 'logprobs': True}),
        (ModelNames.GPT_5_1, LlmServers.OPENAI, {'reasoning': {'effort': 'none'}, 'logprobs': True}),
        # Without a reasoning effort.
        (ModelNames.GPT_5_1, LlmServers.OPENAI, {'temperature': 1, 'top_p': 0.9, 'logprobs': True}),
        (ModelNames.GPT_5_1, LlmServers.OPENAI, {'reasoning': {'summary': 'auto'}, 'top_p': 0.9}),
        (ModelNames.GPT_OSS_120B, LlmServers.OLLAMA, _SAMPLING),
        (ModelNames.GPT_OSS_120B, LlmServers.OLLAMA, _NESTED_AND_UNKNOWN),
        (ModelNames.DEEPSEEK_V_3_2, LlmServers.OPENROUTER, _SAMPLING),
        (ModelNames.DEEPSEEK_V_3_2, LlmServers.OPENROUTER, _SAMPLING | _NESTED_AND_UNKNOWN),
        (ModelNames.DEEPSEEK_V_3_2, LlmServers.OPENROUTER,
         {'server_url': 'https://sdk.example', 'model_kwargs': {'timeout_ms': 1000}, 'retries': None}),
    ],
)
def test_model_args_are_equal_before_and_after(model_name, model_provider, model_args):
    passed = copy.deepcopy(model_args)

    get_llm(
        model_name=model_name,
        model_provider=model_provider,
        api_key=SecretStr('sk-test'),
        model_args=passed,
    )

    assert passed == model_args
