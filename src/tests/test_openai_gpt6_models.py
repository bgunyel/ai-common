"""The GPT-6 models on OpenAI: their names and their prices.

The models are built here and never called.
"""
import pytest
from pydantic import SecretStr

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm
from ai_common.price import calculate_token_cost_for_one_model


@pytest.mark.parametrize(
    'model, name',
    [
        (ModelNames.GPT_6_3_ASTRA, 'gpt-6.3-astra'),
        (ModelNames.GPT_6_2_SOL, 'gpt-6.2-sol'),
        (ModelNames.GPT_6_1_TERRA, 'gpt-6.1-terra'),
        (ModelNames.GPT_6_LUNA, 'gpt-6-luna'),
    ],
)
def test_get_llm_builds_the_model_under_its_openai_name(model, name):
    llm = get_llm(
        model_name=model,
        model_provider=LlmServers.OPENAI,
        api_key=SecretStr('sk-test'),
        model_args={},
    )

    assert llm.model_name == name


# Two million input tokens and one million output tokens, so that swapped prices
# give another sum.
@pytest.mark.parametrize(
    'model, cost',
    [
        (ModelNames.GPT_6_3_ASTRA, 2 * 8.00 + 40.00),
        (ModelNames.GPT_6_2_SOL, 2 * 2.00 + 10.00),
        (ModelNames.GPT_6_1_TERRA, 2 * 1.00 + 5.00),
        (ModelNames.GPT_6_LUNA, 2 * 0.10 + 0.50),
    ],
)
def test_token_cost_uses_the_standard_price(model, cost):
    result = calculate_token_cost_for_one_model(
        params={'model_provider': LlmServers.OPENAI, 'model': model},
        token_usage={model: {'input_tokens': 2_000_000, 'output_tokens': 1_000_000}},
    )

    assert result['cost'] == pytest.approx(cost)
