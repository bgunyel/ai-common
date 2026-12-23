"""`get_llm` routes OpenRouter app attribution to the client, not `model_kwargs`.

`ChatOpenRouter` turns `app_url` / `app_title` into the `HTTP-Referer` /
`X-Title` request headers, defaulting to LangChain's own docs URL and name. A
caller that wants its spend attributed to itself sets them through `get_llm`'s
own parameters: in `model_args` they are refused, and a `model_args` key that
is not a `ChatOpenRouter` field reaches `model_kwargs`, whose entries langchain
hands to the OpenRouter SDK call: `provider` is sent in the request body, and a
key the SDK does not know raises a `TypeError`. These tests pin both halves —
the values land on the client fields, and nowhere in `model_kwargs`. The
field-to-header mapping is langchain's, and is not tested here.
"""
import pytest
from pydantic import SecretStr

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm


_OPENROUTER_MODEL = ModelNames.DEEPSEEK_V_3_2


@pytest.fixture(autouse=True)
def _no_attribution_env(monkeypatch):
    # ChatOpenRouter reads its defaults from these; a value in the shell would
    # make the "keeps its own default" test assert the shell, not the library.
    monkeypatch.delenv('OPENROUTER_APP_URL', raising=False)
    monkeypatch.delenv('OPENROUTER_APP_TITLE', raising=False)


def _build(**kwargs):
    return get_llm(
        model_name=_OPENROUTER_MODEL,
        model_provider=LlmServers.OPENROUTER,
        api_key=SecretStr('sk-or-test'),
        model_args={'temperature': 0, 'body_only_key': 7},
        **kwargs,
    )


def test_app_url_and_app_title_reach_the_client_fields():
    llm = _build(app_url='https://example.org/app', app_title='example-app')

    assert llm.app_url == 'https://example.org/app'
    assert llm.app_title == 'example-app'


def test_app_url_and_app_title_stay_out_of_the_request_body():
    llm = _build(app_url='https://example.org/app', app_title='example-app')

    # Exactly the model_args remainder, and nothing the attribution added.
    assert llm.model_kwargs == {'body_only_key': 7}


def test_leaving_them_out_keeps_chatopenrouters_own_defaults():
    llm = _build()

    assert llm.app_url == 'https://docs.langchain.com'
    assert llm.app_title == 'LangChain'


def test_one_without_the_other_leaves_the_other_at_its_default():
    llm = _build(app_title='example-app')

    assert llm.app_title == 'example-app'
    assert llm.app_url == 'https://docs.langchain.com'


def test_a_passed_value_overrides_the_environment_variables(monkeypatch):
    monkeypatch.setenv('OPENROUTER_APP_URL', 'https://from-the-shell.example')
    monkeypatch.setenv('OPENROUTER_APP_TITLE', 'from-the-shell')

    llm = _build(app_url='https://example.org/app', app_title='example-app')

    assert llm.app_url == 'https://example.org/app'
    assert llm.app_title == 'example-app'


@pytest.mark.parametrize('variables_set', [False, True])
def test_an_empty_string_reaches_the_client_fields(monkeypatch, variables_set):
    # ChatOpenRouter sends no header for an empty field, so `''` must not be
    # taken for "not given".
    if variables_set:
        monkeypatch.setenv('OPENROUTER_APP_URL', 'https://from-the-shell.example')
        monkeypatch.setenv('OPENROUTER_APP_TITLE', 'from-the-shell')

    llm = _build(app_url='', app_title='')

    assert llm.app_url == ''
    assert llm.app_title == ''


@pytest.mark.parametrize(
    'model_name, model_provider',
    [
        # On these two the constructor moves an unknown keyword into
        # model_kwargs, so a leaked value would show there, and every call
        # would then fail.
        (ModelNames.GPT_5_1, LlmServers.ANTHROPIC),  # no alias entry: falls through to its own value
        (ModelNames.GPT_OSS_120B, LlmServers.GROQ),
    ],
)
def test_other_providers_ignore_them(model_name, model_provider):
    llm = get_llm(
        model_name=model_name,
        model_provider=model_provider,
        api_key=SecretStr('sk-test'),
        model_args={'temperature': 0},
        app_url='https://example.org/app',
        app_title='example-app',
    )

    assert llm.model_kwargs == {}
    assert not hasattr(llm, 'app_url')
    assert not hasattr(llm, 'app_title')
