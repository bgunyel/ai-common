"""`get_llm` refuses an OpenRouter `app_url` or `app_title` that cannot be a header.

`ChatOpenRouter` sends the two as the `HTTP-Referer` and `X-Title` headers.
Without the refusal the build, or later the call, fails with an error that does
not name the parameter. The refusal tests build the model without calling it,
and nothing is sent to OpenRouter.
"""
import openrouter
import pytest
from pydantic import SecretStr, ValidationError

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm

_PARAMETERS = ['app_url', 'app_title']

# One value for each thing that is refused.
_BAD_VALUES = ['Günlük', 'mine\n', ' mine']


def _build(model_args=None, **parameters):
    return get_llm(
        model_name=ModelNames.DEEPSEEK_V_3_2,
        model_provider=LlmServers.OPENROUTER,
        api_key=SecretStr('sk-or-test'),
        model_args=model_args or {},
        **parameters,
    )


def _refusal(model_args=None, **parameters):
    """The message of the `ValueError` that `get_llm` raises itself."""
    with pytest.raises(ValueError) as raised:
        _build(model_args, **parameters)

    # pydantic's `ValidationError` is a `ValueError` too.
    assert not isinstance(raised.value, ValidationError)
    return str(raised.value)


@pytest.mark.parametrize('parameter', _PARAMETERS)
@pytest.mark.parametrize('value', ['Günlük', 'https://ö.example'])
def test_a_non_ascii_value_is_refused(parameter, value):
    message = _refusal(**{parameter: value})

    assert message == f'{parameter} has a non-ASCII character, so it cannot be sent as an HTTP header.'


@pytest.mark.parametrize('parameter', _PARAMETERS)
@pytest.mark.parametrize('character', ['\0', '\n', '\v', '\f', '\r'], ids=repr)
@pytest.mark.parametrize(
    'template',
    ['{}mine', 'mi{}ne', 'mine{}'],
    ids=['at the start', 'in the middle', 'at the end'],
)
def test_a_control_character_that_no_header_can_hold_is_refused(parameter, character, template):
    message = _refusal(**{parameter: template.format(character)})

    assert message == (
        f'{parameter} has a NUL, a line break (LF or CR), a vertical tab or a form feed, '
        'so it cannot be sent as an HTTP header.'
    )


@pytest.mark.parametrize('parameter', _PARAMETERS)
@pytest.mark.parametrize('character', [' ', '\t'], ids=['space', 'tab'])
@pytest.mark.parametrize(
    'template',
    ['{}mine', 'mine{}', '{}'],
    ids=['at the start', 'at the end', 'alone'],
)
def test_a_space_or_a_tab_at_an_end_is_refused(parameter, character, template):
    message = _refusal(**{parameter: template.format(character)})

    assert message == f'{parameter} starts or ends with a space or a tab, so it cannot be sent as an HTTP header.'


# Every ASCII character but the five that are refused wherever they stand.
_ACCEPTED_INSIDE = ''.join(chr(code) for code in range(128) if chr(code) not in '\0\n\v\f\r')


@pytest.mark.parametrize('parameter', _PARAMETERS)
@pytest.mark.parametrize(
    'value',
    # `str.isprintable` is false for the control characters, and a plain
    # `str.strip` would take `\x1c` to `\x1f` off the ends. None is refused.
    [f'a{_ACCEPTED_INSIDE}b', '\x1cmine\x1d', '\x1emine\x1f'],
    ids=['all of ASCII inside', 'x1c and x1d at the ends', 'x1e and x1f at the ends'],
)
def test_no_more_than_that_is_refused(parameter, value):
    llm = _build(**{parameter: value})

    assert getattr(llm, parameter) == value


@pytest.mark.parametrize('parameter', _PARAMETERS)
@pytest.mark.parametrize('value', _BAD_VALUES)
def test_a_client_of_the_callers_own_is_not_checked(parameter, value):
    # Neither parameter has an effect on that client.
    client = openrouter.OpenRouter(api_key='sk-or-test')

    llm = _build({'client': client}, **{parameter: value})

    assert llm.client is client


@pytest.mark.parametrize('parameter', _PARAMETERS)
@pytest.mark.parametrize('value', _BAD_VALUES)
def test_a_client_of_none_is_checked(parameter, value):
    assert _refusal({'client': None}, **{parameter: value}).startswith(f'{parameter} ')


@pytest.mark.parametrize(
    'model_name, model_provider',
    [
        (ModelNames.GPT_5_1, LlmServers.ANTHROPIC),  # no Claude model in ModelNames
        (ModelNames.GEMINI_3_1_FLASH_LITE, LlmServers.GOOGLE),
        (ModelNames.GPT_OSS_120B, LlmServers.GROQ),
        (ModelNames.GPT_OSS_120B, LlmServers.OLLAMA),
        (ModelNames.GPT_5_1, LlmServers.OPENAI),
    ],
    ids=['Anthropic', 'Google', 'Groq', 'Ollama', 'OpenAI'],
)
@pytest.mark.parametrize('value', _BAD_VALUES)
def test_other_providers_are_not_checked(model_name, model_provider, value):
    get_llm(
        model_name=model_name,
        model_provider=model_provider,
        api_key=SecretStr('sk-test'),
        model_args={},
        app_url=value,
        app_title=value,
    )


@pytest.mark.parametrize(
    'parameter, header',
    [('app_url', 'HTTP-Referer'), ('app_url', 'http-referer'), ('app_title', 'X-Title'), ('app_title', 'x-title')],
)
def test_a_header_in_default_headers_does_not_lift_the_refusal(parameter, header):
    message = _refusal({'default_headers': {header: 'ok'}}, **{parameter: 'Günlük'})

    assert message.startswith(f'{parameter} ')


@pytest.mark.parametrize('parameter', _PARAMETERS)
def test_a_value_that_is_not_a_string_is_left_to_pydantic(parameter):
    with pytest.raises(ValidationError, match=parameter):
        _build(**{parameter: 5})


@pytest.mark.parametrize(
    'model_args, message',
    [
        ({'stream': True}, "model_args holds 'stream'"),
        ({'app_title': 'mine'}, "model_args holds 'app_title'"),
        ({'http_referer': 'mine'}, "model_args holds 'http_referer'"),
        ({'reasoning': {}, 'reasoning_effort': 'low'}, 'model_args sets one thing twice'),
    ],
    ids=['stream', 'a parameter', 'an SDK key', 'twice'],
)
def test_what_was_already_refused_keeps_its_message(model_args, message):
    assert _refusal(model_args, app_url='Günlük', app_title='Günlük').startswith(message)
