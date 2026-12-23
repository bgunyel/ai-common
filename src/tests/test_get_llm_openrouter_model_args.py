"""`get_llm` sorts OpenRouter `model_args` into client fields and `model_kwargs`.

`ChatOpenRouter` refuses its own fields inside `model_kwargs`, so a setting it
has as a field (`max_tokens`, `seed`, ...) has to be a constructor argument,
and only what it has no field for (`provider`, ...) belongs in `model_kwargs`.
Langchain hands those to the OpenRouter SDK call: `provider` is sent in the
request body, and a key the SDK does not know makes the call fail. The models
are built here and never called.
"""
import pytest
from langchain_openrouter import ChatOpenRouter
from openrouter import OpenRouter
from pydantic import Field, SecretStr, ValidationError

from ai_common.enums import LlmServers, ModelNames
from ai_common.llm import get_llm

# ChatOpenRouter would move a key that is not a field into `model_kwargs` itself,
# with a warning. The result is the same, so only the warning tells that apart
# from `get_llm`'s move.
pytestmark = pytest.mark.filterwarnings('error')


def _build(model_args):
    return get_llm(
        model_name=ModelNames.DEEPSEEK_V_3_2,
        model_provider=LlmServers.OPENROUTER,
        api_key=SecretStr('sk-or-test'),
        model_args=model_args,
    )


@pytest.mark.parametrize(
    'field, value',
    [('max_tokens', 400), ('seed', 1), ('max_retries', 1), ('streaming', True)],
)
def test_a_setting_chatopenrouter_has_as_a_field_is_set_on_the_model(field, value):
    llm = _build({field: value})

    assert getattr(llm, field) == value
    assert llm.model_kwargs == {}


def test_a_key_that_is_not_a_field_goes_into_model_kwargs():
    llm = _build({'provider': {'order': ['x']}})

    assert llm.model_kwargs == {'provider': {'order': ['x']}}


@pytest.mark.parametrize(
    'model_args',
    [{'x_open_router_categories': 'b'}, {'model_kwargs': {'x_open_router_categories': 'b'}}],
)
def test_x_open_router_categories_alone_goes_into_model_kwargs(model_args):
    llm = _build(model_args)

    assert llm.model_kwargs == {'x_open_router_categories': 'b'}


def test_fields_and_other_keys_work_together():
    llm = _build({'max_tokens': 400, 'provider': {'order': ['x']}})

    assert llm.max_tokens == 400
    assert llm.model_kwargs == {'provider': {'order': ['x']}}


@pytest.mark.parametrize(
    'alias, field, value',
    [('timeout', 'request_timeout', 5000), ('stop_sequences', 'stop', ['END'])],
)
def test_a_setting_given_by_its_alias_is_set_on_the_model(alias, field, value):
    llm = _build({alias: value})

    assert getattr(llm, field) == value
    assert llm.model_kwargs == {}


def test_the_field_names_come_from_the_chatopenrouter_class(monkeypatch):
    # A field that only a later langchain-openrouter would have.
    class LaterChatOpenRouter(ChatOpenRouter):
        later_field: int | None = Field(default=None, alias='later_alias')

    monkeypatch.setattr('ai_common.llm.ChatOpenRouter', LaterChatOpenRouter)

    for key in ('later_field', 'later_alias'):
        llm = _build({key: 7})

        assert llm.later_field == 7
        assert llm.model_kwargs == {}


def test_empty_model_args_keep_the_defaults():
    llm = _build({})

    assert llm.temperature == 0
    assert llm.top_p == 0.95
    assert llm.reasoning == {'effort': None, 'summary': 'auto'}
    assert llm.model_kwargs == {}


def test_reasoning_effort_becomes_the_reasoning_block():
    llm = _build({'reasoning_effort': 'high'})

    assert llm.reasoning == {'effort': 'high', 'summary': 'auto'}


def test_reasoning_is_used_as_is():
    llm = _build({'reasoning': {'max_tokens': 2000}})

    assert llm.reasoning == {'max_tokens': 2000}


def test_the_callers_model_kwargs_are_merged_with_the_other_keys():
    llm = _build({'model_kwargs': {'top_k': 5}, 'provider': {'order': ['x']}})

    assert llm.model_kwargs == {'top_k': 5, 'provider': {'order': ['x']}}


def test_model_kwargs_of_none_is_the_same_as_none_given():
    llm = _build({'model_kwargs': None, 'provider': {'order': ['x']}})

    assert llm.model_kwargs == {'provider': {'order': ['x']}}


@pytest.mark.parametrize(
    'model_args, first, second',
    [
        # The same key, directly and in `model_kwargs`.
        ({'top_k': 6, 'model_kwargs': {'top_k': 5}}, 'top_k', 'top_k'),
        ({'reasoning_effort': 'low', 'model_kwargs': {'reasoning_effort': 'high'}},
         'reasoning_effort', 'reasoning_effort'),
        # Two keys for one field.
        ({'reasoning': {'effort': 'low'}, 'reasoning_effort': 'high'}, 'reasoning', 'reasoning_effort'),
        ({'reasoning': {'effort': 'low'}, 'model_kwargs': {'reasoning_effort': 'high'}},
         'reasoning', 'reasoning_effort'),
        ({'openrouter_provider': {'order': ['x']}, 'provider': {'data_collection': 'deny'}},
         'openrouter_provider', 'provider'),
        ({'openrouter_provider': {'order': ['x']}, 'model_kwargs': {'provider': {'data_collection': 'deny'}}},
         'openrouter_provider', 'provider'),
        ({'app_categories': ['a'], 'x_open_router_categories': 'b'},
         'app_categories', 'x_open_router_categories'),
        ({'app_categories': ['a'], 'model_kwargs': {'x_open_router_categories': 'b'}},
         'app_categories', 'x_open_router_categories'),
        # By the keys, not the values.
        ({'app_categories': None, 'x_open_router_categories': 'b'},
         'app_categories', 'x_open_router_categories'),
        ({'app_categories': ['a'], 'x_open_router_categories': None},
         'app_categories', 'x_open_router_categories'),
        ({'app_categories': None, 'model_kwargs': {'x_open_router_categories': 'b'}},
         'app_categories', 'x_open_router_categories'),
        ({'app_categories': ['a'], 'model_kwargs': {'x_open_router_categories': None}},
         'app_categories', 'x_open_router_categories'),
        # A field's name and its alias.
        ({'stop': ['a'], 'stop_sequences': ['b']}, 'stop', 'stop_sequences'),
        ({'timeout': 1, 'request_timeout': 2}, 'timeout', 'request_timeout'),
        ({'base_url': 'https://a', 'openrouter_api_base': 'https://b'}, 'base_url', 'openrouter_api_base'),
    ],
)
def test_one_setting_given_twice_is_refused(model_args, first, second):
    with pytest.raises(ValueError, match=f"twice, with '{first}' and with '{second}'"):
        _build(model_args)


@pytest.mark.parametrize(
    'model_args',
    [{'streaming': True, 'stream': False}, {'streaming': True, 'model_kwargs': {'stream': False}}],
)
def test_streaming_with_stream_is_refused(model_args):
    with pytest.raises(ValueError, match="'stream'.*'streaming'"):
        _build(model_args)


def test_reasoning_effort_in_model_kwargs_is_refused():
    # It would be sent beside the default reasoning block.
    with pytest.raises(ValueError, match="'reasoning_effort' in its 'model_kwargs': pass it directly"):
        _build({'model_kwargs': {'reasoning_effort': 'high'}})


def test_a_field_inside_the_callers_model_kwargs_is_refused_by_chatopenrouter():
    with pytest.raises(ValidationError, match='max_tokens.*should be specified explicitly'):
        _build({'model_kwargs': {'max_tokens': 400}})


@pytest.mark.parametrize(
    'key, parameter, value',
    [
        *[
            (key, parameter, value)
            for key, parameter in [
                ('model', 'model_name'),
                ('model_name', 'model_name'),
                ('api_key', 'api_key'),
                ('openrouter_api_key', 'api_key'),
            ]
            for value in ('x', None)
        ],
        # `None` for these two says more, and has its own test below. An empty
        # string is not `None`.
        *[(key, key, value) for key in ('app_url', 'app_title') for value in ('x', '')],
    ],
)
def test_a_key_get_llm_has_a_parameter_for_is_refused(key, parameter, value):
    with pytest.raises(ValueError) as error:
        _build({key: value})

    assert str(error.value) == f"model_args holds '{key}': use get_llm's `{parameter}` parameter instead."


@pytest.mark.parametrize('key', ['app_url', 'app_title'])
def test_the_refusal_of_a_none_app_header_says_how_to_send_none(key):
    # ChatOpenRouter reads `None` as "send no header", get_llm's parameter as
    # "not given", so naming the parameter alone would keep the default header.
    with pytest.raises(ValueError) as error:
        _build({key: None})

    assert str(error.value) == (
        f"model_args holds '{key}': use get_llm's `{key}` parameter instead. "
        "To send no header, pass it an empty string: `None` keeps the default."
    )


# The OpenRouter SDK's `chat.send` arguments for what `app_url` and `app_title`
# set.
_SDK_ATTRIBUTION_KEYS = [('http_referer', 'app_url'), ('x_open_router_title', 'app_title')]

# The refusal goes by the key, so it is the same for each of these.
_SDK_ATTRIBUTION_VALUES = ['https://other.example', '', None]


def _direct_and_nested(key, value):
    """`model_args` holding `key` each way, with what the refusal says of where it is."""
    return [({key: value}, ''), ({'model_kwargs': {key: value}}, " in its 'model_kwargs'")]


@pytest.mark.parametrize('value', _SDK_ATTRIBUTION_VALUES)
@pytest.mark.parametrize('key, parameter', _SDK_ATTRIBUTION_KEYS)
def test_an_sdk_attribution_key_is_refused(key, parameter, value):
    # Unlike `app_url` / `app_title`, `None` never meant "send no header" here,
    # so no value gets the hint about the empty string.
    for model_args, where in _direct_and_nested(key, value):
        with pytest.raises(ValueError) as error:
            _build(model_args)

        assert str(error.value) == f"model_args holds '{key}'{where}: use get_llm's `{parameter}` parameter instead."


@pytest.mark.parametrize('value', _SDK_ATTRIBUTION_VALUES)
@pytest.mark.parametrize('key, parameter', _SDK_ATTRIBUTION_KEYS)
def test_with_the_callers_client_the_refusal_names_that_client(key, parameter, value):
    # `app_url` / `app_title` have no effect on a client of the caller's own.
    client = OpenRouter(api_key='sk-or-test')

    for model_args, where in _direct_and_nested(key, value):
        with pytest.raises(ValueError) as error:
            _build(model_args | {'client': client})

        assert str(error.value) == (
            f"model_args holds '{key}'{where}: with a `client` of your own, set `{key}` on that client instead."
        )


@pytest.mark.parametrize('value', _SDK_ATTRIBUTION_VALUES)
@pytest.mark.parametrize('key, parameter', _SDK_ATTRIBUTION_KEYS)
def test_a_client_of_none_is_the_same_as_none_given(key, parameter, value):
    for model_args, where in _direct_and_nested(key, value):
        with pytest.raises(ValueError) as error:
            _build(model_args | {'client': None})

        assert str(error.value) == f"model_args holds '{key}'{where}: use get_llm's `{parameter}` parameter instead."


def test_two_builds_from_one_dictionary_are_the_same():
    model_args = {'temperature': 0.7, 'top_p': 0.5, 'reasoning_effort': 'high'}

    for llm in (_build(model_args), _build(model_args)):
        assert llm.temperature == 0.7
        assert llm.top_p == 0.5
        assert llm.reasoning == {'effort': 'high', 'summary': 'auto'}
