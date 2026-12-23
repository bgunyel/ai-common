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
from openrouter.utils import RetryConfig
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


# The OpenRouter SDK's `chat.send` arguments for what a ChatOpenRouter field
# sets, each with a value and with every name of the field and a value for it.
_SDK_KEYS_FOR_A_FIELD = [
    ('server_url', 'https://sdk.example', ('openrouter_api_base', 'base_url'), 'https://field.example'),
    ('timeout_ms', 2000, ('request_timeout', 'timeout'), 1000),
    ('retries', RetryConfig(strategy='none', backoff=None, retry_connection_errors=False), ('max_retries',), 1),
]

_SDK_KEY_AND_FIELD_NAME = [
    pytest.param(sdk_key, sdk_value, field_key, field_value, id=f'{sdk_key}-{field_key}')
    for sdk_key, sdk_value, field_keys, field_value in _SDK_KEYS_FOR_A_FIELD
    for field_key in field_keys
]


@pytest.mark.parametrize('sdk_key, sdk_value, field_key, field_value', _SDK_KEY_AND_FIELD_NAME)
def test_an_sdk_key_with_its_field_is_refused(sdk_key, sdk_value, field_key, field_value):
    sdk, field = {sdk_key: sdk_value}, {field_key: field_value}
    nested_sdk, nested_field = {'model_kwargs': sdk}, {'model_kwargs': field}
    in_model_kwargs = " in its 'model_kwargs'"

    for model_args, first, second in [
        (sdk | field, f"'{sdk_key}'", f"'{field_key}'"),
        (field | sdk, f"'{field_key}'", f"'{sdk_key}'"),
        # The direct keys are read before the nested ones, in either order.
        (nested_sdk | field, f"'{field_key}'", f"'{sdk_key}'{in_model_kwargs}"),
        (field | nested_sdk, f"'{field_key}'", f"'{sdk_key}'{in_model_kwargs}"),
        (sdk | nested_field, f"'{sdk_key}'", f"'{field_key}'{in_model_kwargs}"),
        (nested_field | sdk, f"'{sdk_key}'", f"'{field_key}'{in_model_kwargs}"),
        ({'model_kwargs': sdk | field}, f"'{sdk_key}'{in_model_kwargs}", f"'{field_key}'{in_model_kwargs}"),
        ({'model_kwargs': field | sdk}, f"'{field_key}'{in_model_kwargs}", f"'{sdk_key}'{in_model_kwargs}"),
    ]:
        with pytest.raises(ValueError) as error:
            _build(model_args)

        assert str(error.value) == f"model_args sets one thing twice, with {first} and with {second}: pass only one of them."


# With a `client` of the caller's own, only the SDK's argument does anything, so
# "pass only one of them" could lead to keeping the key that does nothing.
_KEY_WITHOUT_EFFECT_AND_SDK_KEY = [
    *_SDK_KEY_AND_FIELD_NAME,
    pytest.param('x_open_router_categories', 'b', 'app_categories', ['a'], id='x_open_router_categories-app_categories'),
]


@pytest.mark.parametrize('sdk_key, sdk_value, field_key, field_value', _KEY_WITHOUT_EFFECT_AND_SDK_KEY)
def test_with_the_callers_client_the_refusal_names_the_key_that_works(sdk_key, sdk_value, field_key, field_value):
    client = OpenRouter(api_key='sk-or-test')
    sdk, field = {sdk_key: sdk_value}, {field_key: field_value}
    nested_sdk, nested_field = {'model_kwargs': sdk}, {'model_kwargs': field}
    in_model_kwargs = " in its 'model_kwargs'"

    for model_args, where_field, where_sdk in [
        (sdk | field, '', ''),
        (field | sdk, '', ''),
        (nested_sdk | field, '', in_model_kwargs),
        (field | nested_sdk, '', in_model_kwargs),
        (sdk | nested_field, in_model_kwargs, ''),
        (nested_field | sdk, in_model_kwargs, ''),
        ({'model_kwargs': field | sdk}, in_model_kwargs, in_model_kwargs),
        ({'model_kwargs': sdk | field}, in_model_kwargs, in_model_kwargs),
    ]:
        with pytest.raises(ValueError) as error:
            _build(model_args | {'client': client})

        assert str(error.value) == (
            f"model_args sets one thing twice, with '{field_key}'{where_field} and with '{sdk_key}'{where_sdk}: "
            f"'{field_key}'{where_field} has no effect with a `client` of your own, "
            f"so pass only '{sdk_key}'{where_sdk}."
        )


@pytest.mark.parametrize('sdk_key, sdk_value, field_key, field_value', _KEY_WITHOUT_EFFECT_AND_SDK_KEY)
def test_with_a_client_of_none_the_refusal_is_the_usual_one(sdk_key, sdk_value, field_key, field_value):
    with pytest.raises(ValueError) as error:
        _build({field_key: field_value, sdk_key: sdk_value, 'client': None})

    assert str(error.value) == (
        f"model_args sets one thing twice, with '{field_key}' and with '{sdk_key}': pass only one of them."
    )


@pytest.mark.parametrize('client', [None, OpenRouter(api_key='sk-or-test')], ids=['no client', 'own client'])
@pytest.mark.parametrize('sdk_key, sdk_value, field_key, field_value', _KEY_WITHOUT_EFFECT_AND_SDK_KEY)
def test_an_sdk_key_with_its_field_is_refused_whatever_the_values_are(sdk_key, sdk_value, field_key, field_value, client):
    # By the keys, not the values, so also where one of them is `None`.
    for model_args in [{sdk_key: None, field_key: field_value}, {sdk_key: sdk_value, field_key: None}]:
        with pytest.raises(ValueError) as error:
            _build(model_args | {'client': client})

        # Which key is named first depends on whether there is a client.
        message = str(error.value)
        assert message.startswith('model_args sets one thing twice, with ')
        assert f"'{sdk_key}'" in message and f"'{field_key}'" in message


# Both keys of each of these work on a client of the caller's own, or neither
# does, so there is no one key to name.
@pytest.mark.parametrize(
    'model_args, first, second',
    [
        ({'base_url': 'https://a', 'openrouter_api_base': 'https://b'}, "'base_url'", "'openrouter_api_base'"),
        ({'timeout': 1, 'request_timeout': 2}, "'timeout'", "'request_timeout'"),
        ({'reasoning_effort': 'high', 'reasoning': {'effort': 'low'}}, "'reasoning_effort'", "'reasoning'"),
        ({'provider': {}, 'openrouter_provider': {}}, "'provider'", "'openrouter_provider'"),
        # The same SDK key, directly and in `model_kwargs`.
        *[
            ({sdk_key: value, 'model_kwargs': {sdk_key: value}},
             f"'{sdk_key}'", f"'{sdk_key}' in its 'model_kwargs'")
            for sdk_key, value in [('server_url', 'https://a'), ('timeout_ms', 1),
                                   ('retries', None), ('x_open_router_categories', 'a')]
        ],
    ],
)
def test_with_the_callers_client_other_double_settings_get_the_usual_refusal(model_args, first, second):
    with pytest.raises(ValueError) as error:
        _build(model_args | {'client': OpenRouter(api_key='sk-or-test')})

    assert str(error.value) == f"model_args sets one thing twice, with {first} and with {second}: pass only one of them."


@pytest.mark.parametrize('client', [None, OpenRouter(api_key='sk-or-test')], ids=['no client', 'own client'])
@pytest.mark.parametrize('sdk_key, sdk_value', [(key, value) for key, value, _, _ in _SDK_KEYS_FOR_A_FIELD])
def test_an_sdk_key_alone_goes_into_model_kwargs(sdk_key, sdk_value, client):
    for model_args, _ in _direct_and_nested(sdk_key, sdk_value):
        llm = _build(model_args | {'client': client})

        assert llm.model_kwargs == {sdk_key: sdk_value}
