from typing import Any
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_openrouter import ChatOpenRouter
from ollama import Client
from pydantic import SecretStr

from .enums import LlmServers, ModelNames
from .tools import _check_and_pull_ollama_model


MODEL_NAME_ALIAS_DICT = {
        ModelNames.DEEPSEEK_V_3_2: {
            LlmServers.OLLAMA: 'deepseek-v3.2:cloud',
            LlmServers.OPENROUTER: 'deepseek/deepseek-v3.2',
        },
        ModelNames.DEEPSEEK_V_4_FLASH: {
            LlmServers.OPENROUTER: 'deepseek/deepseek-v4-flash'
        },
        ModelNames.DEEPSEEK_V_4_FLASH_0731: {
            LlmServers.OPENROUTER: 'deepseek/deepseek-v4-flash-0731'
        },
        ModelNames.DEEPSEEK_V_4_PRO_0813: {
            LlmServers.OPENROUTER: 'deepseek/deepseek-v4-pro-0813'
        },
        ModelNames.GEMINI_3_1_FLASH_LITE: {
            LlmServers.GOOGLE: 'gemini-3.1-flash-lite',
            LlmServers.OPENROUTER: 'google/gemini-3.1-flash-lite',
        },
        ModelNames.GEMINI_3_6_FLASH: {
            LlmServers.OPENROUTER: 'google/gemini-3.6-flash'
        },
        ModelNames.GEMINI_3_7_FLASH: {
            LlmServers.OPENROUTER: 'google/gemini-3.7-flash'
        },
        ModelNames.GLM_5: {
            LlmServers.OLLAMA: 'glm-5:cloud'
        },
        ModelNames.GLM_5_3: {
            LlmServers.OPENROUTER: 'z-ai/glm-5.3'
        },
        ModelNames.GPT_OSS_120B: {
            LlmServers.GROQ: 'openai/gpt-oss-120b',
            LlmServers.OLLAMA: 'gpt-oss:120b'
        },
        ModelNames.GPT_OSS_20B: {
            LlmServers.GROQ: 'openai/gpt-oss-20b',
            LlmServers.OLLAMA: 'gpt-oss:20b'
        },
        ModelNames.GROK_4_6: {
            LlmServers.OPENROUTER: 'x-ai/grok-4.6'
        },
        ModelNames.KIMI_K2_0905: {
            LlmServers.GROQ: 'moonshotai/kimi-k2-instruct-0905',
            LlmServers.OLLAMA: 'kimi-k2:1t-cloud'
        },
        ModelNames.KIMI_K3: {
            LlmServers.OPENROUTER: 'moonshotai/kimi-k3'
        },
        ModelNames.KIMI_K_2_5: {
            LlmServers.OLLAMA: 'kimi-k2.5:cloud'
        },
        ModelNames.MIMO_V_2_5: {
            LlmServers.OPENROUTER: 'xiaomi/mimo-v2.5'
        },
        ModelNames.MINIMAX_M_2_5: {
            LlmServers.OLLAMA: 'minimax-m2.5:cloud'
        },
        ModelNames.MINIMAX_M_2_7: {
            LlmServers.OLLAMA: 'minimax-m2.7:cloud'
        },
        ModelNames.MINIMAX_M_3: {
            LlmServers.OPENROUTER: 'minimax/minimax-m3'
        },
        ModelNames.NEMOTRON_3_SUPER: {
            LlmServers.OLLAMA: 'nemotron-3-super:cloud'
        },
        ModelNames.QWEN_3_5: {
            LlmServers.OLLAMA: 'qwen3.5:397b-cloud'
        },
        ModelNames.QWEN_3_7_FLASH: {
            LlmServers.OPENROUTER: 'qwen/qwen3.7-flash'
        },
        ModelNames.QWEN_3_8_27B: {
            LlmServers.OPENROUTER: 'qwen/qwen3.8-27b'
        },
        ModelNames.QWEN_3_8_2_4T_A95B: {
            LlmServers.OPENROUTER: 'qwen/qwen3.8-2.4t-a95b'
        },
        ModelNames.QWEN_3_8_MAX: {
            LlmServers.OPENROUTER: 'qwen/qwen3.8-max'
        },

    }

# How long an OpenRouter request may go without receiving anything, in
# milliseconds, when the caller sets no timeout.
_OPENROUTER_TIMEOUT_MS = 120_000

# The two `model_args` keys that the OpenAI branch reads as the reasoning
# setting. It turns `reasoning_effort` into the `reasoning` block.
_OPENAI_REASONING_KEYS = ('reasoning', 'reasoning_effort')

# `model_args` keys the OpenRouter branch refuses, each with the `get_llm`
# parameter that sets the same thing.
_OPENROUTER_KEYS_WITH_A_PARAMETER = {
    'model': 'model_name',
    'model_name': 'model_name',
    'api_key': 'api_key',
    'openrouter_api_key': 'api_key',
    'app_url': 'app_url',
    'app_title': 'app_title',
}

# The OpenRouter SDK's `chat.send` arguments for what the `app_url` and
# `app_title` parameters set. They reach that call through `model_kwargs`, so
# they are refused there as well as directly. The error names the parameter,
# or the caller's own `client` when there is one.
_OPENROUTER_SDK_KEYS_WITH_A_PARAMETER = {
    'http_referer': 'app_url',
    'x_open_router_title': 'app_title',
}

# The OpenRouter SDK's `chat.send` arguments for what a `ChatOpenRouter` field
# sets. They reach that call through `model_kwargs` and win over the field. With
# a `client` of the caller's own the field has no effect, and they still work.
_OPENROUTER_FIELD_BY_SDK_KEY = {
    'server_url': 'openrouter_api_base',
    'timeout_ms': 'request_timeout',
    'retries': 'max_retries',
    'x_open_router_categories': 'app_categories',
}

# Keys that set the same thing as a `ChatOpenRouter` field without being a name
# or an alias of it: `reasoning_effort` is `get_llm`'s own, `provider` is what
# ChatOpenRouter calls that field in the request body, and the rest are the
# SDK's, above.
_OPENROUTER_FIELD_BY_OTHER_KEY = {
    'reasoning_effort': 'reasoning',
    'provider': 'openrouter_provider',
    **_OPENROUTER_FIELD_BY_SDK_KEY,
}


def _check_openrouter_header_value(parameter: str, value: str) -> None:
    """Raise `ValueError` if `value` cannot be sent as an HTTP header.

    Refused are a non-ASCII character, which fails at the build, and what
    fails on the call: NUL, LF, VT, FF or CR anywhere, and a space or a tab at
    either end. Everything else can be sent, other control characters included.
    `value` is not encoded or repaired.
    """
    if not value.isascii():
        problem = 'has a non-ASCII character'
    elif any(character in value for character in '\0\n\v\f\r'):
        problem = 'has a NUL, a line break (LF or CR), a vertical tab or a form feed'
    elif value != value.strip(' \t'):
        problem = 'starts or ends with a space or a tab'
    else:
        return
    raise ValueError(f'{parameter} {problem}, so it cannot be sent as an HTTP header.')


def _check_openrouter_retries(value: Any, where: str, own_client: bool) -> None:
    """Raise `ValueError` if `value`, a `retries`, is not one the SDK understands.

    `where` is what the error says after the key, for one that was nested.
    """
    # Not at the top: langchain-openrouter too imports the SDK only when it
    # builds a client.
    from openrouter.types.basemodel import Unset
    from openrouter.utils import RetryConfig

    # An `Unset` is the SDK's "not given": its `UNSET`, or a copy of it.
    if value is None or isinstance(value, (RetryConfig, Unset)):
        return
    message = (
        f"model_args holds 'retries'{where}: `retries` takes a `RetryConfig` (from `openrouter.utils`), "
        'or `None` for no retries.'
    )
    # `max_retries` has no effect on a client of the caller's own.
    if not own_client:
        message += ' For a number, pass `max_retries` directly in model_args instead.'
    raise ValueError(message)


def _check_openai_reasoning_keys(model_args: dict[str, Any]) -> None:
    """Raise `ValueError` for a reasoning setting given twice, or nested.

    The two keys set one thing, and the OpenAI branch reads only a direct one to
    decide what to drop. The keys count, not the values: a `None` is given too.
    """
    direct = [key for key in model_args if key in _OPENAI_REASONING_KEYS]
    nested = [key for key in model_args.get('model_kwargs') or {} if key in _OPENAI_REASONING_KEYS]
    given = [*(f"'{key}'" for key in direct), *(f"'{key}' in its 'model_kwargs'" for key in nested)]
    if len(given) > 1:
        raise ValueError(f"model_args sets one thing twice, with {given[0]} and with {given[1]}: pass only one of them.")
    if nested:
        raise ValueError(f"model_args holds '{nested[0]}' in its 'model_kwargs': pass it directly in model_args instead.")


def load_ollama_model(model_name: str, ollama_url: str) -> None:
    _check_and_pull_ollama_model(model_name=model_name, ollama_url=ollama_url)
    ollama_client = Client(host=ollama_url)
    ollama_client.generate(model=model_name)  # Generate w/ prompt loads the model to memory


def get_model_name_alias(model_name: ModelNames, model_provider: LlmServers) -> str:
    alias = MODEL_NAME_ALIAS_DICT[model_name][model_provider] if model_name in MODEL_NAME_ALIAS_DICT.keys() else model_name.value
    return alias

def get_llm(model_name: ModelNames,
            model_provider: LlmServers,
            api_key: SecretStr,
            model_args: dict[str, Any],
            app_url: str | None = None,
            app_title: str | None = None) -> BaseChatModel:
    """Build a chat model for `model_name` on `model_provider`.

    `app_url` / `app_title` are OpenRouter app attribution, read only by the
    OpenRouter branch (which says why); every other provider ignores them, so
    a caller can pass one definition of them without knowing the provider.
    On OpenRouter `None` means "not given", so `ChatOpenRouter`'s own default
    stays: `OPENROUTER_APP_URL` / `OPENROUTER_APP_TITLE` if set, otherwise
    LangChain's own value. An empty string sends no header. The SDK's variables
    below still apply to a setting that is not given.

    Both are sent as HTTP headers, so on OpenRouter a string that cannot be one
    raises a `ValueError` naming the parameter: one with a non-ASCII character,
    with a NUL, LF, CR, vertical tab or form feed anywhere, or with a space or a
    tab at the start or the end. It does so even where a header in
    `default_headers` would replace the value. Every other string is accepted as
    it is: nothing is encoded or stripped, so pass an ASCII title, and an
    international domain name in its ASCII form. There is no such check with a
    `client` of the caller's own, or on other providers, where the two have no
    effect. The environment variables are not checked.

    The OpenRouter SDK reads three more variables itself:
    `OPENROUTER_HTTP_REFERER` (replaces the `HTTP-Referer` header),
    `OPENROUTER_X_OPEN_ROUTER_TITLE` (adds `X-OpenRouter-Title` beside
    `X-Title`) and `OPENROUTER_X_OPEN_ROUTER_CATEGORIES` (replaces
    `X-OpenRouter-Categories`). A given `app_url`, `app_title` or
    `app_categories` (a `model_args` key) cancels the first, second or third of
    these variables respectively, and no other. An empty value counts as given:
    `''` or `[]` sends no header for that setting, whatever the variables are.
    With `None`, or the setting left out, its variable still applies. A string
    given as `x_open_router_categories` in `model_args` wins over the third
    variable too, and `''` sends no categories header. The environment is never
    changed.

    They are parameters rather than `model_args` keys, and the OpenRouter
    branch refuses them there. Every other branch forwards `model_args` whole
    into its constructor, so a provider-agnostic caller that put them there
    would hand them to that provider instead, and on Anthropic, Groq and OpenAI
    every call to the model would raise a `TypeError` before a request is sent
    (measured against this lock).

    `model_args` is never changed, so one dictionary can build many models.
    Anthropic, Groq, OpenAI and OpenRouter raise `ValueError` for `stream`,
    directly or in a nested `model_kwargs`, whatever its value: remove it, or
    pass `streaming: True` to make `invoke` stream as well. `streaming: False`
    is not a replacement for `stream: False`: it makes `.stream()` and
    `.astream()` send one ordinary request.
    OpenRouter takes every `ChatOpenRouter` field in it, by name or alias, as a
    constructor argument and puts the rest in `model_kwargs`, which go to the
    SDK call: `provider` is sent in the request body, and a key the SDK does not
    know makes the call raise a `TypeError`. It raises
    `ValueError` for a key that one of the parameters above already sets, for
    `reasoning_effort` in a nested `model_kwargs`, and for one setting given
    twice: the same key directly and in a nested `model_kwargs`, a field's name
    and its alias, or two keys for one field. Those are `reasoning_effort` and
    `reasoning`, `provider` and `openrouter_provider`, and four arguments of
    the SDK's `chat.send` beside the field each one overrides:
    `x_open_router_categories` (`app_categories`), `server_url` (`base_url` /
    `openrouter_api_base`), `timeout_ms` (`timeout` / `request_timeout`) and
    `retries` (`max_retries`). Each of the four alone is passed to every SDK
    call. `timeout` and `timeout_ms` are both in milliseconds. Without either,
    or with `None`, a request may go 120 seconds without receiving anything
    before it is cut off, and it is then retried. `retries` takes the SDK's
    `RetryConfig`, or `None` for no retries, not a number as `max_retries` does:
    any other value raises a `ValueError`, except the SDK's `UNSET`, which the
    SDK reads as not given.
    The SDK's `http_referer` and `x_open_router_title` set what `app_url` and
    `app_title` set, so they raise `ValueError` too, directly or in a nested
    `model_kwargs`, whatever their value. With a `client` in `model_args`,
    `app_url`, `app_title`, `app_categories`, `base_url`, `timeout` and
    `max_retries` have no effect. Set `http_referer` and `x_open_router_title`
    on that client. In place of `app_categories`, `base_url`, `timeout` and
    `max_retries`, pass `x_open_router_categories` (a comma-separated string),
    `server_url`, `timeout_ms` and `retries` in `model_args`, or set them on
    that client (where `retries` is called `retry_config`). One of these given
    with the field it replaces raises a `ValueError` that says which of the two
    to pass.
    That client is never changed; a `client` of `None` is the same as none
    given.
    On OpenRouter a `max_retries` of 0 or below turns retries off, unless
    `model_args` holds a `client`, whose own retry settings are kept. `retries`
    in `model_args` overrides those settings on the model's calls.
    Groq takes `top_p` only in `model_kwargs`, so a `top_p` given directly is
    added to a nested `model_kwargs`, whose other keys are kept. `top_p` given
    in both places raises `ValueError`, even with equal values.
    On OpenAI a reasoning setting is optional. `temperature` and `top_p` are
    dropped, without an error, unless the effort is `"none"`; a missing effort
    drops them too. To keep them, pass `reasoning_effort: "none"` or a
    `reasoning` block with `"effort": "none"`, even on a model whose own default
    is `"none"`. `reasoning` and `reasoning_effort` together raise a
    `ValueError`, even when one is `None`. Either key in a nested `model_kwargs`
    raises one too, whatever its value: pass it directly in `model_args`.
    A `logprobs` given directly in `model_args` is always dropped on OpenAI, at
    every effort and without an error, so a caller who asks for it gets none: the
    Responses API, which is used here, has no such argument.
    """
    # The branches below take keys out of `model_args`, and the constructors
    # write unknown keys into the `model_kwargs` they are given.
    model_args = dict(model_args)
    if model_args.get('model_kwargs') is not None:
        model_args['model_kwargs'] = dict(model_args['model_kwargs'])

    # None of these chat models has a `stream` field (theirs is `streaming`),
    # so a `stream` would go into the request, where a true value makes `invoke`
    # raise an `AttributeError` that does not name it.
    if model_provider in (LlmServers.ANTHROPIC, LlmServers.GROQ, LlmServers.OPENAI, LlmServers.OPENROUTER):
        if 'stream' in model_args:
            raise ValueError("model_args holds 'stream': remove it, or use 'streaming': True to make 'invoke' stream as well.")
        if 'stream' in (model_args.get('model_kwargs') or {}):
            raise ValueError("model_args holds 'stream' in its 'model_kwargs': remove it, or put 'streaming': True directly in model_args to make 'invoke' stream as well.")

    # model_name_str = MODEL_NAME_ALIAS_DICT[model_name.value][model_provider.value] if model_name.value in MODEL_NAME_ALIAS_DICT.keys() else model_name.value
    model_name_str = get_model_name_alias(model_name=model_name, model_provider=model_provider)

    llm = None
    match model_provider:
        case LlmServers.ANTHROPIC:
            llm = ChatAnthropic(
                model_name = model_name_str,
                api_key = api_key,
                stop = None,
                timeout = None,
                **model_args,
            )
        case LlmServers.GOOGLE:
            # https://ai.google.dev/gemini-api/docs/gemini-3#temperature
            if ('temperature' in model_args.keys()) and (model_name_str.startswith('gemini-3')):
                model_args['temperature'] = 1.0

            if ('reasoning' in model_args.keys()) and ('thinking_level' not in model_args.keys()):
                model_args['thinking_level'] = model_args.pop('reasoning')
            if ('reasoning_effort' in model_args.keys()) and ('thinking_level' not in model_args.keys()):
                model_args['thinking_level'] = model_args.pop('reasoning_effort')

            llm = ChatGoogleGenerativeAI(
                model = model_name_str,
                api_key = api_key,
                max_tokens=None,
                timeout=None,
                **model_args,
            )
        case LlmServers.GROQ:
            if 'top_p' in model_args.keys():
                # ChatGroq has no `top_p` field. It would move the key into
                # `model_kwargs` itself, but with a warning.
                model_kwargs = model_args.get('model_kwargs') or {}
                if 'top_p' in model_kwargs:
                    raise ValueError("model_args sets one thing twice, with 'top_p' and with 'top_p' in its 'model_kwargs': pass only one of them.")
                model_args['model_kwargs'] = model_kwargs | {'top_p': model_args.pop('top_p')}
            if ('reasoning' in model_args.keys()) and ('reasoning_effort' not in model_args.keys()):
                model_args['reasoning_effort'] = model_args.pop('reasoning')

            llm = ChatGroq(
                model = model_name_str,
                api_key = api_key,
                service_tier = "auto",
                **model_args,
            )
        case LlmServers.OPENAI:
            _check_openai_reasoning_keys(model_args)

            if 'reasoning_effort' in model_args:
                model_args['reasoning'] = {
                    'effort': model_args.pop('reasoning_effort'),
                    'summary': 'auto',
                }

            # The Responses API, which is always used here, has no `logprobs`
            # argument: a model with it set raises a `TypeError` on every call.
            _ = model_args.pop('logprobs', 'N/A')

            # A missing effort counts as not `'none'`, even where the model's own
            # default is `'none'`. No effort is filled in.
            if (model_args.get('reasoning') or {}).get('effort') != 'none':
                _ = model_args.pop('top_p', 'N/A')
                _ = model_args.pop('temperature', 'N/A')

            llm = ChatOpenAI(
                model = model_name_str,
                api_key = api_key,
                use_responses_api = True,
                **model_args,
            )
        case LlmServers.OLLAMA:

            if ('reasoning' not in model_args.keys()) and ('reasoning_effort' in model_args.keys()):
                model_args['reasoning'] = model_args.pop('reasoning_effort')

            llm = ChatOllama(
                model = model_name_str,
                client_kwargs={
                    'headers': {'Authorization': f'Bearer {api_key.get_secret_value()}'}
                },
                base_url = "https://ollama.com",
                **model_args,
            )
        case LlmServers.OPENROUTER:
            for key, parameter in _OPENROUTER_KEYS_WITH_A_PARAMETER.items():
                if key in model_args:
                    message = f"model_args holds '{key}': use get_llm's `{parameter}` parameter instead."
                    # In `model_args` a `None` would have meant "send no
                    # header". These two parameters read it as "not given".
                    if key in ('app_url', 'app_title') and model_args[key] is None:
                        message += " To send no header, pass it an empty string: `None` keeps the default."
                    raise ValueError(message)
            for key, parameter in _OPENROUTER_SDK_KEYS_WITH_A_PARAMETER.items():
                if key in model_args:
                    where = ''
                elif key in (model_args.get('model_kwargs') or {}):
                    where = " in its 'model_kwargs'"
                else:
                    continue
                if model_args.get('client') is not None:
                    # The parameters have no effect on the caller's client.
                    raise ValueError(f"model_args holds '{key}'{where}: with a `client` of your own, set `{key}` on that client instead.")
                raise ValueError(f"model_args holds '{key}'{where}: use get_llm's `{parameter}` parameter instead.")
            # Read from the class, because the fields may change between
            # langchain-openrouter versions.
            field_by_key = {}
            for name, field in ChatOpenRouter.model_fields.items():
                field_by_key[name] = name
                if field.alias:
                    field_by_key[field.alias] = name
            model_kwargs = model_args.pop('model_kwargs', None) or {}
            # Most settings given twice would reach ChatOpenRouter without an
            # error, and it would keep one value or send both.
            setting_by_key = field_by_key | _OPENROUTER_FIELD_BY_OTHER_KEY
            given = {}
            for key, label in [
                *((key, f"'{key}'") for key in model_args),
                *((key, f"'{key}' in its 'model_kwargs'") for key in model_kwargs),
            ]:
                setting = setting_by_key.get(key, key)
                if setting not in given:
                    given[setting] = key, label
                    continue
                first_key, first_label = given[setting]
                is_sdk_key = key in _OPENROUTER_FIELD_BY_SDK_KEY
                exactly_one_is_sdk_key = is_sdk_key != (first_key in _OPENROUTER_FIELD_BY_SDK_KEY)
                if exactly_one_is_sdk_key and model_args.get('client') is not None:
                    # "Only one of them" could be read as keeping the field,
                    # which does nothing on the caller's client.
                    field_label, sdk_label = (first_label, label) if is_sdk_key else (label, first_label)
                    raise ValueError(f"model_args sets one thing twice, with {field_label} and with {sdk_label}: {field_label} has no effect with a `client` of your own, so pass only {sdk_label}.")
                raise ValueError(f"model_args sets one thing twice, with {first_label} and with {label}: pass only one of them.")
            if 'reasoning_effort' in model_kwargs:
                # It would be sent beside the reasoning block set below.
                raise ValueError("model_args holds 'reasoning_effort' in its 'model_kwargs': pass it directly in model_args instead.")
            temperature = model_args.pop('temperature', 0)
            top_p = model_args.pop('top_p', 0.95)
            if 'reasoning' in model_args:
                reasoning = model_args.pop('reasoning')
            else:
                reasoning = {
                    'effort': model_args.pop('reasoning_effort', None),
                    'summary': 'auto',
                }
            # ChatOpenRouter sends `app_url` / `app_title` as the `HTTP-Referer`
            # / `X-Title` headers, which OpenRouter's dashboard attributes the
            # spend to. Left unset they come from `OPENROUTER_APP_URL` /
            # `OPENROUTER_APP_TITLE`, else `https://docs.langchain.com` and
            # `LangChain` (langchain-openrouter 0.2.7, chat_models.py). A value
            # passed here overrides those variables. `None` is not forwarded:
            # ChatOpenRouter adds a header only when the field is truthy, so an
            # explicit `None` sends none instead of the default. An empty string
            # is forwarded and suppresses the header the same way. The SDK's own
            # variables are dealt with after the build.
            attribution = {}
            if app_url is not None:
                attribution['app_url'] = app_url
            if app_title is not None:
                attribution['app_title'] = app_title
            # A value that cannot be a header fails at the build or on every
            # call, with an error that does not name the parameter. It is refused
            # even where a header in `default_headers` would replace it. Neither
            # parameter has an effect on a client of the caller's own. A value
            # that is not a string is left to ChatOpenRouter.
            if model_args.get('client') is None:
                for parameter, value in attribution.items():
                    if isinstance(value, str):
                        _check_openrouter_header_value(parameter, value)
            # The SDK takes a `retries` it does not understand without an error,
            # and never retries. It was refused above if given in both places.
            own_client = model_args.get('client') is not None
            for where, args in (('', model_args), (" in its 'model_kwargs'", model_kwargs)):
                if 'retries' in args:
                    _check_openrouter_retries(args['retries'], where, own_client)
            # ChatOpenRouter refuses its own fields inside `model_kwargs`. It
            # would move the other keys there itself, but with a warning for each.
            fields = {}
            for key, value in model_args.items():
                if key in field_by_key:
                    fields[key] = value
                else:
                    model_kwargs[key] = value
            # ChatOpenRouter reads no timeout as "use the HTTP client's", which
            # is httpx's 5 seconds. OpenRouter often sends nothing until the
            # model starts to answer, which takes longer, and the SDK sends a
            # request that timed out again. A `timeout_ms` of the caller's wins
            # over this field, and a client of theirs ignores it.
            timeout = fields.pop('timeout', fields.pop('request_timeout', None))
            if timeout is None and fields.get('client') is None:
                timeout = _OPENROUTER_TIMEOUT_MS
            fields['request_timeout'] = timeout
            llm = ChatOpenRouter(
                model = model_name_str,
                api_key=api_key,
                temperature=temperature,
                top_p=top_p,
                reasoning=reasoning,
                model_kwargs=model_kwargs,
                **attribution,
                **fields,
            )
            # The workarounds below change the SDK client that ChatOpenRouter
            # built. A client the caller passed keeps its own settings.
            client_was_built = llm.client is not fields.get('client')
            # Workaround for https://github.com/langchain-ai/langchain/issues/42286:
            # ChatOpenRouter documents a `max_retries` of 0 as no retries, but
            # then gives its client no retry config, and the OpenRouter SDK's
            # default retries for up to an hour. `None` turns retries off.
            # Remove this once ChatOpenRouter handles 0 itself.
            if client_was_built and llm.max_retries <= 0:
                llm.client.sdk_configuration.retry_config = None
            # Workaround: the OpenRouter SDK itself reads
            # `OPENROUTER_HTTP_REFERER`, `OPENROUTER_X_OPEN_ROUTER_TITLE` and
            # `OPENROUTER_X_OPEN_ROUTER_CATEGORIES` when its client is built,
            # and puts them on every request, where they would beat `app_url`,
            # `app_title` and `app_categories` without an error: ChatOpenRouter
            # sends those as defaults of the HTTP client, and it has no field
            # for the SDK's values. The SDK sends no header for a `None`. Remove
            # this once ChatOpenRouter makes its given values win itself.
            if client_was_built:
                sdk_globals = llm.client.sdk_configuration.globals
                if app_url is not None:
                    sdk_globals.http_referer = None
                if app_title is not None:
                    sdk_globals.x_open_router_title = None
                if fields.get('app_categories') is not None:
                    sdk_globals.x_open_router_categories = None

        case LlmServers.VLLM:
            # client = OpenAI(base_url=f'{llm_base_url}/v1', api_key=model_params['vllm_api_key'])
            # max_model_len = client.models.list().data[0].model_extra['max_model_len']  # Keep this
            # llm = ChatOpenAI(api_key=model_params['vllm_api_key'],
            #                 model=client.models.list().data[0].id,
            #                 temperature=0,
            #                 base_url=f'{llm_base_url}/v1')
            raise NotImplementedError(f'LLM Server {model_provider.value} is not yet implemented!')
        case _:
            raise ValueError(f'LLM Server {model_provider.value} is currently not supported!')
    return llm
