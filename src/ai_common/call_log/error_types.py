"""
``error_type``: the name a raised exception is stored under, and what a stored
name says about the failure.

Both tables carry the column, ``llm_attempt`` from the socket and ``llm_call``
from the recorder, and :func:`qualified_name` writes both. Until #383 the
recorder wrote ``type(error).__name__`` instead, so the one timeout was
``httpx.ReadTimeout`` on its attempt and ``ReadTimeout`` on its call.

**This imports the standard library and nothing else**, so either writer and
any reader can have it for free. It sits beside ``capture/`` rather than inside
it because the write half and the read half are two sides of one string format.
"""
from __future__ import annotations

from enum import Enum


def qualified_name(exc: BaseException) -> str:
    """
    ``module.QualName`` of the exception's class, verbatim, never classified.

    httpx sets its public exceptions' ``__module__`` to ``httpx``, so a read
    timeout is ``httpx.ReadTimeout``; asyncio does not, so a cancellation is
    ``asyncio.exceptions.CancelledError``; a builtin is ``builtins.TimeoutError``.
    No shortening is applied to any of them: a mapping applied at write time
    cannot be revised (#385).
    """
    cls = type(exc)
    return f"{cls.__module__}.{cls.__qualname__}"


class FailureKind(Enum):
    """
    What a stored ``error_type`` names, as far as the name alone can say.

    **A cancellation is reported as one, and never as a timeout.** An outer
    ``asyncio.wait_for`` reaches the code inside it as ``CancelledError``, and so
    does a cancellation with no deadline behind it; the name is the same. Which
    of them should count as a timeout is not decided here or anywhere (#383). A
    reader that needs to decide has ``llm_call.outer_deadline_declared`` and
    ``outer_deadline_seconds`` on the same row (#385, #435).
    """

    TIMEOUT = "timeout"
    CANCELLATION = "cancellation"
    OTHER = "other"


# Literals, none matched by pattern. `failure_kind` says how each was measured.
_TIMEOUTS = frozenset({
    "builtins.TimeoutError",
    "httpx.TimeoutException",
    "httpx.ConnectTimeout",
    "httpx.ReadTimeout",
    "httpx.WriteTimeout",
    "httpx.PoolTimeout",
    "httpx2.TimeoutException",
    "httpx2.ConnectTimeout",
    "httpx2.ReadTimeout",
    "httpx2.WriteTimeout",
    "httpx2.PoolTimeout",
    "openai.APITimeoutError",
    "anthropic.APITimeoutError",
    "groq.APITimeoutError",
    "langchain_openai.chat_models.base.OpenAITimeoutError",
    "langchain_anthropic.chat_models.AnthropicTimeoutError",
    "langchain_google_genai.chat_models.GoogleTimeoutError",
    "langchain_core.exceptions.ModelTimeoutError",
    "langchain_openai.chat_models._client_utils.StreamChunkTimeoutError",
    "langchain_anthropic._stream_timeout.StreamChunkTimeoutError",
    "google.genai._interactions_continuation.ContinuationTimeoutError",
    # One class: importing `google.genai._interactions` rewrites `__module__`,
    # so which of the two a row would hold depends on what the process loaded.
    "google.genai._interactions_errors.APITimeoutError",
    "google.genai._interactions.APITimeoutError",
})
_CANCELLATIONS = frozenset({"asyncio.exceptions.CancelledError"})


def _class_names(names: frozenset[str]) -> frozenset[str]:
    return frozenset(name.rpartition(".")[2] for name in names)


_BARE_TIMEOUTS = _class_names(_TIMEOUTS)
_BARE_CANCELLATIONS = _class_names(_CANCELLATIONS)


def failure_kind(error_type: str | None) -> FailureKind | None:
    """
    Which kind of failure a stored ``error_type`` names, from either table.

    ``None`` for null, because null is not a failure of some other kind: it is
    what an ``OK`` call holds, and an attempt that got a response.

    **A name without a dot is a row from before #383**, when ``llm_call`` was
    written with ``__name__`` alone, and it is read by class name. That loses
    which library raised it and not what it was: every class in the set that
    shares a name is the same kind of failure. A full name always has a dot and
    is looked up whole, so a timeout class of a library not listed is
    ``OTHER`` until it is added, never guessed at from its last word.

    A read and not a column on purpose: a name missing from the set today is
    corrected by adding it, over every row already written.

    **A timeout is this side giving up waiting.** One the server reports, as an
    HTTP 408, a 504 or an error code, is ``OTHER``: an answer came back, and it
    said that something at the far end had timed out. OpenRouter's client has
    three such classes, ``RequestTimeoutResponseError``,
    ``GatewayTimeoutResponseError`` and ``EdgeNetworkTimeoutResponseError``, and
    Anthropic's has four; the test file lists all seven. **One name breaks the
    rule**: ``GoogleTimeoutError`` is what that integration raises for its own
    timeouts, for an HTTP 408, and for an interaction that failed with a code
    containing ``deadline_exceeded``, ``timeout``, ``timed_out``, ``504`` or
    ``408``. The name cannot tell them apart, so all of them read as
    ``TIMEOUT``. An HTTP 504 there is ``GoogleAPIError``, or
    ``GoogleInteractionsAPIError`` from an interaction, and both are ``OTHER``.

    **The timeout names were measured on 2026-12-22**, Python 3.13.15, in two
    ways. The classes were listed from the installed packages: httpx 0.29.0,
    httpx2 2.18.1, openai 3.66.0, anthropic 2.19.0, groq 1.7.0, openrouter
    1.3.270, ollama 0.6.5, google-genai 3.9.0, langchain-core 1.9.3 and the
    integrations below. Then every client ``ai_common.get_llm``
    can build was pointed at a local socket that accepts and never answers, sync
    and async, and what the runnable raised was read off::

        langchain-openrouter 0.3.0     httpx.ReadTimeout
        langchain-ollama 1.2.0         httpx.ReadTimeout
        langchain-groq 1.2.1           groq.APITimeoutError
        langchain-openai 1.8.8         ....chat_models.base.OpenAITimeoutError
        langchain-anthropic 1.9.0      ....chat_models.AnthropicTimeoutError
        langchain-google-genai 4.6.0   httpx2.ReadTimeout, or with
                                       use_interactions_api=True
                                       ....chat_models.GoogleTimeoutError

    So a set of SDK names alone would have read three integrations' timeouts as
    ``OTHER``. The rest of the set is listed and was not seen raised: the other
    httpx phases, the base classes, the two ``StreamChunkTimeoutError``, which
    only a streamed call raises and no caller streams, and ``google.genai``'s
    two. Those two were raised inside the integration's retry wrapper, sync and
    async, and came out as ``GoogleTimeoutError``; they are listed so that an
    integration that stopped wrapping them would still be read correctly.
    ``tests/test_db_error_types.py`` holds the set to the installed packages in
    both directions, and says what it cannot find.
    """
    if error_type is None:
        return None
    bare = "." not in error_type
    if error_type in (_BARE_TIMEOUTS if bare else _TIMEOUTS):
        return FailureKind.TIMEOUT
    if error_type in (_BARE_CANCELLATIONS if bare else _CANCELLATIONS):
        return FailureKind.CANCELLATION
    return FailureKind.OTHER
