"""
Everything the log reads off a model's reply, in one place.

**One module because two callers need the same knowledge and must not disagree
about it.** The call log reads seven fields to fill a row; the judge's
:class:`~ai_common.call_log.call.CallRecord` reads three of them to report what
a run cost. Written twice, the day OpenRouter moves ``cost`` is the day someone
fixes the report and the log goes on recording nulls — silently, because a null
here is indistinguishable from a provider that did not report the field. That
failure would be invisible in exactly the way this project keeps finding things
invisible.

**Nothing here imports LangChain**, and it must stay that way. Every reader is
``getattr`` plus ``.get``, so this module is free to import — which is what lets
`llm.py` use it without paying for the storage layer. It also means a provider
object of any shape can be passed in, including ``None``.

**The field names are observed, not assumed.** A real OpenRouter reply through
``with_structured_output(include_raw=True)``, dumped 2026-08-23 and recorded in
that day's dev log:

    metadata keys: ['cost', 'cost_details', 'created', 'finish_reason', 'id',
                    'logprobs', 'model_name', 'model_provider', 'object']
    cost: 3.235e-05
    usage: {'input_tokens': 287, 'output_tokens': 180, 'total_tokens': 467,
            'output_token_details': {'reasoning': 153}}

Note what is *not* there: ``provider``. The served provider is on the wire and
the client library drops it before this point, which is the whole reason the
socket patch exists — see design §What each layer can see.

**Every reader returns ``None`` rather than raising, and null is never zero.**
These are *provider* fields, not LangChain ones: a provider that omits ``cost``
must yield an unpriced call rather than a ``KeyError`` that loses an otherwise
valid judgement. And a call reporting ``reasoning: 0`` did not reason, while a
call reporting nothing may have reasoned freely and not said so — averaging the
two together would invent a measurement.
"""
from __future__ import annotations

from typing import Any


def response_metadata(raw: Any) -> dict:
    """``response_metadata`` off a message, or an empty dict."""
    return getattr(raw, "response_metadata", None) or {}


def usage_metadata(raw: Any) -> dict:
    """``usage_metadata`` off a message, or an empty dict."""
    return getattr(raw, "usage_metadata", None) or {}


def generation_id_of(raw: Any) -> str | None:
    """
    The provider's own id for one generation, if it named one.

    ``response_metadata['id']``, and specifically **not** ``raw.id``. Measured
    2026-08-25 on both channels: the message's own ``id`` is a LangChain run
    identifier minted in this process (``lc_run--01a0376a-7f1a-…``), while
    OpenRouter's is ``gen-1787636121-eAEcEp3BID10rZPfqZgv`` and appears only in
    the metadata. ``raw.id`` is the tempting attribute and it is worthless here,
    because it joins to nothing outside this process.

    This is the one field that makes a run auditable against the provider, and
    the one the 2026-08-26 documentation check turned into the log's strongest
    argument: ``/generation`` fetches a generation **by id**, no endpoint
    enumerates ids over a date range, so **an id not captured at call time is
    unreachable by API, permanently**.

    **An id with no content is no id** (#469): one that is missing, not a
    string, empty or whitespace-only reads as ``None``, by
    :func:`as_generation_id`, the rule all three generation-id readers share.
    """
    return as_generation_id(response_metadata(raw).get("id"))


def cost_of(raw: Any) -> float | None:
    """The price the provider put on one response, if it reported one."""
    return response_metadata(raw).get("cost")


def finish_reason_of(raw: Any) -> str | None:
    """Why the model stopped, as the provider spelled it."""
    return response_metadata(raw).get("finish_reason")


def prompt_tokens_of(raw: Any) -> int | None:
    """Input tokens, as LangChain normalises them across providers."""
    return usage_metadata(raw).get("input_tokens")


def completion_tokens_of(raw: Any) -> int | None:
    """Output tokens. Includes the reasoning tokens, where a provider reports
    both — the two are not added together anywhere."""
    return usage_metadata(raw).get("output_tokens")


def reasoning_tokens_of(raw: Any) -> int | None:
    """
    How many of the call's output tokens went on reasoning, if it reported any.

    ``usage_metadata['output_token_details']['reasoning']``, which LangChain
    normalises from whatever the provider sends. Recorded because the panel
    calls different models through different structured-output channels — a
    concession made 2026-08-23 to the fact that neither channel works for every
    model — and that concession has an unquantified cost.

    The specific suspicion, and it is measured rather than assumed: MiniMax
    reported ``{'reasoning': 0}`` under ``json_schema`` while producing
    reasoning on the tool path. If ``response_format`` suppresses reasoning for
    some models, then three of the eight panelists judge without the budget the
    other five get, *inside the comparison the panel exists to make*.
    """
    details = usage_metadata(raw).get("output_token_details") or {}
    return details.get("reasoning")


def content_of(raw: Any) -> str | None:
    """
    What the model actually said, in full and unshortened.

    **In full is the point** (decision 10). ``JudgeResponseError`` quotes 300
    characters, and on 2026-08-25 that was exactly the gap: MiniMax's failure
    read ``Invalid json output: `` with nothing before the newline, and whether
    the content was empty or merely unparseable is still unknown because the
    excerpt did not reach far enough. This is stored on failures only, so the
    length is bounded by how often the judge fails rather than by how often it
    is called.

    ``str`` rather than the raw value: ``content`` is a string on the channels
    in use, but LangChain also models it as a list of blocks, and a column typed
    ``Text`` must be handed text.
    """
    content = getattr(raw, "content", None)
    if content is None:
        return None
    return str(content)

# --------------------------------------------------------------------------
# The wire: what the socket reads off a raw HTTP exchange (#432)
# --------------------------------------------------------------------------
#
# The readers above take a LangChain message, which has already lost the served
# provider. The ones below take the **wire**: a header mapping, or an OpenRouter
# completion body parsed from JSON. Same idiom, same rule: `.get` behind an
# `isinstance`, ``None`` for anything absent or misshapen, and never a raise,
# because the socket calls them on a judged call's path.
#
# Every field name is read off the committed bodies under
# `docs/eval-reports/2026-09-05-openrouter-body-observations/`, not off
# OpenRouter's documentation.

# The permaslug's key in `llm_attempt.endpoints` when it is hoisted — the
# entries' own key, kept as the sibling's name (#20). Stated here, where the
# socket writes it, and imported by the pin read that reads it back.
HOISTED_PERMASLUG = "model"

# Which reading of the served provider wins, as a documented constant rather
# than per-row data (#14): the pool's `selected` entry, then the body's
# top-level `provider`. `served_provider_source` records which of the two were
# present and whether they agreed, so which one was written is derivable.
SERVED_PROVIDER_PRECEDENCE = ("endpoints.available[selected].provider", "provider")


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def as_generation_id(value: Any) -> str | None:
    """
    A generation id, or ``None`` when it has no content (#469).

    Not :func:`_str`, which takes any string, ``""`` included, and stored
    ``generation_id = ''`` for an empty body ``id``: a row that entered the
    sweep's working set (``generation_id IS NOT NULL``) for an id naming no
    generation, and was stamped ``UNREACHABLE`` past the bound. *Null means
    the provider did not report it*, and an id with no content reports
    nothing.

    **One definition of blank, here**, ``not value.strip()``: ``sweep._askable``
    calls this function, so capture and the sweep cannot disagree about which
    ids exist. Public for that caller; this module imports only ``typing``,
    so the sweep pays nothing for it. ``strip`` decides
    *whether* the id is blank and never *what* is stored: an id with content is
    returned byte-for-byte, surrounding whitespace included, because trimming
    at write time is irreversible and the endpoint is asked by the id as
    stored.

    Called by the three generation-id readers and by ``sweep._askable``, and
    by nothing else, so a change to this rule moves the sweep's backstop with
    capture. ``provider``, ``model`` and the other strings keep :func:`_str`,
    so ``""`` there is still ``""``.
    Unmeasured: no live body, header or message with a blank id has been seen.
    """
    return value if isinstance(value, str) and value.strip() else None


def _int(value: Any) -> int | None:
    # `bool` is an `int` subclass; a JSON `true` is not a count.
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool):
        return None
    return value if isinstance(value, (int, float)) else None


def generation_id_from_headers(headers: dict[str, str]) -> str | None:
    """
    The ``x-generation-id`` response header, if the response carried one.

    **Written always, not only when the body has none** (#23): a 400 carries it
    and no body id, a 401 carries neither. Matched case-insensitively, because
    a header name is, and the caller may not have normalised the mapping.
    An empty or blank value reads as ``None`` (:func:`as_generation_id`,
    #469): the sweep takes a header-only row that got no response
    (``http_status`` null, a raised body read; #467) or a 200 (#520), and
    ``''`` here would make such a row pending.
    """
    if not isinstance(headers, dict):
        return None
    for name, value in headers.items():
        if isinstance(name, str) and name.lower() == "x-generation-id":
            return as_generation_id(value)
    return None


def _metadata(body: Any) -> dict:
    """``openrouter_metadata``, present only when the request carried the header."""
    return _dict(_dict(body).get("openrouter_metadata"))


def _first_choice(body: Any) -> dict:
    choices = _dict(body).get("choices")
    return _dict(choices[0]) if isinstance(choices, list) and choices else {}


def _usage(body: Any) -> dict:
    return _dict(_dict(body).get("usage"))


def generation_id_of_body(body: Any) -> str | None:
    """
    The body's ``id`` — the one that resolves at ``/api/v1/generation``.
    ``None`` when it is empty or blank (:func:`as_generation_id`, #469).
    """
    return as_generation_id(_dict(body).get("id"))


def provider_of_body(body: Any) -> str | None:
    """The body's top-level ``provider``, exactly as spelled."""
    return _str(_dict(body).get("provider"))


def model_of_body(body: Any) -> str | None:
    """The body's ``model`` — the wire id, `llm_attempt.model_alias`."""
    return _str(_dict(body).get("model"))


def system_fingerprint_of_body(body: Any) -> str | None:
    return _str(_dict(body).get("system_fingerprint"))


def finish_reason_of_body(body: Any) -> str | None:
    return _str(_first_choice(body).get("finish_reason"))


def native_finish_reason_of_body(body: Any) -> str | None:
    """``choices[0].native_finish_reason``, with or without the header (#24)."""
    return _str(_first_choice(body).get("native_finish_reason"))


def cost_of_body(body: Any) -> int | float | None:
    """``usage.cost`` as the provider reported it. The repository makes it exact."""
    return _number(_usage(body).get("cost"))


def prompt_tokens_of_body(body: Any) -> int | None:
    return _int(_usage(body).get("prompt_tokens"))


def completion_tokens_of_body(body: Any) -> int | None:
    return _int(_usage(body).get("completion_tokens"))


def reasoning_tokens_of_body(body: Any) -> int | None:
    """``usage.completion_tokens_details.reasoning_tokens``; a 0 stays a 0."""
    details = _dict(_usage(body).get("completion_tokens_details"))
    return _int(details.get("reasoning_tokens"))


def openrouter_attempt_of_body(body: Any) -> int | None:
    """``openrouter_metadata.attempt`` — OpenRouter's counter, never our ``seq``."""
    return _int(_metadata(body).get("attempt"))


def generation_time_of_body(body: Any) -> int | float | None:
    """``openrouter_metadata.generation_time``, in milliseconds, verbatim."""
    return _number(_metadata(body).get("generation_time"))


def endpoints_of_body(body: Any) -> dict | None:
    """``openrouter_metadata.endpoints``, raw. ``None`` when the header was off."""
    endpoints = _metadata(body).get("endpoints")
    return endpoints if isinstance(endpoints, dict) else None


def selected_providers(endpoints: Any) -> list[str]:
    """
    The distinct ``provider`` of every ``available`` entry marked ``selected``.

    A list and not a string because the wire does not promise exactly one: all
    three header dumps carry one (#20), and the caller decides what more than
    one means. Order of first appearance.
    """
    available = _dict(endpoints).get("available")
    if not isinstance(available, list):
        return []
    found: list[str] = []
    for entry in available:
        entry = _dict(entry)
        provider = _str(entry.get("provider"))
        if entry.get("selected") is True and provider is not None and provider not in found:
            found.append(provider)
    return found


def requested_slug_of_body(body: Any) -> str | None:
    """The **request** body's ``model`` — the slug ``ai_common`` resolved to (#387)."""
    return _str(_dict(body).get("model"))
