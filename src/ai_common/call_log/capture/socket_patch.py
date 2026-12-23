"""
The socket patch: one ``llm_attempt`` row per OpenRouter completion request.

The wrapper (:func:`ai_common.call_log.call.llm_call`) knows *why* a call was made and
nothing about what it cost; this knows exactly what each upstream request cost,
who served it and how it ended, and nothing about why. It wraps plain
``httpx``'s ``Client.send`` and ``AsyncClient.send``, reads the call in flight
off the ``contextvar`` the wrapper publishes, and writes one row per captured
request **inline**, before the response or the exception reaches the caller.

**Which requests it reaches is decided by distribution, before any predicate.**
Measured 2026-11-30 by reading which module each client's own code binds:

    openrouter 0.11.46 -> httpx 0.28.1
    groq       0.37.1  -> httpx 0.28.1
    openai     3.27.0  -> httpx2 2.13.1
    anthropic  1.12.1  -> httpx2 2.13.1

(#15 measured the same split on 2026-09-05 at openai 3.8.0, anthropic 1.3.0
and httpx2 2.12.0; the versions moved and the split did not.) So a patch on
``httpx`` never sees ``openai`` or ``anthropic``, whatever URL they call, and
that is by design: OpenRouter is reached through ``openrouter``. What would
break this silently is a lock that moves ``openrouter`` onto ``httpx2``, which
is why ``test_the_openrouter_client_resolves_the_httpx_the_patch_wraps`` exists:
``make upgrade-safe`` runs no tests, and that test goes red on the first
``make test`` against the moved lock rather than months later in an empty
table. *First run*, not *the pull request*: no workflow under
``.github/workflows/`` runs pytest today, so the red is only as early as
someone runs the suite on the branch that moved the lock.

**Rejected: patching both distributions.** It would make the reach total and
would put a monkey-patch on a second HTTP library's internals for traffic this
log has no use for — embeddings and the `openai` SDK, which the destination
excludes (#427, *Out of scope*). Every request it saw there would be unmatched,
counted and passed through, so it would add a breakage surface and buy a
counter.

**Rejected: merging the probes' local wrappers into this one.**
``scripts/probe_wire_params.py``, ``probe_retry_visibility.py`` and the other
probes patch ``httpx`` for their own run with their own predicates — one
records bodies, one injects 500s after forwarding. They stay separate patches
with deliberately different predicates, and they sit *outside* this one, so a
probe's fault injector is invisible here: its attempt rows record the true
upstream status while its report shows the injected one. A single patch with a
mode per probe would put fault injection on the path every judged call takes.

How the patch behaves, in the order #385 fixes for one matched send:

0. **The log's gate.** Nothing below happens while
   :func:`ai_common.call_log.engine.is_enabled` is false — no count, no header, no row,
   and no run built, since building one shells out to git. The request goes to
   the original ``send`` exactly as the caller made it, ``stream`` included.
   This is the gate :func:`ai_common.call_log.call.llm_call` asks before it builds a
   context, and for the same reason: a fresh clone with no ``DB_URL`` must not
   run a subprocess to make a model call. The seam (:mod:`ai_common.call_log.run`,
   #433) also installs the patch only when the log is enabled; this gate is the
   backstop that does not depend on its installer. Its own cost is the one :func:`llm_call` pays
   too: asking imports :mod:`ai_common.call_log.engine`, and with it SQLAlchemy, once per
   process (0.28 s, measured 2026-11-30). The capture predicate is *evaluated*
   before the gate — a dict lookup, and the reason is a gate that raises: its
   loss is counted under ``gate`` only for a request that had a row to lose
   (:func:`_begin`, #449) — but neither seam counter, ``seam_matched`` nor
   ``seam_unmatched``, moves until the gate has said yes.
   A client that is already closed is passed straight through before any of
   this: httpx refuses it before any transport, so it is no attempt and is
   not counted as one (#449).
1. **Capture predicate.** An exact table with one row, ``openrouter.ai`` +
   ``/api/v1/chat/completions``, the host compared by ``url.host`` equality —
   never a substring, so ``openrouter.ai.evil.com`` is not OpenRouter — and no
   exemption list. Matching *is* classifying: the row's ``llm_server`` comes
   from the table, because the column is ``NOT NULL``. An unmatched request is
   passed to the original ``send`` untouched and counted in
   ``RUN.seam_unmatched``; nothing else happens to it.
2. **Count**, on the call's tally and on the run, before anything can fail, so
   a raised send is counted like any other.
3. **Mutate**, under a predicate of its own (#14): add
   ``X-OpenRouter-Metadata: enabled`` when neither that header nor the legacy
   ``X-OpenRouter-Experimental-Metadata`` is present, and never overwrite one a
   caller set (#34, #92). Capture fails open and mutation fails closed, which
   is why they are two predicates even while they select the same requests.
   **The header is the one thing the patch writes into a caller's request**,
   so the fact that the patch wrote it is recorded beside it, in
   ``request.extensions``: the ``openrouter`` SDK retries by sending the *same*
   ``Request`` object again (``basesdk.py``, ``do_request``'s ``do()``), and
   without the mark its second attempt would find our header and record it as
   ``caller_enabled``.
4. **Read** ``metadata_header`` and ``requested_slug`` off the request *as
   sent*.
5. **Send with ``stream=True``** and take the headers, then read the body
   ourselves if the caller asked for ``stream=False``, with the same
   close-on-``BaseException`` httpx's own ``send`` performs. This is the only
   way to see headers when the body read raises: httpx closes the response and
   re-raises, so the ``Response`` never reaches a plain wrapper (#385, *Headers
   on a raised body read*). Only public API is used.

   **A caller that asked for ``stream=True`` gets a row of headers only.**
   The caller reads the body, so the socket cannot: ``cost``, the tokens, the
   served provider and every other body column are null on that row although
   the stream carried them, and ``request_seconds`` is the time to the
   headers, not to the last byte. That bends *null means the provider did
   not report it*, and nothing on the row says it was streamed — a reader
   cannot tell it from a body that reported nothing. **Stated rather than
   fixed (#449)**: no caller streams today. The generation record holds most
   of what the body carried, and the enrichment sweep asks for it by
   ``generation_id_header``: since #520 it falls back to the header id on a
   row with a 200, as on one with no status, and it cannot tell a streamed
   200 from a body that carried no id (``statements._awaiting_enrichment``).
   Whether the endpoint answers a header-only id is unobserved. A streaming
   caller is the trigger for a marker column.
6. **Parse, write the row inline, then return — or re-raise with a bare
   ``raise``.** ``BaseException`` is caught, not ``Exception``, because an
   outer ``asyncio.timeout`` reaches the socket as ``CancelledError``; and it is
   re-raised unchanged, never wrapped and never ``uncancel()``-ed, so the
   timeout still turns it back into ``TimeoutError`` above.

**Nothing here raises on a judged call.** A failure to build or write the row is
caught, counted in ``LEDGER`` and logged once per kind. The one exception is a
*second* ``BaseException`` arriving during the write itself — a further
cancellation, a Ctrl-C: it is counted as a failed write and allowed to
propagate, because swallowing a cancellation is worse than losing the row. The
original rides as its ``__context__``.

**The write is inside the caller's timer, and its seconds are taken back
out.** Writing inline means writing inside ``ainvoke``, so inside
:func:`~ai_common.call_log.call.llm_call`'s timer and inside any outer deadline. The time
from the response (or the raise) to the end of the write — the row built, the
run opened, the row written — is added to the call's ``CallTally.write_seconds``,
and the recorder subtracts it from ``call_seconds``, which keeps design §The
timed region excludes the write true of the column. What is *not* taken out:
steps 0-4 before the send, which parse the request body — measured
2026-11-30 at a median of 0.02 ms for ``hdr-1``'s 615-byte body and 0.10 ms
with a 60 KB prompt; the first request in a process also imports the models,
208 ms, which :func:`~ai_common.call_log.call.llm_call` has already paid before its timer
starts — and the time an outer deadline spends
waiting on the write. **That last is a trade, stated rather than fixed, and it
has two cases.** A deadline that fires *during the write* cancels it: the row
is counted as lost, and the caller gets ``TimeoutError`` for a request that was
answered and billed. A deadline that fires *during the request* reaches the
socket as ``CancelledError``, and the socket awaits the row — the run opened,
the row written — before it re-raises. Nothing in the socket bounds that wait;
what ends a stalled write is the engine's own connect, statement and pool
timeouts (design decision 20). So the caller's ``TimeoutError`` arrives a whole
write after its deadline. :func:`~ai_common.call_log.call.llm_call` does the same for the
call row, awaiting its record before its bare ``raise``, so this is decision
9's trade and the socket adds a second write to it. Bounding the write would
cancel it, which loses the row the inline write exists to keep. Moving the write off the request's path means a queue, which design
decision 9 (*Writes are awaited inline*, Bertan, 2026-08-26) rejected because
a queue loses rows at exit; #385 then fixed the write inline, before the
response or the exception reaches the caller.

**Installed only by an explicit call, never on import**, and at most once. The
one production caller is the entry-point seam, :mod:`ai_common.call_log.run`, which
every entry point enters. :func:`install` checks for its own mark on the methods it would wrap, so two
installs leave one wrapping and every attempt is written once.

**The writer opens the run before its first row**, as the recorder does
before its first call row: ``llm_attempt.run_id`` carries no foreign key, but a
reader joins it to ``llm_run`` all the same, and a process whose requests all
bypass the wrapper — the planted bypass of story 37 — would otherwise write
attempts naming a run that never lands. Attributed attempts are no exception:
they are written while the call is in flight, before the recorder opens the run.

**The writer follows the client, not the process.** An ``AsyncClient`` writes
through ``AsyncCallLog`` and a ``Client`` through ``SyncCallLog``, because a
sync ``send`` cannot await and an async one must not block its loop. A process
that sends through both — a sync client inside an async judge run — therefore
builds both engines, against :mod:`ai_common.call_log.engine`'s *only one is ever built*.
No such caller exists: ``openrouter`` builds the client its caller's method
calls for, and the judge path calls ``ainvoke``. It is accepted rather than
guarded, because the alternative is dropping that request's row.

**The async writer assumes one event loop per process**, the precondition
:mod:`ai_common.call_log.engine` states for the judge path, and the socket extends it to
bare requests (#449). A process that sends through ``httpx.AsyncClient``
under two separate ``asyncio.run`` calls writes the second loop's attempts
through a pool holding connections of the first, closed, loop. Those rows are
lost and counted, never raised. No entry point does this: each is one
``asyncio.run(main())`` inside the seam. *Not measured* — there was no live
asyncpg where it was found. Tying the writer to the running loop is the fix
if an entry point ever needs two.

Import cost: ``httpx`` (0.08 s) and the stdlib-only capture modules. The models
and repositories — SQLAlchemy — are imported inside the functions that write,
so a process that imports this and never installs it pays nothing for storage.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, NamedTuple

import httpx

from ai_common.call_log.capture import response as wire
from ai_common.call_log.capture.context import RUN, CallContext, current_call
from ai_common.call_log.counting import count_failed_write
from ai_common.call_log.error_types import qualified_name

logger = logging.getLogger(__name__)

# The capture table: (host, path) -> llm_server. One row (#15).
CAPTURE: dict[tuple[str, str], str] = {
    ("openrouter.ai", "/api/v1/chat/completions"): "openrouter",
}

METADATA_HEADER = "X-OpenRouter-Metadata"
LEGACY_METADATA_HEADER = "X-OpenRouter-Experimental-Metadata"
ENABLED = "enabled"

# The `request.extensions` key that says this patch wrote the header, so that a
# retry re-sending the same `Request` records `injected` again (see step 3).
INJECTED_MARK = "call_log.metadata_header_injected"

# Set on the replacement functions, so an install can recognise its own work.
_MARK = "__call_log_socket_patch__"


def capture(request: httpx.Request) -> str | None:
    """
    The **capture predicate**: the ``llm_server`` a request is captured as, or
    ``None`` to pass it through. Named for the predicate #14 names, not as a verb.
    """
    return CAPTURE.get((request.url.host, request.url.path))


def mutate(llm_server: str) -> bool:
    """
    The **mutation predicate** — whether, not how; :func:`_begin` does the
    mutating. ``mutate(r) ⟺ capture(r) ∧ openrouter(r)`` — the second half, since this is
    only ever asked of a captured request. Separate from :func:`capture` so a
    future captured server that is not OpenRouter is never sent its header.
    """
    return llm_server == "openrouter"


def metadata_header_state(headers: httpx.Headers, *, injected: bool) -> str:
    """
    The header condition of a request **as sent** (#34): ``MetadataHeader.value``.

    *Present* means under either name. ``caller_enabled`` only when every value
    present is exactly ``enabled``; anything else a caller set — ``disabled``,
    an unrecognised value, or two names that disagree — is ``caller_other``.
    That errs toward *header not carried*, which every read that depends on the
    header excludes and counts, rather than toward a pool that may not exist.
    """
    from ai_common.call_log.models import MetadataHeader

    if injected:
        return MetadataHeader.INJECTED.value
    values = headers.get_list(METADATA_HEADER) + headers.get_list(LEGACY_METADATA_HEADER)
    if not values:
        return MetadataHeader.ABSENT.value
    if all(v == ENABLED for v in values):
        return MetadataHeader.CALLER_ENABLED.value
    return MetadataHeader.CALLER_OTHER.value


def _json(content: bytes | None) -> Any:
    if not content:
        return None
    try:
        return json.loads(content)
    except (ValueError, UnicodeDecodeError):
        return None


def _request_body(request: httpx.Request) -> Any:
    """The request body as JSON, or ``None`` — a streamed body has no ``.content``."""
    try:
        return _json(request.content)
    except httpx.RequestNotRead:
        return None


class ServedProvider(NamedTuple):
    """The three ``served_provider*`` columns, resolved together (#14)."""

    served_provider: str | None
    source: str | None
    alt: str | None


def resolve_served_provider(body: Any) -> ServedProvider:
    """
    The three ``served_provider*`` columns of one response body (#14).

    Resolved by :data:`~ai_common.call_log.capture.response.SERVED_PROVIDER_PRECEDENCE`, and
    **resolved is not tidied**: the winning string is written exactly as spelled,
    with no strip, no case-fold and no mapping onto ``LlmServers``. The two
    readings are compared byte for byte, so ``Baidu`` and ``baidu`` *differ*.
    More than one distinct ``selected`` provider is not a reading at all: it is
    warned about and treated as absent, since picking one would be our opinion.
    **That is a decision this module took, not one a ticket did**, and it bends
    ``body_only``, which the enum says is not the same fact as a null pool:
    here it also covers *a pool that named two*. Never observed — every
    captured pool marks exactly one (#20) — and flagged on #432's pull request.
    """
    from ai_common.call_log.models import ServedProviderSource

    selected = wire.selected_providers(wire.endpoints_of_body(body))
    if len(selected) > 1:
        logger.warning(
            "OpenRouter pool marks %d providers selected (%s); "
            "served_provider is read from the body alone.",
            len(selected), ", ".join(selected),
        )
    pool = selected[0] if len(selected) == 1 else None
    top = wire.provider_of_body(body)
    if pool is not None and top is not None:
        if pool == top:
            return ServedProvider(pool, ServedProviderSource.BOTH_AGREE.value, None)
        return ServedProvider(pool, ServedProviderSource.BOTH_DIFFER.value, top)
    if pool is not None:
        return ServedProvider(pool, ServedProviderSource.ENDPOINTS_ONLY.value, None)
    if top is not None:
        return ServedProvider(top, ServedProviderSource.BODY_ONLY.value, None)
    return ServedProvider(None, None, None)


def pool_of(body: Any, *, who: str) -> dict | None:
    """
    ``llm_attempt.endpoints``: the pool, with the permaslug hoisted when constant.

    Hoisted to the sibling key :data:`~ai_common.call_log.capture.response.HOISTED_PERMASLUG`
    only when every entry carries the same **string** ``model`` (#20), and the
    pool carries no key of that name itself. Otherwise the pool is kept as
    sent, each entry with its own ``model``, so the anomaly is carried in the
    data — and a ``logger.warning`` names it, and names the row (``who``).
    **Never an assertion**: this runs on a judged call. Every other key, on the
    pool and on each entry, is kept as sent; ``available``'s order is
    preserved and is not a ranking. An absent, ``null`` or empty
    ``available`` is the one shape stored as sent with no warning, unless the
    pool carries its own ``model``: it holds no permaslug to hoist or to
    disagree about.

    Four shapes, none of them observed, are decided here (#449):

    - **A ``model`` that is not a string** — absent, ``null``, a dict — is never
      hoisted. Hoisting a ``null`` would write ``{"model": null}`` beside the
      pool and erase null-versus-missing on every entry; and the slugs are
      compared as a list, not a set, so a dict-valued one is carried rather
      than raising ``unhashable type`` and losing the whole row, cost included.
    - **The warning names what it saw**: *entries disagree* only when two
      distinct strings are present, and a count of the entries that carry no
      string otherwise. One missing ``model`` beside 22 that agree is not a
      disagreement.
    - **An ``available`` that is not a list of entries** — a string, a list
      holding a non-object — is warned about rather than read.
    - **A pool that carries its own ``model``** keeps it, and nothing is hoisted
      over it. That key is spelled the way a hoisted permaslug is, so a reader
      (``pin_read._permaslug``) cannot tell the two apart from the row. **The
      trade is stated rather than fixed**: renaming either key would make this
      writer rewrite what OpenRouter sent, or move a key every reader already
      uses. What this does instead is warn on every shape of ``available``,
      naming the row, so the anomaly is never silent and can be joined back;
      what the entries say is appended to the same warning.
    """
    endpoints = wire.endpoints_of_body(body)
    if endpoints is None:
        return None
    pool = dict(endpoints)
    available = pool.get("available")
    entries = available if isinstance(available, list) else None
    said = []
    if wire.HOISTED_PERMASLUG in pool:
        said.append(
            f"the pool carries its own {wire.HOISTED_PERMASLUG!r} key, which a reader "
            "cannot tell from a hoisted permaslug"
        )
    if available is not None and (
        entries is None or not all(isinstance(e, dict) for e in entries)
    ):
        said.append("its available is not a list of entries")
        entries = None
    strings = []
    if entries:
        slugs = [e.get(wire.HOISTED_PERMASLUG) for e in entries]
        strings = sorted({s for s in slugs if isinstance(s, str)})
        without = sum(1 for s in slugs if not isinstance(s, str))
        if len(strings) > 1:
            said.append(f"entries disagree on the permaslug ({', '.join(strings)})")
        if without:
            said.append(f"{without} of {len(entries)} entries carry no string permaslug")
    if said:
        logger.warning(
            "OpenRouter pool for %s, %s: %s; endpoints is stored as sent, nothing hoisted.",
            wire.model_of_body(body), who, "; ".join(said),
        )
        return pool
    if not entries:
        return pool
    pool[wire.HOISTED_PERMASLUG] = strings[0]
    pool["available"] = [
        {k: v for k, v in e.items() if k != wire.HOISTED_PERMASLUG} for e in entries
    ]
    return pool



# ``SMALLINT``'s range, which ``llm_attempt.openrouter_attempt`` is stored in.
_SMALLINT = range(-32768, 32768)


def _smallint(value: int | None, *, who: str) -> int | None:
    """
    ``value``, or ``None`` with a warning when ``SMALLINT`` cannot hold it.

    A value past the column made the database refuse **the whole row**, cost
    included, for one counter OpenRouter reports (#449). **This bends
    *null means the provider did not report it***: here the provider did, and
    the warning is the only place the value survives, and it names the row
    (``who``) so the value can be joined back to it. The other choice was to
    widen the column, a migration for a value never observed, which is
    OpenRouter's count of upstream tries for one request. **The ``INTEGER``
    token columns are left unbounded on purpose** (#488's review round 3):
    the same refusal would follow a count past 2^31 - 1, but no context window
    comes within orders of magnitude of it, while ``SMALLINT``'s 32,767 is a
    bound a retry counter could plausibly reach.
    """
    if value is None or value in _SMALLINT:
        return value
    logger.warning(
        "openrouter_metadata.attempt %d is outside SMALLINT; the column is left null on %s.",
        value, who,
    )
    return None


def _who(row) -> str:
    """
    The row a warning is about, as a reader joins it back: ``attempt_id`` is the
    row's key, and ``generation_id`` the body's, which OpenRouter's own records
    carry too.
    """
    return f"llm_attempt {row.attempt_id} (generation {row.generation_id})"


@dataclass
class _Pending:
    """One captured request, from the count to the row."""

    llm_server: str
    context: CallContext | None
    seq: int
    metadata_header: str
    requested_slug: str | None
    started_at: datetime
    started: float


def _log_enabled() -> bool:
    """Step 0: the call log's own gate, asked per request (settings are cached)."""
    from ai_common.call_log import engine as engine_module

    return engine_module.is_enabled()


def _inject(request: httpx.Request) -> bool:
    """
    Step 3: add the header if absent, and say whether the header *as sent* is ours.

    Ours when this send added it, or when an earlier send of the same
    ``Request`` did — the mark in ``request.extensions`` — and the header still
    holds exactly what was added, with no legacy name beside it.
    """
    headers = request.headers
    if METADATA_HEADER not in headers and LEGACY_METADATA_HEADER not in headers:
        headers[METADATA_HEADER] = ENABLED
        request.extensions[INJECTED_MARK] = True
        return True
    return (
        request.extensions.get(INJECTED_MARK) is True
        and headers.get_list(METADATA_HEADER) == [ENABLED]
        and LEGACY_METADATA_HEADER not in headers
    )


# Whether an unmatched request's raising gate has been warned about yet, and the
# lock its check-and-set runs under.
_unmatched_gate_warned = False
_unmatched_gate_lock = threading.Lock()


def _say_unmatched_gate_failed(exc: Exception) -> None:
    """
    Warn the first time the gate raises on an unmatched request; debug after.

    No ``LEDGER`` count: no row was lost, and the ledger's ``failed`` is read
    as lost writes. Never silent all the same, because this patch is a
    backstop that must not depend on its installer having asked the gate
    first. Once per process, since every unmatched request — Qdrant's — would
    otherwise repeat it. The check-and-set is locked, because two sync clients
    on two threads could otherwise both read the flag unset and both warn
    (#489). Both lines are logged outside the lock, so no handler runs under it.

    **The exception's type is logged, never its message** (#488's review
    round 2, G4). The gate reads nothing but settings, and a settings error
    quotes what it refused: pydantic-settings rejects an undeclared ``.env``
    key with ``input_value='<its value>'`` in the message, so the message can
    carry a secret. :func:`~ai_common.call_log.engine.redact` would not help: it strips
    only the DSN, and on this path it cannot read the DSN either.
    """
    global _unmatched_gate_warned
    with _unmatched_gate_lock:
        first = not _unmatched_gate_warned
        _unmatched_gate_warned = True
    if not first:
        logger.debug("Call log gate raised on an unmatched request: %s", type(exc).__name__)
        return
    logger.warning(
        "Call log gate raised on a request the socket does not capture (%s; its "
        "message is not logged, since a settings error can quote a secret); it "
        "passes through uncounted, and further ones are logged at debug.",
        type(exc).__name__,
    )


def _begin(request: httpx.Request) -> _Pending | None:
    """
    Steps 0-4: gate, classify, count, mutate, read. ``None`` means pass through.

    Returns ``None`` — and counts the failure — if the bookkeeping itself
    raises, so that a defect here costs the row and never the request.

    **Capture is asked before the gate, and a gate that raises is counted under
    a label of its own** (#449). Asked the other way round, a raising gate
    counted every request in the process — Qdrant's included — as a lost
    ``attempt``. Now a matched request's loss is counted under ``gate``, because
    its row is what was lost. An unmatched request has no row to lose, so it is
    not counted; the first one is warned about and the rest are logged at debug
    (:func:`_say_unmatched_gate_failed`). Under the seam it can happen only
    when the patch was put on by something other than the lifecycle now
    open: the seam
    asks the same gate before it installs this patch, and since #451 a gate
    that raises there is warned about and leaves the patch off rather than
    failing the entry point. So the patch is on because an earlier lifecycle
    in the process or a hand-rolled :func:`install` put it there, and the
    installer never uninstalls. After an earlier lifecycle the gate answered
    when it installed, and this repository's ``get_settings`` is ``lru_cache``'d, so the gate
    raises now only once that cache has been cleared; a hand-rolled install
    asks no gate, so after one it can raise from the start. The gate still comes
    before either seam counter, so a disabled log counts nothing, matched or
    not.
    """
    try:
        llm_server = capture(request)
        try:
            enabled = _log_enabled()
        except Exception as exc:  # noqa: BLE001 — counted, never raised on a judged call
            if llm_server is not None:
                _count_failure(exc, what="gate")
            else:
                _say_unmatched_gate_failed(exc)
            return None
        if not enabled:
            return None
        if llm_server is None:
            RUN.count_unmatched()
            return None
        context = current_call()
        seq = RUN.count_matched(attributed=context is not None)
        if context is not None:
            seq = context.tally.count_match()
        injected = _inject(request) if mutate(llm_server) else False
        return _Pending(
            llm_server=llm_server,
            context=context,
            seq=seq,
            metadata_header=metadata_header_state(request.headers, injected=injected),
            requested_slug=wire.requested_slug_of_body(_request_body(request)),
            started_at=datetime.now(timezone.utc),
            started=time.perf_counter(),
        )
    except Exception as exc:  # noqa: BLE001 — counted, never raised on a judged call
        _count_failure(exc)
        return None


def _finish(
    pending: _Pending,
    request: httpx.Request,
    response: httpx.Response | None,
    *,
    error: BaseException | None,
    body_read: bool,
):
    """
    Steps 5-6's bookkeeping: publish the timeout, then build the row.

    Returns the ``LlmAttempt``, or ``None`` when building it failed (counted).

    On a raised send every provider-reported column is null — ``http_status``
    included, even when the status line arrived — because the attempt got no
    response the caller could use, and R-g counts it as *no response*
    (#385, item 4). ``generation_id_header`` is the exception: it is written
    whenever headers arrived, so the generation can still be looked up, and
    the enrichment sweep does look it up by this column when the body gave no
    id and ``http_status`` is null, the shape this branch writes (#467), or
    200 (#520, ``statements._awaiting_enrichment``).
    """
    try:
        request_seconds = time.perf_counter() - pending.started
        timeout = request.extensions.get("timeout")
        if pending.context is not None and isinstance(timeout, dict):
            pending.context.tally.saw_timeout(timeout)

        from ai_common.call_log.models import LlmAttempt

        headers = dict(response.headers) if response is not None else {}
        row = LlmAttempt(
            attempt_id=uuid.uuid4(),
            call_id=pending.context.call_id if pending.context is not None else None,
            run_id=(
                pending.context.run_id if pending.context is not None else RUN.row().run_id
            ),
            seq=pending.seq,
            llm_server=pending.llm_server,
            started_at=pending.started_at,
            request_seconds=request_seconds,
            metadata_header=pending.metadata_header,
            requested_slug=pending.requested_slug,
            generation_id_header=wire.generation_id_from_headers(headers),
        )
        if error is not None:
            row.error_type = qualified_name(error)
            return row

        body = _json(response.content) if body_read else None
        served = resolve_served_provider(body)
        row.http_status = response.status_code
        row.generation_id = wire.generation_id_of_body(body)
        row.served_provider = served.served_provider
        row.served_provider_source = served.source
        row.served_provider_alt = served.alt
        row.model_alias = wire.model_of_body(body)
        row.system_fingerprint = wire.system_fingerprint_of_body(body)
        who = _who(row)
        row.endpoints = pool_of(body, who=who)
        row.openrouter_attempt = _smallint(wire.openrouter_attempt_of_body(body), who=who)
        row.cost = wire.cost_of_body(body)
        row.prompt_tokens = wire.prompt_tokens_of_body(body)
        row.completion_tokens = wire.completion_tokens_of_body(body)
        row.reasoning_tokens = wire.reasoning_tokens_of_body(body)
        row.finish_reason = wire.finish_reason_of_body(body)
        row.native_finish_reason = wire.native_finish_reason_of_body(body)
        row.generation_time = wire.generation_time_of_body(body)
        return row
    except Exception as exc:  # noqa: BLE001 — counted, never raised on a judged call
        _count_failure(exc)
        return None


def _count_failure(exc: BaseException, *, what: str = "attempt") -> None:
    """
    Count one lost attempt row in ``LEDGER``, under ``what``.

    ``"attempt"`` by default, the label ``record_attempt`` logs under, so a row lost
    before the repository and a row lost inside it carry one label in the log.
    The one other label is ``"gate"``, for a row lost because the log's gate
    raised (:func:`_begin`). (``LEDGER.report()`` groups by exception type and
    shows no label at all.)
    **Guarded itself**, because every safety net in this module calls it, and
    an exception here would escape the net it sits in, into a judged call. If
    counting fails, the loss is still logged — never silent, and never raised —
    by :func:`~ai_common.call_log.counting.count_guarded`, which the recorder, the
    repository and the seam share (#393, #526) and which says why it logs types
    and frames and never a message. The target and the redaction read settings, which is what a
    raising gate could not read; both return a placeholder rather than raise
    (#449), so a ``gate`` failure is counted and not only logged.
    """
    count_failed_write(exc, what=what, lost="an attempt")


async def _write_async(row) -> None:
    """
    Write through the judge path's repository. Never raises an ``Exception``.

    Opens the run first when it is not yet open, as ``recorder.record_call``
    does; a failed open leaves ``RUN.written`` down for the next writer to retry.

    A ``BaseException`` that arrives *during* the write is the one thing that
    propagates: it is counted as a failed write first, because the repository's
    ``_write`` catches ``Exception`` only and would otherwise count it nowhere
    (#385, #393). That stays so: #526 counts interrupted reads and sweep passes
    in the repository, and leaves the attempt row to this handler.
    """
    if row is None:
        return
    try:
        from ai_common.call_log.repos import AsyncCallLog

        log = AsyncCallLog()
        if not RUN.written:
            RUN.written = await log.record_run(RUN.row())
        if await log.record_attempt(row):
            RUN.count_attempt_written()
    except Exception as exc:  # noqa: BLE001 — the repository's own net, doubled
        _count_failure(exc)
    except BaseException as interrupt:
        _count_failure(interrupt)
        raise


def _write_sync(row) -> None:
    """The product path's counterpart of :func:`_write_async`."""
    if row is None:
        return
    try:
        from ai_common.call_log.repos import SyncCallLog

        log = SyncCallLog()
        if not RUN.written:
            RUN.written = log.record_run(RUN.row())
        if log.record_attempt(row):
            RUN.count_attempt_written()
    except Exception as exc:  # noqa: BLE001
        _count_failure(exc)
    except BaseException as interrupt:
        _count_failure(interrupt)
        raise


async def _record_async(pending: _Pending, request, response, *, error, body_read) -> None:
    """
    Build and write one row, and charge the time to the call's tally.

    In a ``finally``, so a write a second interrupt cut short is still charged
    for the seconds it did take.
    """
    began = time.perf_counter()
    try:
        await _write_async(
            _finish(pending, request, response, error=error, body_read=body_read)
        )
    finally:
        if pending.context is not None:
            pending.context.tally.spent_writing(time.perf_counter() - began)


def _record_sync(pending: _Pending, request, response, *, error, body_read) -> None:
    """The sync client's counterpart of :func:`_record_async`."""
    began = time.perf_counter()
    try:
        _write_sync(_finish(pending, request, response, error=error, body_read=body_read))
    finally:
        if pending.context is not None:
            pending.context.tally.spent_writing(time.perf_counter() - began)


def _refused_before_transport(client) -> bool:
    """
    Whether ``client`` is closed, so that ``send`` refuses before any transport.

    A closed client's request is no attempt, and passes through uncounted
    (#449). **Read inside a guard** (#488's review round 3, A2): the read sits
    before :func:`_begin`'s net, and a client whose ``is_closed`` raises, such
    as a subclass's property, made this patch raise into a caller the unpatched
    ``send`` served. On a failure the request takes the normal path instead,
    so a closed client of that kind is recorded as an attempt with no response,
    as every closed client was before #449. Logged at debug, by type only.
    """
    try:
        return bool(client.is_closed)
    except Exception as exc:  # noqa: BLE001 — never raised on a judged call
        logger.debug(
            "Call log: is_closed raised (%s); the request takes the normal path.",
            type(exc).__name__,
        )
        return False


def _wrap_async(original):
    async def send(self, request, *, stream=False, **kwargs):
        if _refused_before_transport(self):
            # Refused before any transport (#449): no attempt, so not counted.
            return await original(self, request, stream=stream, **kwargs)
        pending = _begin(request)
        if pending is None:
            return await original(self, request, stream=stream, **kwargs)
        response = None
        try:
            response = await original(self, request, stream=True, **kwargs)
            if not stream:
                try:
                    await response.aread()
                except BaseException:
                    await response.aclose()
                    raise
        except BaseException as exc:
            await _record_async(pending, request, response, error=exc, body_read=False)
            raise
        try:
            await _record_async(pending, request, response, error=None, body_read=not stream)
        except BaseException:
            await response.aclose()
            raise
        return response

    setattr(send, _MARK, original)
    send.__wrapped__ = original
    return send


def _wrap_sync(original):
    def send(self, request, *, stream=False, **kwargs):
        if _refused_before_transport(self):
            # Refused before any transport (#449): no attempt, so not counted.
            return original(self, request, stream=stream, **kwargs)
        pending = _begin(request)
        if pending is None:
            return original(self, request, stream=stream, **kwargs)
        response = None
        try:
            response = original(self, request, stream=True, **kwargs)
            if not stream:
                try:
                    response.read()
                except BaseException:
                    response.close()
                    raise
        except BaseException as exc:
            _record_sync(pending, request, response, error=exc, body_read=False)
            raise
        try:
            _record_sync(pending, request, response, error=None, body_read=not stream)
        except BaseException:
            response.close()
            raise
        return response

    setattr(send, _MARK, original)
    send.__wrapped__ = original
    return send


# How far down a ``__wrapped__`` chain :func:`_carries_mark` looks. Any real
# stack of wrappers is a handful deep; the bound exists only to end a cycle.
_MAX_WRAPPED_DEPTH = 64


def _carries_mark(send) -> bool:
    """
    Whether this patch is anywhere in ``send``'s ``__wrapped__`` chain.

    Not only on the outermost function (#449): a wrapper laid over ours that
    names what it wraps through ``__wrapped__`` but does not copy our
    attributes would otherwise read as unwrapped, and a second install would
    wrap again — two rows per request, ``SUM(cost)`` doubled.
    ``functools.wraps`` copies both, so it was never the case.

    **A wrapper that sets neither cannot be seen through, and is not**: under
    one, a second install wraps again and writes two rows per request, and
    ``test_an_install_under_a_wrapper_that_hides_ours_wraps_again`` pins that
    residual. **Rejected: a marker on the ``httpx`` client classes**, which
    would see through any wrapper. It outlives the method it describes:
    whatever restores ``send`` — a test's ``monkeypatch``, a foreign wrapper
    that unwinds — leaves the class saying *installed* over an unwrapped
    method, and every later install is skipped. That direction is silent
    under-capture, the failure ``llm_run.seam_*`` exists to expose, while a
    double wrap shows as every attempt written twice. No such wrapper exists
    here: the one probe that wraps ``send`` runs with the patch off. The
    walk is bounded, because a ``__wrapped__`` cycle is a foreign defect this
    must not hang on.

    **The walk reads presence in the chain, not presence on the call path.**
    A replacement that names ours through ``__wrapped__`` and never calls it
    reads as installed, and every install is then skipped: silent
    under-capture, the direction the class marker was rejected for. Accepted
    because nothing here builds one, and the chain is all a reader of the
    method can see without calling it.
    ``test_a_replacement_that_names_ours_and_never_calls_it_reads_as_installed``
    pins that residual.
    """
    for _ in range(_MAX_WRAPPED_DEPTH):
        if hasattr(send, _MARK):
            return True
        send = getattr(send, "__wrapped__", None)
        if send is None:
            return False
    return False


def installed() -> bool:
    """Whether both ``send`` methods currently carry this patch."""
    return _carries_mark(httpx.AsyncClient.send) and _carries_mark(httpx.Client.send)


def install() -> None:
    """
    Wrap ``httpx.AsyncClient.send`` and ``httpx.Client.send``, once.

    The guard is the mark on the method itself rather than a module flag, so it
    holds even against a second copy of this module: a method already wrapped is
    left alone, and two installs leave one wrapping. The mark is looked for down
    the ``__wrapped__`` chain, not only on the outermost function
    (:func:`_carries_mark`).

    **There is no uninstall, and that is deliberate.** The patch's lifetime is
    the process's, as the run's is: an uninstall mid-process would let every
    later request in it go uncaptured with nothing saying so, which is the
    silent under-capture ``llm_run.seam_*`` exists to expose. A test restores
    the original methods itself (``monkeypatch``); production code has no
    reason to.
    """
    if not _carries_mark(httpx.AsyncClient.send):
        httpx.AsyncClient.send = _wrap_async(httpx.AsyncClient.send)  # type: ignore[method-assign]
    if not _carries_mark(httpx.Client.send):
        httpx.Client.send = _wrap_sync(httpx.Client.send)  # type: ignore[method-assign]
