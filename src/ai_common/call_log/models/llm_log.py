"""
The three tables of the LLM call log.

``llm_run`` is one row per **process**, ``llm_call`` one row per logical call,
``llm_attempt`` one row per upstream HTTP request. The third is the one that
makes cost totals true: **the real cost of a call is
``SUM(llm_attempt.cost)``**, and ``llm_call.cost`` is stored beside it as what
the caller believed. The two are kept apart on purpose — the gap between them
is the undercount this project has been publishing, and on the retry probe's
first scenario it was 67% of the call.

Three rules govern the column types, and each of them is a decision with an
argument behind it rather than a convention.

**No enum types in the database** (decision 12). ``status``, ``llm_server``,
``channel`` and ``model`` are all text. A Postgres enum is the wrong shape for
values that change with the roster: adding one is ``ALTER TYPE … ADD VALUE``,
which does not sit comfortably in a migration, and removing one is not
supported at all. The enumerations live in Python and the repositories enforce
them at the only point rows enter. ``sqlalchemy.Enum`` is specifically not used
anywhere here: its native form would create the type this decision forbids, and
its non-native form stores the member's ``.name`` rather than its ``.value``,
which is the wrong string.

**Null means the provider did not report it, and null is never zero.** A call
reporting ``reasoning: 0`` did not reason; a call reporting nothing may have
reasoned freely and not said so, and averaging the two together would invent a
measurement. So every metric column is nullable, and the repositories must
never fill one with a default.

**Cost is ``Numeric``, not ``Float``.** ``SUM(llm_attempt.cost)`` is the
headline query of the whole log, and summing a few hundred binary floats at the
fifth significant figure of a cent accumulates error into precisely the number
the table exists to make trustworthy. Postgres ``NUMERIC`` with no precision is
arbitrary-precision, so nothing is rounded at write time and no scale has to be
guessed now. **The repository must convert with ``Decimal(str(value))``** —
``Decimal(float)`` carries the float's own representation error into a column
chosen to avoid it.

Six deliberate departures from ``docs/design/llm-call-log.md`` are numbered
there. This file is where the **column** departures are argued, and each is
marked ``DEPARTURE`` at its column so it is easy to reverse:

1.  ``llm_run`` stores ``git_dirty_paths`` rather than a ``git_dirty`` boolean.
2.  ``llm_call`` and ``llm_attempt`` each gain a ``started_at``.
3a. ``llm_attempt.call_id`` carries no foreign key.
3b. ``llm_attempt`` gains ``llm_server``. The sweep filters on it and a join
    cannot supply it: the rows that most need filtering are the ones whose
    ``call_id`` is null.
4.  Every table carries ``created_at`` and ``updated_at``. The columns are on
    ``Base``, so the marker is in ``src/ai_common/call_log/models/base.py`` rather than here.
6.  ``llm_attempt`` gains ``run_id``. Not join convenience — **3a makes
    ``call_id`` nullable, so an attempt with no call has no path to its run at
    all**, and those are exactly the rows written when no wrapper published a
    call.

**Five is not missing.** Departure 5 is the failure policy — the first write
failure of each kind is logged, not every one, while every failed read is
logged (#546) — which is behaviour rather than a column. It lives in
``src/ai_common/call_log/repos/ledger.py`` and is argued in the design's §Failure policy. The
numbering is design-wide; closing the gap here would re-collide with it.

Every other column added by the second revision (``6c0e1d2a9b47``) is an
**amendment**, not a departure: an observation falsified the design, the design
was rewritten to match, and no number was spent (#26's rule). Each such column
cites the ticket whose observation it carries.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from enum import Enum

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from ai_common.call_log.models.base import SCHEMA, Base


def _jsonb() -> JSONB:
    """
    JSONB with Python ``None`` bound as **SQL NULL**, which is not the default.

    ``JSONB()`` alone binds ``None`` as the JSON value ``null``. That is a
    *present* value, so ``IS NULL`` no longer finds the row. Measured on
    SQLAlchemy 2.1.4 with the psycopg dialect: ``enrich_attempt``'s
    ``routing_chain=None`` was processed to ``Jsonb(None)``, which dumps as
    ``b'null'``. While ``routing_chain`` was ``String`` the same ``None`` bound
    as SQL NULL, so this revision introduced the regression (#428, review round
    1). It breaks *null means the provider did not report it*.

    Every JSONB column uses this, the two ``NOT NULL`` ones included. On those
    a stray ``None`` is then refused by the constraint. Under the default it
    would be stored as ``null`` and would satisfy the constraint, which is the
    permitting direction. Not a DDL change: ``none_as_null`` is bind-side only.
    """
    return JSONB(none_as_null=True)


class CallStatus(Enum):
    """
    How a logical call ended, as seen by the wrapper.

    **Nothing here is specific to the judge** — Bertan, 2026-08-26. Any model
    call in this repository ends one of these three ways: the product path's
    structured-output call can fail to coerce exactly as a judge stage's can,
    and both paths sit behind the same network. The vocabulary lives beside the
    column it is written into rather than beside any one caller.

    ``_PROBLEM`` on the two that would otherwise read as nouns for *parts of the
    system* rather than as *outcomes*. ``STRUCTURE`` and ``TRANSPORT`` name
    layers; ``STRUCTURE_PROBLEM`` and ``TRANSPORT_PROBLEM`` name what went wrong
    in them, which is what a status column holds.

    **There is no** ``TIMEOUT``, **and there was one until 2026-12-22** (#383).
    The four-value vocabulary was Bertan's, 2026-08-26. The wrapper chose the
    member by ``isinstance(exc, TimeoutError)``. No client timeout that reaches
    the wrapper from a call that does not stream is one, and none here streams;
    nor is the ``CancelledError`` an outer deadline arrives as. So every real
    timeout was written as ``TRANSPORT_PROBLEM`` and nothing failed. The
    alternative was to keep the member and stop writing it. That was rejected
    because a reader's ``status == CallStatus.TIMEOUT.value`` would go on
    returning no rows, which reads as *nothing timed out*: the same silent
    failure, moved into the read.
    Without the member that read is an ``AttributeError``.

    **What retiring it gives up.** The status alone no longer claims to say that
    a call timed out; ask :func:`ai_common.call_log.error_types.failure_kind` of the row's
    ``error_type``. And the column is text, so a row written before the change
    can still hold ``'TIMEOUT'``, from a bare ``TimeoutError`` raised inside the
    runnable. Such a row is left as it is. A reader comparing strings sees a
    status that is not ``OK``, which is right, but ``CallStatus("TIMEOUT")``
    raises ``ValueError``. Nothing in ``src/`` or ``scripts/`` maps the column
    back onto this enum, checked when the member was retired.

    Deliberately a plain ``Enum`` and **not** ``StrEnum``, so that writing
    ``.value`` is the only way to get the string and the discipline is the same
    one decision 14 imposes on ``ai_common``'s enums. Those carry no ``str``
    mixin either, and the three shortcuts that look like they work — ``str()``,
    an f-string, and ``member == "ok"`` — are wrong there. One rule everywhere
    beats two rules and a memory of which is which.
    """

    OK = "OK"
    # The model produced output and the output would not coerce into the
    # pydantic schema it was asked for. Also covers a model that answered in
    # prose instead of calling the tool at all, on the `tool_call_auto` path.
    STRUCTURE_PROBLEM = "STRUCTURE_PROBLEM"
    # The invocation raised, whatever it raised: a client's timeout, a
    # cancellation (an outer deadline's or any other), a reset, an HTTP error
    # the client turned into an exception, a bug inside the runnable.
    # `error_type` says which, in full. A row with this status may sit on top of
    # three upstream attempts, since `.with_retry` retries a raise; a
    # STRUCTURE_PROBLEM row never does, because the coercion failure is reported
    # in the payload rather than raised.
    TRANSPORT_PROBLEM = "TRANSPORT_PROBLEM"


# The three vocabularies below are `llm_attempt`'s, and each is a plain `Enum`
# for `CallStatus`'s reason: the column is text (decision 12) and the
# repository writes `.value`.
#
# **Their case differs on purpose.** Each is spelled as its ticket lists it:
# lowercase for #14's and #34's observation states, uppercase for #23's
# outcomes, like `CallStatus`. Checked against all three tickets on 2026-11-30.
# So `MetadataHeader.ABSENT` is `absent` and `EnrichmentOutcome.ABSENT` is
# `ABSENT`. Those are members of two different vocabularies and not one fact,
# and the case of one says nothing about the other.


class ServedProviderSource(Enum):
    """
    Where a recorded ``served_provider`` was read from — the **observation
    state**, not the source written (#14).

    Not derivable from ``endpoints``: ``body_only`` is not the same fact as a
    null pool, and ``endpoints_only`` cannot be told from ``both_agree`` once
    ``served_provider`` is stored resolved (#24 §4b).
    """

    BOTH_AGREE = "both_agree"
    BOTH_DIFFER = "both_differ"
    ENDPOINTS_ONLY = "endpoints_only"
    BODY_ONLY = "body_only"


class MetadataHeader(Enum):
    """
    The **header condition** of one request, read off it as sent (#34).

    *Present* means under either header name, ``X-OpenRouter-Metadata`` or the
    legacy ``X-OpenRouter-Experimental-Metadata``. ``caller_enabled`` and
    ``caller_other`` are split so that a caller's ``disabled`` is not conflated
    with its ``enabled``. There is no *unknown*: the socket reads the header
    off the request it is about to send (``socket_patch``, #432).
    """

    INJECTED = "injected"
    CALLER_ENABLED = "caller_enabled"
    CALLER_OTHER = "caller_other"
    # Unmutated. Reachable only if the capture and mutation predicates diverged,
    # which is the one violation `llm_call.seam_matched` cannot see.
    ABSENT = "absent"


class EnrichmentOutcome(Enum):
    """
    What a **stamping** sweep pass saw (#23). Null exactly when ``enriched_at``
    is null — an invariant the repository enforces at the only point rows
    enter: ``statements.enrich_attempt`` is the one statement that writes
    ``enriched_at``, and it requires an outcome and writes it beside the stamp
    (#436). The deferring statement writes neither.

    ``ABSENT`` is a 404 past the age bound whose error names the generation
    asked for. ``UNREACHABLE`` is a failure past it — a status other than 200,
    404, 401, 402 and 429, a 404 naming no generation, a 200 that is not a
    record, a timeout or a transport failure — that was the row's and not the
    endpoint's: the endpoint answered a fetch after it (``ai_common.call_log.sweep``,
    #436's review rounds 2 to 4). Never ``ABSENT`` for a row the sweep did not reach
    — that would assert the endpoint answered when it did not.

    ``UNREACHABLE`` is the one outcome another stamp may replace. ``FOUND`` or
    ``ABSENT`` from an overlapping sweep is written over it, because an answer
    beats a non-answer (#463, ``statements._answerable``). No other stamp is
    ever replaced.
    """

    FOUND = "FOUND"
    ABSENT = "ABSENT"
    UNREACHABLE = "UNREACHABLE"


class LlmRun(Base):
    """One row per process. Not per script: a long-lived server is one run."""

    __tablename__ = "llm_run"

    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    # Which application this was: `CallLogSettings.project`. Several write to one
    # log, and a call and an attempt reach it through their `run_id`. Required,
    # and there from the first migration, so no row has to be guessed about.
    project: Mapped[str] = mapped_column(String, nullable=False)
    entry_point: Mapped[str] = mapped_column(String, nullable=False)
    commit_sha: Mapped[str] = mapped_column(String, nullable=False)

    # DEPARTURE 1. The design says `git_dirty`, a boolean. `chunk_store.git_state`
    # returns `(sha, dirty_paths)` and argues in its own docstring against the
    # boolean: it is repo-wide, so an unrelated draft in docs/ marks a run dirty
    # even when everything that produced it is committed, and only the paths let
    # a reader three months later tell those apart. That docstring also warns
    # against keeping a separate flag beside the list, because the two fall out
    # of sync. So the paths are stored and the boolean is a query —
    # `jsonb_array_length(git_dirty_paths) > 0`. An empty array is a clean tree;
    # `["<git unavailable>"]` reads as dirty, which is what git_state intends.
    git_dirty_paths: Mapped[list[str]] = mapped_column(_jsonb(), nullable=False)

    # When the run's first row was built — its first call or attempt row — not
    # when the entry-point seam was entered (design doc, §The entry-point seam).
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    # Null while the run is in progress, and still null if it died. A run with
    # no `finished_at` is a run that did not finish, which is worth being able
    # to find.
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    hostname: Mapped[str] = mapped_column(String, nullable=False)

    # What the socket patch saw over the whole process (#15), written by the
    # entry-point seam at `finish_run` beside `finished_at` (#433) — so null,
    # like it, on a run that did not finish normally, and on every row written
    # before the seam existed. Null too on a finished run whose seam never
    # installed the patch (an entry point that measures the wire, or a failed
    # install): no count was taken, and a 0 would claim one was.
    # `seam_matched` is what the patch *saw* against `COUNT(llm_attempt)`'s
    # what *landed*: `calls > 0, matched = 0` is blind,
    # `matched > 0, attempts = 0` is storage loss, `calls = 0, matched = 0` is
    # no traffic the patch matches, which is OpenRouter's only.
    # `calls = 0, matched > 0` is traffic with no call row: every call bypassed
    # the wrapper, lost its row, or ran unlogged (#491).
    # `seam_matched ≥ SUM(llm_call.seam_matched)`; the difference is matches
    # outside any call, whose attempts carry `call_id IS NULL`.
    seam_matched: Mapped[int | None] = mapped_column(Integer)
    # Requests the seam saw and passed through uncaptured.
    seam_unmatched: Mapped[int | None] = mapped_column(Integer)


class LlmCall(Base):
    """
    One row per logical call, written by the wrapper after the call returns.

    Everything from ``generation_id`` down to ``reasoning_tokens`` is **what the
    caller believed**: it comes off the last attempt's response metadata, and on
    a retried call that is one attempt out of an unbounded number. The truth is
    in ``llm_attempt``.
    """

    __tablename__ = "llm_call"

    call_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(f"{SCHEMA}.llm_run.run_id"), nullable=False, index=True
    )

    # Eval concepts. The product path has neither, and that is not a gap.
    stage: Mapped[str | None] = mapped_column(String)
    case_id: Mapped[str | None] = mapped_column(String)

    # `ModelNames.value` — 'deepseek-v4-flash-0731', never `.name` and never
    # `str(member)`. See CallStatus for why the repository spells it out.
    model: Mapped[str] = mapped_column(String, nullable=False)
    # The `structured_output` mode. Null for a call that asked for none.
    channel: Mapped[str | None] = mapped_column(String)
    # `LlmServers.value` — who we bought the call from. NOT who ran it; that is
    # `llm_attempt.served_provider`, and conflating the two is trap 7.
    llm_server: Mapped[str] = mapped_column(String, nullable=False)
    # The routing constraint we sent, verbatim, as it went on the wire. What we
    # asked for; `served_provider` is what answered, and the finding of
    # 2026-08-25 is that they differ.
    requested_provider: Mapped[dict | None] = mapped_column(_jsonb())

    status: Mapped[str] = mapped_column(String, nullable=False)
    # The bare invocation. The timer stops before the row is written, and the
    # socket's attempt writes — which happen inside it — are timed and
    # subtracted (#432), so this is the model's latency and not ours.
    call_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    # DEPARTURE 2. Not in the design's column list. Without it a call can be
    # placed no more precisely than its run, so two runs interleaved on one
    # machine cannot be untangled and no query can ask what the panel was doing
    # at a given moment. It costs eight bytes and cannot be reconstructed later.
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    generation_id: Mapped[str | None] = mapped_column(String)
    cost: Mapped[Decimal | None] = mapped_column(Numeric)
    finish_reason: Mapped[str | None] = mapped_column(String)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    reasoning_tokens: Mapped[int | None] = mapped_column(Integer)

    # The prompt itself is not stored — it is a pure function of the case, the
    # stage and the templates at `commit_sha`. This hash is what makes that
    # reconstruction checkable rather than merely assumed.
    prompt_sha256: Mapped[str] = mapped_column(String, nullable=False)

    # Failures only, and **in full**. `JudgeResponseError` truncates at 300
    # characters, and on 2026-08-25 that was exactly the gap: MiniMax's failure
    # read `Invalid json output: ` with nothing before the newline, and whether
    # the content was empty or merely unparseable is still unknown because the
    # excerpt did not reach far enough.
    raw_output: Mapped[str | None] = mapped_column(Text)
    # The raised exception's qualified class name, verbatim, by the rule and
    # the function `llm_attempt.error_type` is written with (#383). A row
    # written before that holds the bare `__name__`, `ReadTimeout`.
    error_type: Mapped[str | None] = mapped_column(String)
    error_message: Mapped[str | None] = mapped_column(Text)

    # The DB column is `metadata`; the attribute cannot be, because
    # `Base.metadata` is SQLAlchemy's own. Mapping it under a different Python
    # name is the whole fix, and it is easy to lose in a later edit.
    call_metadata: Mapped[dict | None] = mapped_column("metadata", _jsonb())

    # The **header condition** at call grain (#34): how many requests the socket
    # matched while this call was active. Each call's context carries a fresh
    # `CallTally` that the socket increments (#432), so 0 is a real zero and not
    # a missing value: no matched request reached the socket, whether none was
    # made or the patch was not installed.
    # `llm_server = 'openrouter' AND seam_matched = 0` is headerless (a skipped
    # seam, or transport drift); `seam_matched > COUNT(attempt children)` is a
    # write gap. Named after `llm_run.seam_matched` on purpose: the same meaning
    # at finer grain. No default — a writer that forgot it is refused and
    # counted, rather than recorded as headerless.
    seam_matched: Mapped[int] = mapped_column(Integer, nullable=False)

    # The deadline in force (#385), stored as **columns rather than wrapper-owned
    # `metadata` keys**. The acceptance reads filter on *deadline declared* and
    # print what they excluded, so it is a predicate, and a NOT NULL column makes
    # *undeclared* unforgettable where an absent key would only mean it. It also
    # keeps the wrapper's values out of a dict the caller already writes into.
    #
    # Three states, from two columns: declared with a bound (`True`, > 0),
    # declared none (`True`, null), and undeclared (`False`, null). A forgotten
    # declaration must never read as *no deadline* for a call one cut short.
    # The declared bound, not the remaining budget; never 0, since a
    # declaration ≤ 0 raises at the declaration.
    outer_deadline_seconds: Mapped[float | None] = mapped_column(Float)
    outer_deadline_declared: Mapped[bool] = mapped_column(Boolean, nullable=False)
    # Observed, not declared: the distinct library timeouts the socket reads
    # off `request.extensions["timeout"]` across this call's matched attempts
    # and publishes into the call's tally (#432).
    # `request_timeout=None` is httpx's 5 s per phase, not *no timeout*, which
    # is why the config is not the source. An empty list means no matched
    # request. The retry budget is excluded: the SDK checks it between attempts.
    request_timeouts: Mapped[list] = mapped_column(_jsonb(), nullable=False)


class LlmAttempt(Base):
    """
    One row per upstream HTTP request, written by the socket patch.

    **This is the table that says what a call actually cost.** A row here exists
    for every request that reached the provider, including the ones a retry
    swallowed and the ones that failed — which, on the evidence of 2026-08-25,
    are disproportionately the interesting ones.
    """

    __tablename__ = "llm_attempt"

    attempt_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )

    # DEPARTURE 3a. Nullable by design — a null means a request made outside any
    # call, which is how trap 8 reports itself instead of hiding.
    #
    # Carrying **no foreign key** is the departure, and the reason is write
    # ordering. The socket writes this row while the request is in flight; the
    # wrapper writes `llm_call` only after the call returns, because the row
    # needs the status and the duration. So an attempt is written before the
    # call it belongs to exists, and a foreign key would reject it — turning the
    # log's failure policy into a design constraint on when rows may be written.
    # The reference is real and indexed; it is simply not enforced by the
    # database, which is the same trade decision 12 already makes for the
    # enumerations.
    call_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, index=True)
    # DEPARTURE 6. Not join convenience: 3a makes `call_id` nullable, so an
    # attempt written outside any call has no path to its run at all — and
    # those are exactly the rows the socket will write when no wrapper published
    # a call, the ones a bypass count by `(entry_point, model)` most needs to
    # reach. Required, because the socket will always know the process's run.
    # Carries no foreign key for 3a's own reason: the socket opens the run
    # before its first attempt row (#432), but that open is a write like any
    # other and can fail, and a foreign key would then reject every attempt
    # after it — the failure policy turned into lost rows.
    run_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False, index=True)
    # Order within the call: the call's own count of matched requests. Outside
    # any call (`call_id` null) it is the attempt's order among this run's
    # unattributed attempts, the only order the socket can give a request it
    # cannot attribute (#432). Not unique against `call_id` for that reason.
    seq: Mapped[int] = mapped_column(Integer, nullable=False)

    # DEPARTURE 3b. Not in the design's column list, but the design's own
    # enrichment query filters on it (`WHERE enriched_at IS NULL AND
    # generation_id IS NOT NULL AND llm_server = 'openrouter'` as #436 wrote
    # it; since #467 the id term is a disjunction, a body id or a header id
    # with `http_status` null or, since #520, 200,
    # `statements._awaiting_enrichment`; plus a 60 s floor on
    # `last_enrich_attempt_at`) and it cannot come from a join: the rows that
    # most need filtering are exactly the ones with a null `call_id`. The
    # socket will know it from the request URL.
    llm_server: Mapped[str] = mapped_column(String, nullable=False)
    # DEPARTURE 2, again. Attempts within one call are ordered by `seq`; this is
    # what places them against the clock, which is how the retry timeline that
    # produced this table was read in the first place.
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    # --- phase 1: everything the socket sees, immediately -------------------
    # Phase 1 is not the same as free. The columns marked *header on* are read
    # from `openrouter_metadata`, which is present only when the request
    # carried `X-OpenRouter-Metadata: enabled` (#24): phase 1 means the socket
    # can write it without the sweep, *header on* means there is something to
    # write.
    #
    # `id` in the response body, and nothing else — the id that resolves at
    # `/api/v1/generation`. A 400 carries no body id (#23). An empty or blank
    # `id` is written null, and one with content verbatim, untrimmed (#469,
    # `response.as_generation_id`); rows written before #469 may hold `''`.
    generation_id: Mapped[str | None] = mapped_column(String, index=True)
    # The `x-generation-id` response header, **written always**, not only when
    # the body has none. A 400 carries it, a 401 carries neither, and the
    # endpoint holds nothing for a 400'd generation (#23's paired control). Body
    # first, header as fallback, is a read-side constant; the two columns make
    # provenance structural, so there is no `_source` column here. No index.
    # Blank reads as null here as in the body column (#469).
    # The sweep applies the rule since #467: it fetches
    # `COALESCE(generation_id, generation_id_header)`, and takes a header-only
    # row when `http_status` is null — a raised body read — or 200 (#520),
    # streamed or not, because nothing on the row marks a stream (#449). A
    # header-only row with any other status stays out; a 400 is the one with a
    # reason recorded (the endpoint holds nothing for it). A 400 whose body
    # read raised has a null status, so it is taken in
    # (`statements._awaiting_enrichment`). Whether a header-only id resolves at
    # the endpoint is unobserved; one that does not is stamped `ABSENT` past
    # the give-up bound.
    generation_id_header: Mapped[str | None] = mapped_column(String)
    # Who ran the machine, resolved by a documented precedence (#14):
    # `endpoints.available[].selected: true`, then the top-level `provider`.
    # **Resolved is not tidied** — resolution picks which raw string is written,
    # and that string is then **verbatim, always** (decision 16). No
    # case-folding, no trimming, no reconciliation against `LlmServers` even
    # when the string matches one. Normalising at write time is irreversible and
    # turns a record of the call into a record of our opinion about it. `GROUP
    # BY served_provider` returning three spellings of one company is correct
    # behaviour, not a defect. Trap 9.
    served_provider: Mapped[str | None] = mapped_column(String)
    # `ServedProviderSource.value` — the observation state. Stored, never
    # inferred from `endpoints` (see the enum).
    served_provider_source: Mapped[str | None] = mapped_column(String)
    # The reading that lost. Populated **only** for `both_differ`.
    served_provider_alt: Mapped[str | None] = mapped_column(String)
    # `model` in the response body — the wire id, e.g. 'minimax/minimax-m3'.
    # Kept beside `llm_call.model`, which holds the canonical name, so that
    # grouping and console-matching each have their own column instead of one
    # being derived from the other by string surgery.
    model_alias: Mapped[str | None] = mapped_column(String)
    # `model` in the **request** body, to be read by the socket before the send
    # and written on every attempt, no-response and raised ones included — where
    # `model_alias` is null. The slug `ai_common` resolved the `ModelNames`
    # value to (#387). Nullable only because a request whose body the socket
    # cannot parse must still leave its attempt row: under NOT NULL that row
    # would be refused and counted, and the attempt — billed, perhaps — lost.
    requested_slug: Mapped[str | None] = mapped_column(String)
    # `system_fingerprint` in the response body; null on 15 of 16 captured
    # bodies, and null means not reported. Printed by the acceptance read, never
    # a gate (#387).
    system_fingerprint: Mapped[str | None] = mapped_column(String)
    # `openrouter_metadata.endpoints` — `total` and `available`, **header on**
    # (#20). The permaslug is hoisted to a sibling key only when every entry
    # carries the same string; when they do not, the entries keep their own
    # `model` and the sibling is absent, so the anomaly is carried in the data
    # (a `logger.warning`, never an assert). A pool-level `model` of its own
    # reads like a hoisted one, and is warned about (`socket_patch.pool_of`,
    # #449). Order in `available` is preserved and
    # is not a ranking. The name `endpoints`, not `candidate_pool`: Bertan,
    # 2026-11-30, on #427.
    endpoints: Mapped[dict | None] = mapped_column(_jsonb())
    # `openrouter_metadata.attempt`, **header on** — OpenRouter's counter over
    # its upstream tries, verbatim, and never ours; that is `seq`. Not
    # `attempt`, which would collide with both `llm_attempt` and `seq` (#18).
    openrouter_attempt: Mapped[int | None] = mapped_column(SmallInteger)
    # `MetadataHeader.value`, to be read off the request **as sent**, after the
    # socket's mutation step (#34). "Header carried" is `injected` or
    # `caller_enabled`.
    metadata_header: Mapped[str] = mapped_column(String, nullable=False)
    # Null when the send raised — a connection error is still an attempt, and
    # may still have been billed. Null **even when the status line arrived**
    # before the body read raised: such an attempt got no response the caller
    # could use, and R-g counts it as *no response* (#385 item 4, #432). The
    # headers that did arrive still give `generation_id_header`, and the sweep
    # looks a generation up by it when the body gave none (#467). A null or a
    # 200 here is what admits a header-only row to the working set (#520), so
    # one with any other status — a 400 among them — is never fetched, and a
    # 400 whose body read raised is.
    http_status: Mapped[int | None] = mapped_column(Integer)
    # The raised exception's qualified class name, verbatim — `httpx.ReadTimeout`
    # — and null on an attempt that got a response. Never classified at write
    # time, so a timeout can later be told from a reset without a write-time
    # rule that could fail silently (#385). Bertan, 2026-11-30, on #427.
    error_type: Mapped[str | None] = mapped_column(String)
    cost: Mapped[Decimal | None] = mapped_column(Numeric)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    reasoning_tokens: Mapped[int | None] = mapped_column(Integer)
    finish_reason: Mapped[str | None] = mapped_column(String)
    # `choices[0]` of the response body, **with or without the header** — in
    # all six of #13's success bodies, the three baselines included, so it is
    # phase 1 and not the phase-2 column the design first made it (#24).
    native_finish_reason: Mapped[str | None] = mapped_column(String)
    # `openrouter_metadata.generation_time`, **header on**; equal to the
    # generation record's own value (787/789/780 ms against the endpoint's).
    generation_time: Mapped[float | None] = mapped_column(Float)
    # Measured at the socket, so it includes the provider's queueing and not
    # ours.
    request_seconds: Mapped[float] = mapped_column(Float, nullable=False)

    # --- phase 2: the generation endpoint, seconds later (6.84-13.84 s) -----
    # `provider_responses[]` verbatim, one object per **upstream try** — not
    # the `'Parasail:429 -> Venice:200'` rendering the column was first
    # specified as, which is a string a reader would have to parse back (#18).
    # The fallback chain is the evidence that settled the MiniMax channel
    # question, and it is recoverable for failed attempts too now that
    # enrichment attaches here rather than to the call. A 429 inside it is an
    # upstream try within one of our attempts, never a retry we made.
    routing_chain: Mapped[list | None] = mapped_column(_jsonb())
    # Generation endpoint; **not** `generation_time` — 718 ms against 780 ms on
    # the same generation.
    latency: Mapped[float | None] = mapped_column(Float)
    # The generation endpoint body, archived whole (#18): a field nobody
    # promoted today is still readable later, and the record wins any dispute
    # with a promoted column. Not a cost source.
    generation_record: Mapped[dict | None] = mapped_column(_jsonb())
    # Trap 4. Null until a pass **stamps**, which it does even when enrichment
    # finds nothing, or every sweep re-fetches the same permanently-missing
    # generations forever. *Not yet swept* and *swept, nothing there* must stay
    # distinguishable, which is why this is a timestamp and not a boolean
    # derived from `routing_chain IS NULL`. The terminal marker, and what the
    # partial index is built on. Terminal except in one case: an overlapping
    # sweep's answer may re-stamp an `UNREACHABLE` row, which rewrites this
    # time to the answer's `now()`: its transaction's start, not its commit, so
    # it can move backwards (#463, `statements._answerable`).
    enriched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # `EnrichmentOutcome.value` — never `sqlalchemy.Enum` (decision 12). Null
    # exactly when `enriched_at` is null, kept by the statements (see the enum).
    enrichment_outcome: Mapped[str | None] = mapped_column(String)
    # How many passes' looks were written to this row, stamping or deferring.
    # A look is counted only when its write matches the row, so a write that an
    # overlapping sweep's stamp made a no-op adds none, and the count can fall
    # short of the fetches made (#463). In **no** predicate: the record that a
    # row was looked at N times, which cannot be reconstructed after the fact
    # (#23). The database's 0, so the socket's
    # insert need not name it.
    enrich_attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    # What the sweep's 60 s rate floor reads. A bound on rate, so it is a
    # property of the operator; the give-up bound is the attempt's age, a
    # property of the subject, and reads `started_at` instead.
    last_enrich_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )

    __table_args__ = (
        # The sweep's working set, and nothing else. A partial index keeps it
        # proportional to the rows still awaiting enrichment rather than to the
        # table, which only ever grows — nothing is ever deleted (decision 19).
        #
        # **The predicate is unchanged by the 60 s floor, on purpose.** The
        # floor is query-only: `now() - interval` is not immutable, so Postgres
        # refuses it here, and the index's job is unaffected by how often a
        # pending row may be re-asked. The query's `WHERE` implies this one,
        # which is all a partial index needs.
        #
        # **The id disjunction is the query's, equivalent and not spelled
        # alike** (#467, #520): a body id, or a header id on a row with no
        # response or a 200.
        # The compiled query renders the outer `OR` with no parentheses round
        # the `AND` arm (`test_db_repos.py`'s literal); this text wraps the
        # arm in them. `AND` binds tighter than `OR`, so the two parse to the same
        # expression, and `pg_indexes` reads it back in Postgres's own form.
        # Comparing the strings for drift finds a mismatch that is none.
        # `EXPLAIN` on a throwaway Postgres 17.4 read this index chosen, the
        # disjunction gone from `Filter` (design doc footer, 2026-12-23).
        # The first migration here creates it as it stands. In
        # clause-and-effect it came in three steps, the last two being the
        # header arm (`9e4a467c0d21`) and its 200 (`b7d3e1a5c942`).
        Index(
            "ix_llm_attempt_pending_enrichment",
            "llm_server",
            postgresql_where=text(
                "enriched_at IS NULL AND (generation_id IS NOT NULL "
                "OR (generation_id IS NULL AND generation_id_header IS NOT NULL "
                "AND (http_status IS NULL OR http_status = 200)))"
            ),
        ),
    )
