"""
Every statement the call log writes, built and never executed.

**The split is what makes the rest testable.** A repository that builds and
executes in one method can only be checked against a database; these functions
return SQLAlchemy Core constructs, so what the log is about to write can be
compiled to a string and asserted against, hermetically, with no connection and
no rows. `test_db_repos.py` reads the compiled SQL of every one of them. The
executors in `call_log.py` are then thin enough that what is left untested by
that arrangement is the part that genuinely needs a live database.

Three rules live here rather than in the callers, because a rule a caller has to
remember is a rule that holds until the next call site is written:

**Core ``update()``, never ``text()``.** ``updated_at`` is maintained by
SQLAlchemy's ``onupdate``, which is applied when the *statement* is built — so a
handwritten ``text("UPDATE llm_attempt SET …")`` silently leaves the column at
its insert value while the row changes underneath it. Measured 2026-08-26: raw
``text()`` executemany moved ``updated_at`` on 0 of 300 rows, Core ``update()``
on 300 of 300, for 7.6 ms per 300 rows.

**Cost is ``Decimal(str(value))``.** ``SUM(llm_attempt.cost)`` is the headline
query of the whole log, and ``Decimal(0.00123)`` carries the float's own
representation error into the column chosen to avoid it. Since a caller reading
a price off a JSON body has a float in hand, the conversion is applied here to
**every** value bound for a ``Numeric`` column, rather than being a thing the
wrapper and the socket patch must each get right.

**Nulls are dropped, not written.** ``None`` on a mapped attribute means the
caller did not set it, and the two columns where that matters —
``created_at``/``updated_at`` — have server defaults that a bound ``NULL`` would
override with an error. Since null and unset are the same thing for every other
column in this schema, dropping is safe: design §Schema's rule is that null
means *the provider did not report it*, which is exactly what omitting produces.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    Float, Numeric, Select, Update, and_, func, or_, select, text, update,
)
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.dialects.postgresql import Insert as PostgresInsert

from ai_common.call_log.models import Base, EnrichmentOutcome, LlmAttempt, LlmCall, LlmRun


def to_money(value: Any) -> Decimal | None:
    """
    A price, as an exact decimal. ``None`` stays ``None`` — it is not zero.

    ``str`` first and always, including for a value that is already a float:
    ``Decimal(0.1)`` is ``0.1000000000000000055511151231257827…`` and
    ``Decimal(str(0.1))`` is ``0.1``. A ``Decimal`` passed in is returned
    unchanged rather than round-tripped through ``str``, which would be
    harmless but pointless.
    """
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def values_of(row: Base) -> dict[Any, Any]:
    """
    The set columns of a model instance, keyed by :class:`~sqlalchemy.Column`.

    **The instances are data holders and are never added to a session.** They
    are used because they keep one definition of the columns — a
    ``dict[str, Any]`` per call site would let a typo become a silently missing
    column — and because the measured cost of the ORM's identity map (125.5 ms
    against 67.5 ms for Core, 300 rows) is a cost this layer declines to pay per
    call.

    **Iterated through the mapper, not through ``__table__.columns``**, and
    ``llm_call.metadata`` is why. That column is mapped under the Python name
    ``call_metadata`` because ``Base.metadata`` owns the other one — but
    ``Column.key`` is ``metadata``, the same as ``Column.name``, since only the
    *mapper* knows about the rename. So the obvious loop does
    ``getattr(row, "metadata")`` and reads SQLAlchemy's ``MetaData`` object off
    the class, which then reaches ``values()`` as a value to bind. It does not
    fail quietly: ``ArgumentError: SQL expression element expected, got
    MetaData()``. It does fail confusingly, and it fails for every future column
    whose attribute name differs from the database's.

    ``mapper.column_attrs`` is keyed by the attribute name and carries the
    Column beside it, so both halves come from the one place that knows they
    differ. The dict is then keyed by the Column object itself rather than by
    either string, which leaves nothing for a later reader to get wrong.
    """
    values: dict[Any, Any] = {}
    for attribute in sa_inspect(type(row)).column_attrs:
        value = getattr(row, attribute.key)
        if value is None:
            continue
        column = attribute.columns[0]
        # `Float` subclasses `Numeric`, so the obvious isinstance check would
        # convert `call_seconds` and `request_seconds` — durations, measured
        # with a stopwatch and meaningless past the millisecond — into exact
        # decimals, and would then hand psycopg a Decimal for a double
        # precision column. Money is the arbitrary-precision type; a latency is
        # not.
        if isinstance(column.type, Numeric) and not isinstance(column.type, Float):
            value = to_money(value)
        values[column] = value
    return values


def _require_id(value: uuid.UUID | None, name: str) -> uuid.UUID:
    """
    Refuse to build a statement missing an id the caller must supply.

    Two cases, one rule. A **primary key** left to the column default would be
    generated and never learned by the caller. A **required reference** with no
    default — ``llm_attempt.run_id`` (#432) — would be dropped by
    :func:`values_of` as unset and refused only by the database.

    The key columns carry ``default=uuid.uuid4``, so an insert without an id would
    succeed and generate one — and the caller would never learn it. That is
    fatal for this schema rather than untidy: ``call_id`` travels in a
    contextvar to the socket, which writes attempt rows referencing it *before*
    the call row exists. An id the wrapper does not know is a call whose
    attempts can never be joined to it.

    Raising is safe here despite the failure policy, because the executors catch
    everything: a caller's bug becomes a counted, reported miss rather than a
    crashed judge run.
    """
    if value is None:
        raise ValueError(f"{name} must be supplied by the caller, not defaulted")
    return value


def insert_run(run: LlmRun) -> PostgresInsert:
    """
    Insert a run, or do nothing if it is already there.

    Design §Schema: created lazily by the first write that needs one — a call
    row's, or since #432 an attempt row's — so no entry point has to remember
    to open a run. Every open after the first then hits
    the conflict, which is why this is ``DO NOTHING`` and not ``DO UPDATE`` —
    the row's later columns (``finished_at``) belong to :func:`finish_run`, and
    an upsert here would overwrite a finished run's own timestamps with the
    values the first writer happened to carry.
    """
    _require_id(run.run_id, "run_id")
    return insert(LlmRun.__table__).values(values_of(run)).on_conflict_do_nothing(
        index_elements=[LlmRun.__table__.c.run_id]
    )


def finish_run(
    run_id: uuid.UUID,
    finished_at: datetime,
    *,
    seam_matched: int | None,
    seam_unmatched: int | None,
) -> Update:
    """
    Stamp a run as finished, with what the socket saw over the whole process.

    The only UPDATE on ``llm_run``, and the reason ``finished_at`` is nullable:
    a run without one is a run that did not finish, which is worth being able to
    query for. The seam counters (#15) are written here and nowhere else, so
    they are null exactly where ``finished_at`` is. Keyword-only and required,
    because two integers side by side are the easiest pair to swap, and a
    default of 0 would write a real zero for a count nobody passed. ``None`` is
    the caller saying no count was taken — the socket patch was never installed
    in this run, because the entry point measures the wire or the install
    failed — and it is written as null, never as 0 (#450 review round 2). The
    one production caller is the entry-point seam, :mod:`ai_common.call_log.run`
    (#433).
    """
    return (
        update(LlmRun.__table__)
        .where(LlmRun.__table__.c.run_id == run_id)
        .values(
            finished_at=finished_at,
            seam_matched=seam_matched,
            seam_unmatched=seam_unmatched,
        )
    )


def insert_call(call: LlmCall) -> PostgresInsert:
    """One logical call, written by the wrapper after the call returns."""
    _require_id(call.call_id, "call_id")
    _require_id(call.run_id, "run_id")
    return insert(LlmCall.__table__).values(values_of(call))


def insert_attempt(attempt: LlmAttempt) -> PostgresInsert:
    """
    One upstream HTTP request, written by the socket while it is in flight.

    ``call_id`` is deliberately not required: a null one means a request made
    outside any call, which is how trap 8 reports itself instead of hiding.
    ``run_id`` **is** required, though it is no primary key: it is ``NOT NULL``
    with no default, and ``values_of`` drops a ``None``, so a writer that forgot
    it would compile and be refused only by the database — the row lost, with
    what may be a billed cost on it. Refused here it is the same counted miss,
    found by a test instead of a run (#432).
    """
    _require_id(attempt.attempt_id, "attempt_id")
    _require_id(attempt.run_id, "run_id")
    return insert(LlmAttempt.__table__).values(values_of(attempt))


# The give-up bound: how old an attempt must be before a 404 is read as
# *permanently absent* and a failed fetch as *unreachable* (#23). **Unmeasured,
# and registered as such**: the generation endpoint's lag has been observed five
# times, 6.84 s to 13.84 s (design §*The generation record is not readable
# immediately*), which says nothing about its tail and so bounds nothing. 24
# hours is deliberately generous so that it is not later cited as a measured
# window. It is the attempt's **age**, a property of
# the subject, and never a try count, which would make a row's terminal state a
# function of how often someone ran the sweep. Spelled as the SQL interval
# literal it renders to, so a compiled-SQL test reads it.
GIVE_UP_AGE = "24 hours"


@dataclass(frozen=True)
class EnrichmentWrite:
    """
    One row's part of a sweep pass, as data: what the sweep decided, before any
    statement exists.

    ``outcome`` ``None`` is a **deferral** — the row was looked at and nothing
    terminal is known yet — and anything else is a **stamp** with that outcome.
    Data rather than a statement so that the sweep's decisions can be asserted
    against literals, and so that the repository builds every statement inside
    its ``try`` (:meth:`AsyncCallLog._write`'s reason).
    """

    attempt_id: uuid.UUID
    outcome: EnrichmentOutcome | None
    routing_chain: list | None = None
    latency: float | None = None
    generation_record: dict | None = None


@dataclass(frozen=True)
class EnrichmentLanded:
    """
    What one pass's writes became: how many were committed — all of them, or
    0 — and the rows **set aside**, whose own write the database refused and
    which were committed as a deferral instead (``enrich_attempts``).

    ``unconfirmed`` says which kind of 0 it is (#511): the pass's first commit
    failed after every write had executed, so **it may have landed** (#465).
    It is not set for any other lost pass, the retry's own failed commit
    among them (``_commit_failed`` says why). It is left **out of equality**,
    so that the counts compare as they did before it existed; a caller that
    means to check it reads it by name.
    """

    written: int
    set_aside: frozenset[uuid.UUID] = frozenset()
    unconfirmed: bool = field(default=False, compare=False)


def enrichment_write(write: EnrichmentWrite) -> Update:
    """The statement for one :class:`EnrichmentWrite`: a deferral or a stamp."""
    if write.outcome is None:
        return defer_enrichment(write.attempt_id)
    return enrich_attempt(
        write.attempt_id,
        outcome=write.outcome,
        routing_chain=write.routing_chain,
        latency=write.latency,
        generation_record=write.generation_record,
    )


def _looked_at() -> dict[str, Any]:
    """
    What every pass that looked at a row writes, stamping or deferring.

    ``enrich_attempts`` is incremented in the database, never read and
    rewritten, so two passes counting at once cannot lose one. The time is the
    database's ``now()``, never a bind, because the 60 s floor in
    :func:`pending_enrichment` compares it against the database's ``now()``:
    a stamp in the sweep host's clock would compare two machines' clocks, and
    a host two minutes behind would re-fetch on every pass (#436, from #437's
    review). ``base.py``'s ``server_default=func.now()`` is the same choice.
    """
    attempt = LlmAttempt.__table__.c
    return {
        "enrich_attempts": attempt.enrich_attempts + 1,
        "last_enrich_attempt_at": func.now(),
    }


def _unstamped(attempt_id: uuid.UUID):
    """
    The row, and only while no pass has stamped it: the guard of a deferral and
    of an ``UNREACHABLE`` stamp.

    Two sweeps can select the same pending rows: the working set is global,
    every entry point sweeps at exit, and a pass writes its looks only after
    all its fetches, so the 60 s floor bounds sequential re-fetching and not
    two separate processes sweeping at once (#463). With this guard a deferral
    or an ``UNREACHABLE`` written to a row another pass stamped matches
    nothing, so it can never replace what that pass found, and a re-run
    changes nothing. An answer is guarded by :func:`_answerable` instead.
    """
    attempt = LlmAttempt.__table__.c
    return and_(attempt.attempt_id == attempt_id, attempt.enriched_at.is_(None))


def _answerable(attempt_id: uuid.UUID):
    """
    The row, while no pass has stamped it or the only stamp is
    ``UNREACHABLE``: the guard of an answer, ``FOUND`` or ``ABSENT`` (#463).

    Under :func:`_unstamped` alone the first committed stamp won whatever it
    said. Past the give-up bound a row is stamped ``UNREACHABLE`` from one
    failed fetch when the endpoint answers the next one (``ai_common.call_log.sweep``, the
    transient-blip trade). So of two overlapping sweeps, one could get a 502 on
    the row and commit ``UNREACHABLE`` first, and the record the other fetched
    then matched no row and was lost for good, though the endpoint had served
    it. Found by reading in #436's review and never measured.

    **An answer replaces a non-answer, and nothing else.** ``UNREACHABLE`` says
    the endpoint did not answer about the row. A record or the endpoint's own
    404 is the answer it lacked, so it is written over it, and the count goes
    up by the look that found it. ``FOUND`` and ``ABSENT`` still never replace
    each other: the first committed answer stands. And an ``UNREACHABLE`` is
    guarded by :func:`_unstamped`, so it never replaces an answer in either
    commit order. **The trade:** a row is no longer stamped exactly once. An
    ``UNREACHABLE`` row can be re-stamped by an answer, and ``enriched_at``
    is then rewritten to the answer's ``now()``. In Postgres that is the
    start of the answer's transaction, not its commit. That transaction may
    have begun before the ``UNREACHABLE``'s, so the time can move backwards.
    This follows from Postgres's documented ``now()`` and is not measured. It
    can happen only while two sweeps overlap, because a stamped row leaves the
    working set, so no later sweep fetches it again.

    **One way the record can still be lost:** the database refuses the answer's
    write. ``enrich_attempts`` then sets the write aside as a deferral, which
    :func:`_unstamped` guards, and the row ends ``UNREACHABLE`` in either
    commit order. If the ``UNREACHABLE`` committed first, the deferral matches
    nothing. If the deferral committed first, the row is still unstamped, so
    the ``UNREACHABLE`` then stamps it. Without an overlap the row would stay
    pending and be set aside on every sweep. That needs a refused write (a
    record holding ``\\u0000`` is the one known shape) and an overlap at once.
    It is left open, and ``test_db_sweep.py`` pins both orders.

    **Duplicate fetches are not closed here, and are accepted** (Bertan's
    decision on #463). Claiming rows before fetching would take a second
    transaction per pass, against #23's one. And if it were written to
    ``last_enrich_attempt_at``, the column the floor reads, the floor would
    show the rows of any pass that runs longer than 60 s to other sweeps
    again. That follows from reading the code. How long a pass's fetches take
    was estimated from fetches timed on 2026-12-07 (#468): about 41 s for 100
    rows at the cold mean, and about 74 s at the slowest round's rate, 0.74 s
    a fetch, which is past the 60 s. The database's reads were not timed. An
    exit pass is cut at ``sweep.EXIT_BUDGET``, 45 s; a standalone pass has no
    budget, so a pass at that rate outlasts the floor. How many duplicates
    there are is unmeasured. Overlap needs two separate processes,
    since one panel run is one process with one exit sweep.
    """
    attempt = LlmAttempt.__table__.c
    return and_(
        attempt.attempt_id == attempt_id,
        or_(
            attempt.enriched_at.is_(None),
            attempt.enrichment_outcome == EnrichmentOutcome.UNREACHABLE.value,
        ),
    )


def enrich_attempt(
    attempt_id: uuid.UUID,
    *,
    outcome: EnrichmentOutcome,
    routing_chain: list | None = None,
    latency: float | None = None,
    generation_record: dict | None = None,
) -> Update:
    """
    Phase 2, **stamping**: what a sweep pass learned that is terminal.

    **The stamp is not a parameter.** Trap 4: ``enriched_at`` is set even when
    the sweep finds nothing, or every future sweep re-fetches the same
    permanently-missing generations forever. It was a required argument until
    #436; it is now the database's ``now()``, which no caller can omit — and
    the clock the floor reads (:func:`_looked_at`).

    **``outcome`` is required, and it keeps the invariant**: this is the only
    statement that writes ``enriched_at``, and it writes ``enrichment_outcome``
    beside it, so ``enrichment_outcome IS NULL`` exactly when ``enriched_at IS
    NULL`` holds of every row this layer writes. The outcome is checked
    against what it is stamped with, raising before any statement exists:
    ``FOUND`` is a record in hand and needs one, and ``ABSENT`` and
    ``UNREACHABLE`` are its absence and may carry no finding. Either mismatch
    would state a fact the endpoint never did. The repository builds inside its
    ``try``, so this is a counted miss and never a crash.

    The findings are written as ``None`` when absent rather than omitted,
    unlike an insert: this is an UPDATE, and the column being updated to null is
    a statement about what enrichment found. That null is **SQL NULL** on the
    JSONB columns too, because the models build them with ``none_as_null=True``.
    Bare ``JSONB()`` would bind the JSON value ``null`` here, and
    ``routing_chain IS NULL`` would stop finding *swept, nothing there* (#428,
    review round 1).

    **Only phase-2 columns may appear here**, because every finding is bound
    even when absent. ``native_finish_reason`` and ``generation_time`` were
    findings of this statement until #24 moved them to phase 1, where the
    socket writes them off the response body; left in, every stamp would erase
    what the socket recorded. ``served_provider_alt`` is the same rule from the
    other side: the chain's own provider reading is archived inside
    ``routing_chain`` and ``generation_record`` and is never written over it,
    nor used to cross-check ``served_provider`` (#436).

    **Guarded by what the stamp is** (#463). An ``UNREACHABLE`` is guarded by
    :func:`_unstamped`, so it is a no-op on any stamped row. An answer,
    ``FOUND`` or ``ABSENT``, is guarded by :func:`_answerable`, so it also
    replaces an ``UNREACHABLE`` that an overlapping sweep committed first.
    """
    if not isinstance(outcome, EnrichmentOutcome):
        raise TypeError(f"outcome must be an EnrichmentOutcome, not {outcome!r}")
    found = outcome is EnrichmentOutcome.FOUND
    if found and generation_record is None:
        raise ValueError("a FOUND stamp needs the generation record it found")
    if not found and (
        routing_chain is not None or latency is not None or generation_record is not None
    ):
        raise ValueError(f"an {outcome.value} stamp carries no finding")
    guard = _unstamped if outcome is EnrichmentOutcome.UNREACHABLE else _answerable
    return (
        update(LlmAttempt.__table__)
        .where(guard(attempt_id))
        .values(
            enriched_at=func.now(),
            enrichment_outcome=outcome.value,
            routing_chain=routing_chain,
            latency=latency,
            generation_record=generation_record,
            **_looked_at(),
        )
    )


def defer_enrichment(attempt_id: uuid.UUID) -> Update:
    """
    Phase 2, **deferring**: the row was looked at, and nothing terminal is known.

    A 404 younger than the give-up bound, or a fetch that failed before it
    (#23). It writes no stamp and no outcome — only the count and the time the
    floor reads — so the row stays pending. A success swept inside the
    endpoint's availability lag would otherwise lose its routing chain
    permanently, and read *swept, nothing there*.

    **A second builder, not a relaxed :func:`enrich_attempt`**: that builder's
    stamp is trap 4's guarantee, and an optional stamp is one a caller can
    forget.
    """
    return update(LlmAttempt.__table__).where(_unstamped(attempt_id)).values(**_looked_at())


def _fetchable_id():
    """
    The id a pending row is fetched by: the body's, or the header's when the
    body carried none (#467). *Body first, header as fallback* is the read-side
    rule ``LlmAttempt.generation_id_header`` states, and the sweep is the read
    side it exists for; the argument order is that rule, so a row carrying
    both is fetched by its body id. Labelled ``generation_id``, the name the
    sweep and the repositories have always read, so neither changed.

    ``coalesce`` falls back on null only, not on an empty string. Since #469
    capture writes neither column as ``''``: ``response.as_generation_id``
    reads an empty or blank body id or ``x-generation-id`` as null. A row is
    then pending by whichever id has content, under the rule
    :func:`_awaiting_enrichment` states. So a raised-body row whose header
    was blank, with no body id, is not pending; and a 200 whose body id was
    blank and whose header carried one is a header-only 200, pending and
    asked by its header id (#520). Before #469 such a row was selected with
    ``''``, took ``NO_ID`` and was stamped ``UNREACHABLE`` past the bound;
    from #469 to #520 it was never fetched or stamped.

    Rows written before #469 can still hold ``''`` in either column, and
    they are filtered nowhere here. Such a row is selected with ``''`` —
    its header id never asked, when the ``''`` is the body's — and
    ``sweep._askable`` refuses it, so it takes ``NO_ID`` (*an empty
    generation id, not asked*), is deferred, and past the bound is stamped
    ``UNREACHABLE`` once the endpoint answers a later fetch. It fails loud —
    deferred and counted, nothing false stamped. #469 fixed capture rather
    than the working set (review round 3 of #514, N1): excluding ``''`` here
    would change the index predicate and need a migration, for rows no new
    write produces. A one-off backfill (``SET ... = NULL WHERE ... = ''``)
    would change neither, and #469's brief puts it out of scope: there is
    no backfill and no migration, and ``_askable`` handles those rows.
    """
    attempt = LlmAttempt.__table__.c
    return func.coalesce(attempt.generation_id, attempt.generation_id_header).label(
        "generation_id"
    )


def _awaiting_enrichment(llm_server: str, project: str):
    """
    The rule a row is pending by, shared by :func:`pending_enrichment` and
    :func:`newest_pending` so the control is drawn from rows the working set
    can hold. Unstamped, on the sweep's server, **of this project's runs**, and either

    - **a body id**, ``generation_id IS NOT NULL``, as #436 specified; or
    - **a header id, and no response or a 200** (#467, #520):
      ``generation_id IS NULL AND generation_id_header IS NOT NULL AND
      (http_status IS NULL OR http_status = 200)``. Two shapes of row:

      - *no response*: the status line and headers arrived and the body read
        then raised — a ``ReadTimeout`` or ``RemoteProtocolError`` mid-body —
        and the attempt may have been billed. Until #467 it never entered the
        working set, so it was never fetched, stamped or counted.
      - *a 200 whose body gave no usable id*: no ``id``, or an empty or blank
        one, which #469 reads as absent. The header id is the only id that can
        look its generation up, and #23 §7 found the two ids agreeing on all 7
        attempts that carried both. Until #520 its header id was never asked.
        Neither a missing nor a blank body id has been seen on the wire.

    **Whether a header-only id resolves at ``/api/v1/generation`` is
    unobserved**, and nothing here depends on it. If it does not, the endpoint
    should answer *Generation <id> not found* — what an unknown well-formed id
    drew live on 2026-12-01, where only a malformed id drew a 400 — and the
    row is deferred inside the give-up bound and stamped ``ABSENT`` past it,
    which is a true record where there was none. That the lookup succeeds is
    not claimed.

    **The status term decides a header-only row, and it is null or 200
    exactly.** Two decisions are recorded, the trades taken knowingly:

    1. **A 400 stays out.** It carries a header id, but #23's paired control
       measured that the endpoint holds nothing for a 400'd generation. Taking
       it would re-fetch a measured negative every sweep for 24 h before
       ``ABSENT``.
    2. **A streamed 200 is taken** (#520). The socket writes a ``stream=True``
       caller's row with a status and the header id and no body id, since the
       caller reads the body itself, and nothing on the row marks it as
       streamed (#449): a rule keyed on 200 cannot tell it from a body that
       carried no id, so it takes both. A streamed 200 has the header id as
       its only id too. No caller under ``src/`` streams today.

    *Every other header-only row that kept a status stays out* — a 429, a 502,
    any status that is not 200, the rest of the 2xx range included — by the
    same term, with no reason recorded for any of them; taking one in would be
    a decision of its own.

    *A 400 whose body read raised is taken in.* The socket writes
    ``http_status`` null whenever the body read raised, status line or not
    (#385 item 4), so that row is the shape a raised 200 is, and taking the
    200 takes it. It is fetched every sweep for 24 h and then stamped
    ``ABSENT``: a true record, at the cost trade 1 avoids for a 400 that got
    its body. A 400 whose body read raised has not been seen live.

    **The 200 is spelled inline, not bound.** A partial index is used only
    where the planner can prove the query's ``WHERE`` implies the index's
    predicate, and in a generic plan it cannot prove that from a parameter.
    Measured on a throwaway Postgres 17.4, empty table,
    ``plan_cache_mode = force_generic_plan`` (design doc footer, 2026-12-23):
    the literal read the partial index, ``$1`` a ``Seq Scan``.

    **Only this project's rows.** Several projects write to one log, and each
    sweeps with its own OpenRouter key. What the endpoint answers for a
    generation of another account is **not observed**. The expected answer is the
    *Generation <id> not found* that an unknown id draws, and past the give-up
    bound that is stamped ``ABSENT``, for good: one project's exit would have
    written off another's records. Between keys of one account it may be found,
    and then the term costs nothing. In
    clause-and-effect the log had one writer and no such term. The project is the
    run's, so an attempt whose run row never landed is no project's and is not
    swept. The socket opens the run before it writes an attempt, so that takes a
    write that failed between two that did not.

    ``generation_id IS NULL`` in the second arm is implied by the first arm
    failing, and is spelled so that each arm reads as one shape of row. The
    partial index ``ix_llm_attempt_pending_enrichment`` carries an
    equivalent disjunction at head, so the query's ``WHERE`` implies the
    index's once revision ``b7d3e1a5c942`` is applied; until then see the
    design doc's *Applied* row.
    """
    attempt, run = LlmAttempt.__table__.c, LlmRun.__table__.c
    return (
        attempt.enriched_at.is_(None),
        attempt.run_id.in_(select(run.run_id).where(run.project == project)),
        or_(
            attempt.generation_id.is_not(None),
            and_(
                attempt.generation_id.is_(None),
                attempt.generation_id_header.is_not(None),
                or_(attempt.http_status.is_(None), attempt.http_status == text("200")),
            ),
        ),
        attempt.llm_server == llm_server,
    )


def newest_pending(llm_server: str, *, project: str) -> Select:
    """
    The generation id of the **newest** pending attempt: the sweep's control of
    last resort (#436's review round 4, C1). When a pass's first rows fail with
    nothing answered yet, the sweep cannot tell a block of failing rows from an
    outage by asking the rows behind them, because a block old enough to come
    first — rows written under a since-rotated key — can fill the whole pass.
    The newest pending row was written after any such block, and is most often
    inside the endpoint's lag, whose 404 is an answer. No floor: the control is
    a fetch and writes nothing, so how recently the row was asked is no reason
    to pass it over.

    The rule and the id are :func:`pending_enrichment`'s (#467), so the
    control can be any row the working set can hold, a header-only one
    included, asked by the id that row would be asked by.

    **A trade, taken with #467's brief and covering a header-only 200 since
    #520:** if a header id were answered in some shape other than the exact
    *Generation <id> not found* 404 or a record whose ``data.id`` is that id,
    a pass that needed a header-only control would stop, reporting an
    outage. That fails loud — it defers and stamps
    nothing — and two observations bound it: on #23 §7's evidence the body
    and header ids agreed on all 7 attempts carrying both
    (``reads.IdAgreement``), so a header id has the body id's format; and an
    unknown well-formed id, read live on 2026-12-01, answered exactly
    *Generation <id> not found*, only a malformed one drawing a 400. If
    that newest row is a header-only one answered abnormally, it is the wedge
    ``ai_common.call_log.sweep``'s module docstring names: every sweep that meets a head
    pair of failures stops until a newer row is written, which any run does.
    """
    attempt = LlmAttempt.__table__.c
    return (
        select(_fetchable_id())
        .where(*_awaiting_enrichment(llm_server, project))
        .order_by(attempt.started_at.desc())
        .limit(1)
    )


def pending_enrichment(llm_server: str, *, project: str, limit: int) -> Select:
    """
    The sweep's working set: attempts with a generation id and no stamp, each
    by the id it is fetched by — the body's, or the header's on a row that got
    no response or a 200 (:func:`_awaiting_enrichment` says which rows: a
    header-only row with any other status stays out; #467, #520) — and each
    with ``past_bound`` — whether it is older than :data:`GIVE_UP_AGE`, the
    give-up bound, which is **unmeasured** (see the constant). Judged here, by
    the database's clock against ``started_at``, so the sweep decides from a
    column and never from its own clock. ``started_at`` is the socket host's
    clock; minutes of skew against a 24 h bound move nothing.

    The predicate **implies** ``ix_llm_attempt_pending_enrichment`` rather than
    matching it, once revision ``b7d3e1a5c942`` is applied (until then see the
    design doc's *Applied* row): the 60 s rate floor is in the query and deliberately not in the
    index. ``now() - interval`` is not immutable, so Postgres refuses it in an
    index predicate — and the index's job, keeping the working set proportional
    to pending rows, is unaffected by how often a pending row may be re-asked.
    A partial index is used whenever the query's ``WHERE`` implies the index's,
    which is why the weaker relation still does the work. This table only
    grows, since nothing is ever deleted (decision 19).

    **Ordered least recently looked at first** — never-looked rows ahead of
    all others, then by ``last_enrich_attempt_at``, then oldest first — so a
    sweep that hits its limit makes progress through the backlog rather than
    re-reading the same rows. Until #436's review round 2 it was oldest first
    alone, and then a row with a persistent condition of its own — a refusal
    about that generation, a timeout, a record the database refuses — came
    first in every pass and ended every pass, for good: a head-of-line block,
    one row stopping the sweep. Now every write a pass lands, a deferral
    included, moves the row behind every row looked at before it, so a row's
    own condition is met after the rows that were waiting longer. A row not
    yet looked at can still come first, and what keeps it — or a block of
    such rows — from holding up the rows behind it is the sweep's control,
    not this order; ``ai_common.call_log.sweep`` says what still ends a pass. A row
    whose own write the database refuses lands a deferral in its place
    (``enrich_attempts`` sets it aside), so the order reaches that row too.
    ``NULLS FIRST`` is spelled, because Postgres sorts nulls last ascending and
    would put never-looked rows behind every looked one.

    **The floor is spelled with ``text()``, and this is not the ``text()`` the
    departure-4 rule forbids.** That rule exists because ``onupdate`` is a
    property of the statement, so a literal ``UPDATE`` leaves ``updated_at``
    stale; this is a read, and no ``onupdate`` is in reach. The alternative,
    ``func.now() - timedelta(seconds=60)``, compiles to ``now() - %(now_1)s``,
    putting the constant in a bind parameter where a compiled-SQL literal cannot
    see it — so a 60 s → 60 h mutation would stay green (#24 §6d, measured).
    """
    attempt = LlmAttempt.__table__.c
    return (
        select(
            attempt.attempt_id,
            _fetchable_id(),
            (attempt.started_at < func.now() - text(f"interval '{GIVE_UP_AGE}'")).label(
                "past_bound"
            ),
        )
        .where(*_awaiting_enrichment(llm_server, project))
        .where(
            or_(
                attempt.last_enrich_attempt_at.is_(None),
                attempt.last_enrich_attempt_at < func.now() - text("interval '60 seconds'"),
            )
        )
        .order_by(attempt.last_enrich_attempt_at.asc().nulls_first(), attempt.started_at)
        .limit(limit)
    )
