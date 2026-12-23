"""
The repository the rest of the code talks to. Two flavours, one set of rules.

``AsyncCallLog`` serves the judge path and ``SyncCallLog`` the product path,
because an asyncpg connection is bound to the event loop that opened it and only
one of the two engines is ever built in a given process — save the socket
patch's accepted exception, a process sending through both ``httpx`` clients
(see :mod:`ai_common.call_log.engine`). The two classes are deliberately parallel and the
duplication is deliberate: the bodies differ only by ``await``, save two
stated differences. ``AsyncCallLog.read``'s ``off_loop`` shapes a read in a
worker thread and has no sync counterpart because there is no event
loop to keep it off (#443). And ``AsyncCallLog`` raises a cancellation that
was lost on its way out, where ``SyncCallLog`` lets a lost Ctrl-C stay lost
(below, #550). The alternatives — a shared base with a hook per
statement, or one class branching on a flag — both hide which path a reader is
on, in a layer whose whole purpose is that a failure on one path must not reach
the other.

**Nothing here raises an ``Exception``**, and an
interrupt is not swallowed (below). Design §Failure policy: a
logging failure must never fail a judged call, and must never be silent. Every
write method returns whether the write landed, counts itself in
:data:`~ai_common.call_log.repos.ledger.LEDGER`, and logs the first failure of each kind. A
caller that wants to know can read the return value; a caller that does not may
ignore it, which is the common case and the reason the return type is a plain
``bool``.

**What the log is read for is not here** (#587). :meth:`AsyncCallLog.read` and
:meth:`SyncCallLog.read` run a caller's statements under this module's rules,
and the caller brings the statements and the shaping. The analysis is such a
caller (:mod:`src.log_analysis`), and nothing here imports it: the log is to
serve other projects, and what one of them asks of its rows is its own.

A read returns its shaped result, or ``None`` when it
did not run, and counts itself in the same ledger **as a read**: a read
that ran through :meth:`~ai_common.call_log.repos.ledger.WriteLedger.record_read`, one that
failed through :meth:`~ai_common.call_log.repos.ledger.WriteLedger.record_read_failed`,
which warns of every failed read and says *read* (#546). So do the sweep's two
working-set reads, :meth:`pending_enrichment` and :meth:`newest_pending`. Until
#440 a failed read was booked as a failed write, and a process that only read
reported a write lost that was never attempted; a read now never moves a write
count, and the run's line reports the two apart. A read skipped because the
log is disabled books nothing.

**A ``BaseException`` that lands in a statement is counted, once, and
propagates** (#526; where that stops holding is below). A cancellation
or a Ctrl-C is not an ``Exception``, so until then it passed every net here and
was counted nowhere, and the report said no read or write had been attempted.
One that reaches a net is re-raised exactly as it arrived — a bare ``raise``,
no ``uncancel()`` — because swallowing a cancellation is worse than losing the row or the read, and
an outer ``asyncio.timeout`` turns it back into a ``TimeoutError`` only if it
arrives as it left. **Where it is counted
depends on the statement**, so that nothing is counted twice: every read and
every sweep pass here; a single-row write not here but by its caller, since
:meth:`_write` still catches ``Exception`` only. The attempt row, and the run
row opened before it, are counted in :mod:`ai_common.call_log.capture.socket_patch`; the
run's finish at the seam, :mod:`ai_common.call_log.run`; the call row, and the run
row the recorder opens before it, in :mod:`ai_common.call_log.capture.recorder` (#393).
Counting in :meth:`_write` was rejected (Bertan, 2026-12-15): it would count every
interrupted attempt twice unless the socket's handlers went, and every test
that fakes at this module's boundary would bypass it. The price is that a
new caller of a write has to remember its own count.

**A cancellation that was lost on its way out is raised again, in
``AsyncCallLog`` only** (#550). If the cleanup a cancel sets off raises, the
cleanup's exception replaces it, and over ``asyncpg`` SQLAlchemy does that in
two places: the pool's pre-ping, after which it reconnects and **the method
would return success**, and a read's closing ``ROLLBACK``. ``asyncio.timeout``
cancels once, so the deadline was spent and the judged call ran on without one,
and a database that could not be reached was enough to cause it. Every method
of the class therefore reads ``cancelling()`` on entry and raises
``CancelledError`` if it has grown (:func:`_raising_a_swallowed_cancel`). The
count also grows for a cancel that is only pending, asked for from synchronous
code, so that one is let arrive at an ``await`` first and is delivered once. One
asked for after the check, while the method counts its outcome, is not raised by
the method: it arrives at the caller's next ``await``. The
books are those of a cancel that was not lost: one failed read; one failed
pass, never tried again, and said as *may have landed* if it is noticed only
after every write of the first try executed; nothing for a single-row write,
which its caller counts.

**What that does not do.** The deadline's error arrives late rather than never.
The wait inside the log's own database operation is not shortened, and a cancel
request the server never answers still blocks. The two places were found
2026-12-23 (SQLAlchemy 2.1.10, asyncpg 0.32.0, Python 3.13), with fake
connections and a toy server on loopback, not against Postgres or the Supabase
pooler, and there is no figure for how often it happens.

**The nets cover the statements, not the bookkeeping around them, so a Ctrl-C
can still be miscounted** (#550). Measured by raising one at every line of the
sync paths:

- **Lost, no other fault needed:** after the outcome of a pass or a read is
  known and before it is in the ledger, or between a pass's two tries. It is
  then counted nowhere, landed or not, or a pass only in part. The interrupt
  propagates. The window is a few lines, and the log writes that stood in it
  are out of it (:func:`_commit_failed`, :func:`_landed`,
  :meth:`~AsyncCallLog.enrich_attempts`' retry), save the warnings of a pass's
  own refused rows, which can cost the refusals not yet counted. Also lost:
  one after a model call has ended and before the recorder has its row, while
  the row is built (#393). The call was made and has no row.
- **Counted twice:** while :meth:`_write` is counting its row's outcome. The
  row is in the ledger already, and its caller, which cannot see that, counts
  the interrupt as a second write.
- **Lost, and swallowed, on the sync path:** wherever SQLAlchemy then sends a
  ``ROLLBACK``, or closes a connection, and that itself raises. Its
  ``Exception`` replaces the interrupt before any net here sees it, so it is
  handled as the ordinary failure it looks like. That is between two
  statements, and **inside an** ``execute`` **too**, while SQLAlchemy compiles
  the statement, which is before its own error handling starts. A sweep pass is
  then tried again, and **in the retry, where the rollback is a savepoint's, a
  healthy row can be set aside as refused** (both reproduced 2026-12-23, real
  ``SyncCallLog`` over real SQLAlchemy and a wrapped ``sqlite3`` connection).
  An interrupt while the driver runs a statement or a commit is not affected:
  SQLAlchemy invalidates the connection and sends no ``ROLLBACK``.
  **Accepted as it is** (Bertan, 2026-12-23): it takes a Ctrl-C there and a
  failing ``ROLLBACK`` at once, and the remedy is to press Ctrl-C again.

A cancellation does none of the first two, because it arrives at an ``await``
and there is none there. Under ``asyncio.run`` the first Ctrl-C is a
cancellation too, and only a second one is raised where it lands.

**The transaction shape is not uniform, and the difference was measured.**
2026-08-26, against the live instance, writing **the real 23-column
``llm_call`` row** rather than a ``SELECT 1`` — 20 samples, median:

| connection already open, no checkout      |  46.8 ms |
| checkout + insert, ``pool_pre_ping=False``|  47.7 ms |
| checkout + insert, ``pool_pre_ping=True`` |  91.1 ms |

So a single-row write runs in ``AUTOCOMMIT``: SQLAlchemy otherwise opens an
implicit transaction and spends three round trips delivering one statement —
141 ms against 48 ms, measured the same day. What does get a transaction is the
enrichment sweep, which writes many rows and wants all or none of them.

Two things in that table are worth carrying forward. **The row shape costs
nothing**: a 23-column insert with JSONB and a NUMERIC takes the same 47 ms as
``SELECT 1``, so this is round trips and not payload, and no amount of trimming
what is stored will make it faster. **The checkout itself costs nothing either
— ``pool_pre_ping`` is the whole of it**, at 43.4 ms per write, about 6.5
seconds over a 150-call run. That is a quarter of the 23 seconds estimated from
the earlier ``SELECT 1`` figure, and it is the number open item 7 should be
decided on.

**There is no method that writes a call together with its attempts**, though the
latency argument would favour one. It is not possible under this design and that
is worth stating so nobody adds it: the socket writes an attempt while the
request is in flight, and the wrapper writes the call only after it returns,
because the row needs the status and the duration. The rows are never in hand at
the same moment — which is also why ``llm_attempt.call_id`` carries no foreign
key (departure 3).
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from functools import partial
from collections.abc import (
    AsyncIterator, Awaitable, Callable, Mapping, Sequence,
)
from contextlib import asynccontextmanager
from typing import Any, TypeVar

from sqlalchemy import Executable

from ai_common.call_log import engine as engine_module
from ai_common.call_log.counting import count_guarded
from ai_common.call_log.models import LlmAttempt, LlmCall, LlmRun
from ai_common.call_log.repos import statements
from ai_common.call_log.repos.ledger import LEDGER

logger = logging.getLogger(__name__)

# Passed to `Connection.execution_options`. Named rather than inlined at four
# call sites, so the two flavours cannot drift apart on the one option that
# decides how many round trips a row costs.
AUTOCOMMIT = {"isolation_level": "AUTOCOMMIT"}
# For :meth:`AsyncCallLog.read`. A read may run several statements, as the
# analysis's true cost does. Under the default READ COMMITTED each takes its
# own snapshot, so rows landing between them would make its two levels disagree
# by construction. One snapshot for every statement of a read.
ONE_SNAPSHOT = {"isolation_level": "REPEATABLE READ"}

T = TypeVar("T")


@asynccontextmanager
async def _raising_a_swallowed_cancel(
    since: int | None = None,
) -> AsyncIterator[Callable[[], Awaitable[None]]]:
    """
    Raise ``CancelledError`` out of the block if the running task was cancelled
    while it ran and the cancel did not come out of it (#550).

    A cancel is an exception raised at an ``await``. If the cleanup it sets off
    raises too, the cleanup's exception replaces it. SQLAlchemy does that in two
    places here, both over ``asyncpg``:

    - **The pool's pre-ping**, which rolls back in a ``finally``. When that
      ``ROLLBACK`` raises, the pool takes the connection for dead, opens another
      and carries on, so **nothing raises at all** and the method would return
      success. This is why the block is checked when it ends normally.
    - **A read's connection close**, whose ``ROLLBACK`` raising replaces the
      cancel with an ordinary ``Exception``. This is why it is checked when an
      ``Exception`` leaves it. ``__context__`` is not walked for one: the first
      case leaves no exception, and an ordinary failure raised in a handler of
      an *earlier* cancel carries that one in its chain.

    ``asyncio.timeout`` and ``wait_for`` cancel **once**, so a swallowed cancel
    spent the deadline and the judged call ran on without one.

    **A count that grew does not say the cancel was lost.** ``task.cancel()``
    grows it when the cancel is *asked for*. Asked for from synchronous code
    with no ``await`` left, as ``asyncio.run``'s SIGINT handler can, it is still
    pending when the check is made: raising by hand then leaves it to arrive a
    second time, in the caller's cleanup. So the check first gives it an
    ``await`` to arrive at, ``asyncio.sleep(0)``, and raises by hand only if
    nothing came. That ``sleep`` runs only when the count has grown. Every
    method has such a place, after the ``await`` that closes its connection,
    and a read that shapes on the loop a longer one, its shaping.

    **Compared with the count on entry, not with zero.** ``since`` is that count
    where the method read it before this block, as a sweep pass does for its
    two tries: a cancel asked for between them arrived during the method. Left
    ``None``, it is read here. A cancel requested before the method does not
    count: the recorder writes a cancelled call's row
    from inside its handler, and that row must be written. ``uncancel()`` is
    never called, so an outer timeout still turns the raise into its
    ``TimeoutError``.

    A ``BaseException`` that comes out of the block is left as it arrived
    (#526). A cancel raised by hand is bare of any message the lost one carried.

    Yields the same check, to be made **right after a checkout**, where it stops
    a statement being sent for a cancel the pre-ping has already lost. It does
    not replace the two made here.
    """
    task = asyncio.current_task()
    on_entry = task.cancelling() if since is None else since

    async def raise_if_swallowed() -> None:
        if task.cancelling() > on_entry:
            await asyncio.sleep(0)      # a cancel still pending arrives here
            raise asyncio.CancelledError

    try:
        yield raise_if_swallowed
    except Exception:
        await raise_if_swallowed()
        raise
    await raise_if_swallowed()


def _sweep_failed(exc: BaseException) -> None:
    """
    A write of a sweep pass that did not land, or a pass whose commit was not
    confirmed (:func:`_commit_failed`, #465), counted and, first of its kind,
    said — by its type only, as :func:`_first_try_failed` is: a sweep write
    binds the whole generation record (#436's review round 6, C10), and the
    message :func:`~ai_common.call_log.engine.redact` leaves can still quote a bound
    value, for the reasons that function gives. It is said once per process,
    so at every entry point's exit while a set-aside row is pending.
    """
    LEDGER.record_failed(
        exc, what="enrichment sweep", where=engine_module.safe_target(),
        withhold_message=True,
    )


def _first_try_failed(kind: type[Exception]) -> None:
    """
    A pass's first transaction failed and is about to be tried again. Said,
    and **not counted**: the ledger counts writes that did not land, and
    whether these did is the retry's to settle (#436's review round 3, C9).
    Counted here, a pass the retry committed whole read *failed* in the exit
    report and failed the standalone command, with nothing lost. Said from
    inside the retry's net, so that a Ctrl-C during this log write is counted
    as the lost pass it makes (#526).

    **The exception's type only, never its text** (#436's review round 4,
    C10): a driver's message carried the statement's bound parameters, and a
    sweep write's include the whole generation record and its
    ``workspace_id``. This line is logged on every pass whose first
    transaction failed before its commit, as :func:`_commit_failed`'s is on
    every one that failed at it, not once per kind like the ledger's for a
    write. Since #464 :func:`~ai_common.call_log.engine.redact` would withhold the
    parameters and the server's ``CONTEXT:`` here too, but not a value the main
    error line quotes, so the type alone stays.
    """
    logger.warning(
        "Enrichment sweep: a pass's transaction failed (%s); trying it once more, "
        "a savepoint per write.", kind.__name__,
    )


def _commit_failed(exc: BaseException) -> None:
    """
    A pass's commit failed, after every write of it executed (#465). Said, and
    counted as one failure through :func:`_sweep_failed`, **not tried again**:
    a commit can fail at the client after the server applied it — the
    acknowledgement lost on the wire — and a retry then ran every write a
    second time, each deferral adding a look that never happened to
    ``enrich_attempts``. Said apart from the ledger's line because that line
    cannot tell a reader that the pass may have landed. By the exception's
    type only, for :func:`_first_try_failed`'s reason. The caller marks the
    pass ``unconfirmed``, so the sweep's ``Stopped:`` line says it too (#511).

    **A ``COMMIT`` the server itself refused is taken the same way** (#511).
    An error the server returns in answer to the ``COMMIT`` can prove that
    nothing applied, and then a retry would have been safe. It is still said
    as *may have landed*, counted as one failure and not retried, so the pass
    stops and its rows stay pending. Reading the SQLSTATE to tell the two
    apart was not taken:

    - the case is practically unreachable here: the sweep runs at the default
      isolation level and the call log has no deferred constraints (read from
      the code, not measured);
    - nothing under ``src/`` classifies an exception by SQLSTATE today;
    - an error that carries a SQLSTATE can still leave a commit's outcome
      unknown, such as a class-08 connection exception, or ``57P01``
      admin_shutdown arriving in answer to the ``COMMIT``. **This last point
      is reasoning and has not been measured.**

    The retry's own commit can fail too, and that is counted by
    :func:`_sweep_failed` alone, without this line or the mark: there the
    failure may as well be any write of the second transaction, and telling
    the commit apart would need ``all_executed`` a second time for a pass
    already reported lost either way (#465 put it out of scope, and #511 kept
    it so). **What that gives up:** such a pass may have landed, and its
    ``Stopped:`` line does not say so. It says the pass failed on both tries,
    which claims no rollback, and so a pass that did roll back is not called
    one either.

    Counted in a ``finally``, so that a Ctrl-C during the log write does not
    leave the failure it announces uncounted (#526).
    """
    try:
        logger.warning(
            "Enrichment sweep: a pass's commit failed (%s); it may have landed, and "
            "it is counted as failed and not tried again.", type(exc).__name__,
        )
    finally:
        _sweep_failed(exc)


def _read_interrupted(interrupt: BaseException, *, what: str) -> None:
    """
    A read a ``BaseException`` cut short, counted as one failed read (#526).
    The caller re-raises it. Guarded, so that a counting that fails is logged
    and the interrupt still propagates.
    """
    count_guarded(
        lambda: LEDGER.record_read_failed(
            interrupt, what=what, where=engine_module.safe_target()
        ),
        interrupt, lost="a read",
    )


def _pass_interrupted(interrupt: BaseException, *, at_commit: bool) -> None:
    """
    A sweep pass a ``BaseException`` cut short, counted as **one** failed write
    (#526), which the caller re-raises and never retries. ``at_commit`` is the
    first try's ``all_executed``: the server may have applied a commit whose
    wait was interrupted, so it is #465's case and said as it
    (:func:`_commit_failed`). Interrupted earlier, or anywhere in the retry, it
    is a lost pass like any other (:func:`_sweep_failed`). An interrupted first
    try does not say *trying it once more*, because nothing is tried again.
    Guarded, as :func:`_read_interrupted` is.
    """
    book = _commit_failed if at_commit else _sweep_failed
    count_guarded(lambda: book(interrupt), interrupt, lost="an enrichment sweep pass")


def _landed(
    writes: Sequence[statements.EnrichmentWrite],
    refused: Mapping[uuid.UUID, Exception] | None = None,
) -> statements.EnrichmentLanded:
    """
    A committed pass, counted only now that it committed: each write that
    landed as written, and each set-aside row as the refused write it was —
    a failure — and the deferral that replaced it — written. Two statements,
    so two in ``attempted``, and ``written + failed == attempted`` holds.
    The landed writes first, because counting a refusal also logs it, and a
    Ctrl-C there reported a pass that committed as nothing written (#526).
    """
    refused = refused or {}
    for _ in writes:
        LEDGER.record_written()
    for exc in refused.values():
        _sweep_failed(exc)
    return statements.EnrichmentLanded(len(writes), frozenset(refused))


class AsyncCallLog:
    """
    The judge path's repository. Every method is a coroutine, and none raise an
    ``Exception``. A ``BaseException`` propagates from all of them (module docstring, #526), and
    a task cancelled while one runs gets ``CancelledError`` from it even where
    SQLAlchemy's cleanup had replaced the cancel (#550).
    """

    async def record_run(self, run: LlmRun) -> bool:
        """Open a run, or notice it is already open. Idempotent by ON CONFLICT."""
        return await self._write(statements.insert_run, run, what="run")

    async def finish_run(
        self,
        run_id: uuid.UUID,
        finished_at: datetime,
        *,
        seam_matched: int | None,
        seam_unmatched: int | None,
    ) -> bool:
        return await self._write(
            partial(
                statements.finish_run,
                seam_matched=seam_matched,
                seam_unmatched=seam_unmatched,
            ),
            run_id,
            finished_at,
            what="run.finished_at",
        )

    async def record_call(self, call: LlmCall) -> bool:
        return await self._write(statements.insert_call, call, what="call")

    async def record_attempt(self, attempt: LlmAttempt) -> bool:
        return await self._write(statements.insert_attempt, attempt, what="attempt")

    async def pending_enrichment(
        self, llm_server: str, *, limit: int
    ) -> list[tuple[uuid.UUID, str, bool]]:
        """
        The sweep's working set: ``(attempt_id, generation_id, past_bound)``,
        where ``generation_id`` is the id the row is fetched by — its body id,
        or its header id on a row that got no response or a 200 (#467, #520).
        Returns an
        empty list on failure, like a write.

        An empty list is also the correct answer when there is nothing pending,
        and the two are not distinguished — a sweep that cannot reach the
        database has nothing to do either way, and the ledger records the miss
        as a failed read (#440), which the standalone command's exit code reads.
        An interrupted read is counted the same and propagates (#526).
        """
        if not engine_module.is_enabled():
            return []
        try:
            async with _raising_a_swallowed_cancel() as raise_if_swallowed:
                statement = statements.pending_enrichment(
                    llm_server, project=engine_module.registered().project, limit=limit
                )
                async with engine_module.get_async_engine().connect() as conn:
                    await raise_if_swallowed()
                    result = await conn.execute(statement)
                    rows = [tuple(row) for row in result.all()]
        except Exception as exc:
            LEDGER.record_read_failed(
                exc, what="pending enrichment", where=engine_module.safe_target()
            )
            return []
        except BaseException as interrupt:
            _read_interrupted(interrupt, what="pending enrichment")
            raise
        LEDGER.record_read()
        return rows

    async def newest_pending(self, llm_server: str) -> str | None:
        """
        The newest pending attempt's generation id
        (:func:`~ai_common.call_log.repos.statements.newest_pending`), or ``None`` when
        there is none or the read failed, which the ledger counts as a read.
        An interrupted read is counted the same and propagates (#526).
        """
        if not engine_module.is_enabled():
            return None
        try:
            async with _raising_a_swallowed_cancel() as raise_if_swallowed:
                statement = statements.newest_pending(
                    llm_server, project=engine_module.registered().project
                )
                async with engine_module.get_async_engine().connect() as conn:
                    await raise_if_swallowed()
                    newest = (await conn.execute(statement)).scalar()
        except Exception as exc:
            LEDGER.record_read_failed(
                exc, what="newest pending", where=engine_module.safe_target()
            )
            return None
        except BaseException as interrupt:
            _read_interrupted(interrupt, what="newest pending")
            raise
        LEDGER.record_read()
        return newest

    async def enrich_attempts(
        self, writes: Sequence[statements.EnrichmentWrite]
    ) -> statements.EnrichmentLanded:
        """
        Write one sweep pass **in one transaction**, and say what landed: all
        of the writes, or none.

        The one place a transaction earns its extra round trips, and the one
        place the repositories leave ``AUTOCOMMIT`` (#23): this is the only
        multi-row write in the log, and a pass that half-lands leaves rows
        stamped ``enriched_at`` whose siblings' findings were rolled back —
        which trap 4 makes permanent, since a stamped row is never swept again.
        That permanence has one exception, though no stamped row is swept
        again: an ``UNREACHABLE`` stamp that an answer replaces, from an
        overlapping sweep that selected the row before the stamp committed
        (``statements._answerable``, #463).

        Each write is a stamp or a deferral
        (:func:`~ai_common.call_log.repos.statements.enrichment_write`), **built inside the
        transaction**, so a write the builder refuses fails the transaction and
        is counted, for :meth:`_write`'s reason. The count is of writes
        executed, not rows changed: a write to a row another sweep stamped
        first matches nothing, on purpose (``statements._unstamped``), except
        an answer written over an ``UNREACHABLE``, which replaces it
        (``statements._answerable``, #463).

        **A transaction that failed before its commit is tried once more, with
        each write in a savepoint** (#436's review round 2, F4). A write the
        database or the builder refuses there is rolled back to its savepoint
        and **set aside**:
        its row is written a deferral instead — the look, and no stamp — and
        the rest of the pass commits. Before this, one row the database could
        not take (a record holding ``\\u0000``, which JSONB refuses, is the one
        known shape) rolled back every pass it was in, for good, since nothing
        about it changed. Still one transaction and still all or nothing: the
        second transaction commits every write, a set-aside one as its
        deferral, or none. A deferral binds only the row's id, so when the
        database refuses even that, the fault is not the row's — a dropped
        connection, a database down — and the pass is lost: ``written`` 0, which
        the sweep reads as *stop*. The savepoints cost two round trips a write,
        paid only after a failure. A set-aside row's refusal is counted in the
        ledger once its pass has committed, and a retry that loses the pass is
        one failure; the first transaction's failure is logged and not
        counted, because the retry decides whether anything was lost (#436's
        review round 3, C9).

        **A failure at the commit, once every write has executed, is not tried
        again** (#465). A commit can fail at the client after the server
        applied it — its acknowledgement lost on the wire — and a retry then
        ran every write a second time: each stamp matched nothing
        (``statements._unstamped``), but each deferral incremented
        ``enrich_attempts`` again, so a row looked at once read 2, a record
        that cannot be rebuilt after the fact (#23). Not retrying costs F4
        nothing: the one known shape it exists for, a ``\\u0000`` JSONB
        refuses, fails at the execute, never at the commit. The pass is said,
        counted as **one failure** with nothing written, and reported lost —
        ``written`` 0 and marked ``unconfirmed`` (#511), *stop* — **whether or
        not it landed**, and that is the trade, taken on purpose: when the
        commit did apply, the ledger reports a failure for a pass that landed,
        because an outcome nobody can confirm must not read clean. When it
        truly failed nothing was stamped, and its rows are left pending for a
        later sweep, unless an overlapping one stamped them first (#463). A
        lost acknowledgement on the retry's commit is already one failure with
        ``written`` 0, and there is no third try; it is not marked
        ``unconfirmed`` (:func:`_commit_failed`).

        **The other half of that trade** (#511): a ``COMMIT`` the server itself
        refused is taken the same way. It is reported as *may have landed*,
        counted as one failure and not retried, so the pass stops and its rows
        stay pending, though the refusal may have proved that nothing applied.
        Routing on SQLSTATE was not taken: the case is practically unreachable
        here (default isolation level, no deferred constraints; read from the
        code, not measured), nothing under ``src/`` classifies an exception by
        SQLSTATE, and an error that carries one can still leave the outcome
        unknown (class 08, or ``57P01`` in answer to the ``COMMIT``; reasoned,
        **not measured**).

        **A pass interrupted in either transaction is one failure too, and
        propagates** (#526): never retried. At the first try's commit it is
        counted as the failed commit above is; anywhere else as a lost pass.
        The per-write net of the second transaction does not take it for a
        refused row, because that net catches ``Exception`` only. The line saying that the pass is tried again is logged inside the
        second net, so an interrupt there is counted as well. A cancel that a
        transaction lost is raised and counted the same way (#550), and the
        module docstring says where an interrupt still is not.
        """
        if not engine_module.is_enabled() or not writes:
            return statements.EnrichmentLanded(0)
        # Read once for both tries (:func:`_raising_a_swallowed_cancel`).
        on_entry = asyncio.current_task().cancelling()
        all_executed = False
        try:
            async with _raising_a_swallowed_cancel(since=on_entry) as raise_if_swallowed:
                async with engine_module.get_async_engine().begin() as conn:
                    await raise_if_swallowed()
                    for write in writes:
                        await conn.execute(statements.enrichment_write(write))
                    all_executed = True
        except Exception as exc:
            if all_executed:
                _commit_failed(exc)
                return statements.EnrichmentLanded(0, unconfirmed=True)
            first_failure = type(exc)
        except BaseException as interrupt:
            _pass_interrupted(interrupt, at_commit=all_executed)
            raise
        else:
            return _landed(writes)

        refused: dict[uuid.UUID, Exception] = {}
        try:
            _first_try_failed(first_failure)
            async with _raising_a_swallowed_cancel(since=on_entry) as raise_if_swallowed:
                async with engine_module.get_async_engine().begin() as conn:
                    await raise_if_swallowed()
                    for write in writes:
                        try:
                            async with conn.begin_nested():
                                await conn.execute(statements.enrichment_write(write))
                        except Exception as exc:
                            if write.outcome is None:
                                raise
                            async with conn.begin_nested():
                                await conn.execute(statements.defer_enrichment(write.attempt_id))
                            refused[write.attempt_id] = exc
        except Exception as exc:
            _sweep_failed(exc)
            return statements.EnrichmentLanded(0)
        except BaseException as interrupt:
            _pass_interrupted(interrupt, at_commit=False)
            raise
        return _landed(writes, refused)

    async def read(
        self,
        build: Callable[[], Sequence[Executable]],
        shape: Callable[..., T],
        *,
        what: str,
        off_loop: bool = False,
    ) -> T | None:
        """
        Run each statement in order on one connection, then shape the row sets.

        For a caller that reads the log, which is why it is public (#587).
        **A failed read returns ``None``**, unlike :meth:`pending_enrichment`'s
        empty list. An empty working set is harmless when it is wrong, but an
        empty result can be read as a clean bill of health, and a read that did
        not run must not be able to issue one (#7 §7). ``what`` names the read
        in the warning of its failure.

        ``off_loop`` shapes in a worker thread, for a shaping that blocks
        (#443). The pin read's is the one that does
        (:meth:`src.log_analysis.queries.AsyncLogAnalysis.pin_read`).

        Built inside the ``try`` for :meth:`_write`'s reason. The shaping is
        inside it too: a row the shaping cannot read costs the read, counted,
        and never the caller. An interrupt inside the ``try``, the shaping
        included, costs the read, counted, and propagates (#526). Every
        statement runs in one ``REPEATABLE READ``
        snapshot (``ONE_SNAPSHOT``), and the transaction is rolled back on
        close, which is all a read needs.
        """
        if not engine_module.is_enabled():
            return None
        try:
            async with _raising_a_swallowed_cancel() as raise_if_swallowed:
                row_sets = []
                async with engine_module.get_async_engine().connect() as conn:
                    await raise_if_swallowed()
                    await conn.execution_options(**ONE_SNAPSHOT)
                    for statement in build():
                        result = await conn.execute(statement)
                        row_sets.append([tuple(row) for row in result.all()])
                shaped = (
                    await asyncio.to_thread(shape, *row_sets) if off_loop else shape(*row_sets)
                )
        except Exception as exc:
            LEDGER.record_read_failed(exc, what=what, where=engine_module.safe_target())
            return None
        except BaseException as interrupt:
            _read_interrupted(interrupt, what=what)
            raise
        LEDGER.record_read()
        return shaped

    async def _write(self, build: Callable[..., Executable], *args: Any, what: str) -> bool:
        """
        One statement, one round trip, no ``Exception`` raised. A
        ``BaseException`` propagates **uncounted here**: its caller counts it
        (module docstring, #526).

        **The statement is built inside the ``try``**, which is why this takes a
        builder and its arguments rather than a finished statement. The builders
        refuse a missing primary key by raising, and a caller's bug must cost
        the row it was writing rather than the judged run around it — with the
        construction outside, the very exception the failure policy exists to
        absorb was the one exception that escaped it. Found by the test that
        asserts a bug is a counted miss.
        """
        if not engine_module.is_enabled():
            return False
        try:
            async with _raising_a_swallowed_cancel() as raise_if_swallowed:
                statement = build(*args)
                async with engine_module.get_async_engine().connect() as conn:
                    await raise_if_swallowed()
                    await conn.execution_options(**AUTOCOMMIT)
                    await conn.execute(statement)
        except Exception as exc:
            LEDGER.record_failed(exc, what=what, where=engine_module.safe_target())
            return False
        LEDGER.record_written()
        return True


class SyncCallLog:
    """
    The product path's repository, on psycopg.

    Parallel to :class:`AsyncCallLog` line for line, with two differences. Only
    the async ``read`` has ``off_loop`` and the ``asyncio.to_thread`` it
    selects (#443). And nothing here looks for an interrupt that SQLAlchemy's
    cleanup replaced, as the async class does for a cancel (#550): nothing
    cancels a sync call, and the Ctrl-C this loses is accepted. See this
    module's docstring for both, and for why the two are written out twice
    rather than shared.
    """

    def record_run(self, run: LlmRun) -> bool:
        return self._write(statements.insert_run, run, what="run")

    def finish_run(
        self,
        run_id: uuid.UUID,
        finished_at: datetime,
        *,
        seam_matched: int | None,
        seam_unmatched: int | None,
    ) -> bool:
        return self._write(
            partial(
                statements.finish_run,
                seam_matched=seam_matched,
                seam_unmatched=seam_unmatched,
            ),
            run_id,
            finished_at,
            what="run.finished_at",
        )

    def record_call(self, call: LlmCall) -> bool:
        return self._write(statements.insert_call, call, what="call")

    def record_attempt(self, attempt: LlmAttempt) -> bool:
        return self._write(statements.insert_attempt, attempt, what="attempt")

    def pending_enrichment(
        self, llm_server: str, *, limit: int
    ) -> list[tuple[uuid.UUID, str, bool]]:
        if not engine_module.is_enabled():
            return []
        try:
            statement = statements.pending_enrichment(
                llm_server, project=engine_module.registered().project, limit=limit
            )
            with engine_module.get_sync_engine().connect() as conn:
                rows = [tuple(row) for row in conn.execute(statement).all()]
        except Exception as exc:
            LEDGER.record_read_failed(
                exc, what="pending enrichment", where=engine_module.safe_target()
            )
            return []
        except BaseException as interrupt:
            _read_interrupted(interrupt, what="pending enrichment")
            raise
        LEDGER.record_read()
        return rows

    def newest_pending(self, llm_server: str) -> str | None:
        """See :meth:`AsyncCallLog.newest_pending`."""
        if not engine_module.is_enabled():
            return None
        try:
            statement = statements.newest_pending(
                llm_server, project=engine_module.registered().project
            )
            with engine_module.get_sync_engine().connect() as conn:
                newest = conn.execute(statement).scalar()
        except Exception as exc:
            LEDGER.record_read_failed(
                exc, what="newest pending", where=engine_module.safe_target()
            )
            return None
        except BaseException as interrupt:
            _read_interrupted(interrupt, what="newest pending")
            raise
        LEDGER.record_read()
        return newest

    def enrich_attempts(
        self, writes: Sequence[statements.EnrichmentWrite]
    ) -> statements.EnrichmentLanded:
        """
        See :meth:`AsyncCallLog.enrich_attempts`: one transaction, all or
        none, and once more with savepoints after a failure before the commit,
        never after one at it (#465).

        That holds for a ``COMMIT`` the server itself refused too (#511): it is
        reported as *may have landed*, counted as one failure and not retried,
        so the pass stops and its rows stay pending, though the refusal may
        have proved that nothing applied. Routing on SQLSTATE was not taken:
        the case is practically unreachable here (default isolation level, no
        deferred constraints; read from the code, not measured), nothing under
        ``src/`` classifies an exception by SQLSTATE, and an error that carries
        one can still leave the outcome unknown (class 08, or ``57P01`` in
        answer to the ``COMMIT``; reasoned, **not measured**).
        """
        if not engine_module.is_enabled() or not writes:
            return statements.EnrichmentLanded(0)
        all_executed = False
        try:
            with engine_module.get_sync_engine().begin() as conn:
                for write in writes:
                    conn.execute(statements.enrichment_write(write))
                all_executed = True
        except Exception as exc:
            if all_executed:
                _commit_failed(exc)
                return statements.EnrichmentLanded(0, unconfirmed=True)
            first_failure = type(exc)
        except BaseException as interrupt:
            _pass_interrupted(interrupt, at_commit=all_executed)
            raise
        else:
            return _landed(writes)

        refused: dict[uuid.UUID, Exception] = {}
        try:
            _first_try_failed(first_failure)
            with engine_module.get_sync_engine().begin() as conn:
                for write in writes:
                    try:
                        with conn.begin_nested():
                            conn.execute(statements.enrichment_write(write))
                    except Exception as exc:
                        if write.outcome is None:
                            raise
                        with conn.begin_nested():
                            conn.execute(statements.defer_enrichment(write.attempt_id))
                        refused[write.attempt_id] = exc
        except Exception as exc:
            _sweep_failed(exc)
            return statements.EnrichmentLanded(0)
        except BaseException as interrupt:
            _pass_interrupted(interrupt, at_commit=False)
            raise
        return _landed(writes, refused)

    def read(
        self,
        build: Callable[[], Sequence[Executable]],
        shape: Callable[..., T],
        *,
        what: str,
    ) -> T | None:
        """
        See :meth:`AsyncCallLog.read`, less its ``off_loop``: there is no
        event loop here to keep a blocking shaping off, so every read shapes
        in place (#443).
        """
        if not engine_module.is_enabled():
            return None
        try:
            row_sets = []
            with engine_module.get_sync_engine().connect() as conn:
                conn.execution_options(**ONE_SNAPSHOT)
                for statement in build():
                    row_sets.append([tuple(row) for row in conn.execute(statement).all()])
            shaped = shape(*row_sets)
        except Exception as exc:
            LEDGER.record_read_failed(exc, what=what, where=engine_module.safe_target())
            return None
        except BaseException as interrupt:
            _read_interrupted(interrupt, what=what)
            raise
        LEDGER.record_read()
        return shaped

    def _write(self, build: Callable[..., Executable], *args: Any, what: str) -> bool:
        """See :meth:`AsyncCallLog._write` for why this takes a builder."""
        if not engine_module.is_enabled():
            return False
        try:
            statement = build(*args)
            with engine_module.get_sync_engine().connect() as conn:
                conn.execution_options(**AUTOCOMMIT)
                conn.execute(statement)
        except Exception as exc:
            LEDGER.record_failed(exc, what=what, where=engine_module.safe_target())
            return False
        LEDGER.record_written()
        return True
