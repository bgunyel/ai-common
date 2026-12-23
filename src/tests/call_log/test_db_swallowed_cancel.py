"""
A cancellation that SQLAlchemy loses on its way out is still raised (#550).

**Real SQLAlchemy, its real asyncpg adapter and asyncpg's real ``Transaction``,
over a fake asyncpg connection.** The other fakes of this layer replace the
engine, so they cannot show this defect: it is made by what SQLAlchemy does
between the driver and the repository. Nothing here connects to anything.

Two real paths lose a cancel, and each is driven as it happens: a ``ROLLBACK``
that raises in the ``finally`` of the pool's pre-ping, which the pool takes for
a dead connection and reconnects past, and a ``ROLLBACK`` that raises while a
read's connection closes. ``swallow_at`` drives a third that is **made up**: a
driver that eats the cancel and returns normally. No such driver is known. It is
here because the check after the checkout catches every pre-ping swallow first,
so without it nothing would show that a cancel lost later is raised by a method
that ends normally.

A cancel that was only **asked for**, from synchronous code with no ``await``
left to arrive at, reaches the check as a method ends with no made-up driver.
It is not lost, and the tests of it are that it arrives once.

Expected values are literals.
"""
import asyncio
import logging
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import asyncpg
import pytest
from asyncpg.transaction import Transaction
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine

from ai_common.call_log import engine as engine_module
from ai_common.call_log.capture import recorder, socket_patch
from ai_common.call_log.capture.context import RUN, with_deadline
from ai_common.call_log.models import EnrichmentOutcome, LlmAttempt, LlmCall
from ai_common.call_log.repos import LEDGER, AsyncCallLog, reset_ledger
from ai_common.call_log.repos import statements

FAKE_URL = "postgresql://postgres.abcdefghijkl:hunter2@aws-0-eu-central-2.pooler.supabase.com:5432/postgres"

RUN_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
FIRST_ATTEMPT = uuid.UUID("33333333-3333-4333-8333-333333333333")
SECOND_ATTEMPT = uuid.UUID("44444444-4444-4444-8444-444444444444")
WHEN = datetime(2026, 8, 26, 12, 0, tzinfo=timezone.utc)

PASS = [
    statements.EnrichmentWrite(FIRST_ATTEMPT, EnrichmentOutcome.ABSENT),
    statements.EnrichmentWrite(SECOND_ATTEMPT, EnrichmentOutcome.ABSENT),
]

MAY_HAVE_LANDED = "it may have landed"
TRYING_AGAIN = "trying it once more"


def a_dead_connection() -> Exception:
    return asyncpg.exceptions.ConnectionDoesNotExistError(
        "connection was closed in the middle of operation"
    )


# --------------------------------------------------------------------------
# The fixture
# --------------------------------------------------------------------------


def a_script(
    *, cancel_at=None, cancel_nth=1, swallow_at=None, swallow_nth=1,
    fail=None, fail_nth=None, survives=(), once=(), eats_at=None, eats_nth=1,
):
    """
    What the fake driver does, by the word that reaches the wire.

    ``cancel_at`` cancels the repository's task while that word is waited for,
    on its ``cancel_nth`` occurrence; ``swallow_at`` does the same and then eats
    the cancel. ``eats_at`` eats, on its ``eats_nth`` occurrence, a cancel that
    somebody else asked for. ``fail`` maps a word to what it raises, from its ``fail_nth``
    occurrence on, and the connection is dead afterwards unless the word is in
    ``survives``. A word in ``once`` fails one time only.
    """
    return SimpleNamespace(
        wire=[], task=None,
        cancel_at=cancel_at, cancel_nth=cancel_nth,
        swallow_at=swallow_at, swallow_nth=swallow_nth,
        fail=dict(fail or {}), fail_nth=dict(fail_nth or {}), survives=set(survives),
        once=set(once), eats_at=eats_at, eats_nth=eats_nth,
    )


class FakeAsyncpgConnection:
    """Below SQLAlchemy's asyncpg adapter, which runs for real, as does asyncpg's Transaction."""

    def __init__(self, script):
        self.script, self.dead, self.pinged = script, False, False
        self._con, self._top_xact = self, None               # what asyncpg's Transaction reads
        self._con_release_ctr = self._pool_release_ctr = 0
        self._protocol = SimpleNamespace(is_in_transaction=lambda: False)

    async def _send(self, sql):
        if self.dead:
            raise asyncpg.InterfaceError("connection is closed")
        word = sql.split()[0].rstrip(";")
        if word == "BEGIN":
            self.pinged = False
        elif word == "PING":
            self.pinged = True
        elif word == "ROLLBACK" and self.pinged:
            word = "PING ROLLBACK"
        script = self.script
        script.wire.append(word)
        nth = script.wire.count(word)
        if word == script.cancel_at and nth == script.cancel_nth:
            script.task.cancel()
        swallows = word == script.swallow_at and nth == script.swallow_nth
        if swallows:
            script.task.cancel()
        if swallows or (word == script.eats_at and nth == script.eats_nth):
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                pass
        else:
            await asyncio.sleep(0)                            # where a cancel is delivered
        if word in script.fail and nth >= script.fail_nth.get(word, 1):
            self.dead = word not in script.survives
            raise script.fail.pop(word) if word in script.once else script.fail[word]

    def transaction(self, *, isolation=None, readonly=False, deferrable=False):
        return Transaction(self, isolation, readonly, deferrable)

    async def execute(self, sql, *args, **kwargs):
        await self._send(sql)

    async def fetchrow(self, sql):                            # the pre-ping sends ";"
        await self._send("PING")

    async def prepare(self, sql, *, name=None):
        async def fetch(*params):
            await self._send(sql)
            return []
        column = SimpleNamespace(name="x", type=SimpleNamespace(oid=25))
        return SimpleNamespace(
            fetch=fetch, get_statusmsg=lambda: "UPDATE 1",
            get_attributes=lambda: [column] if sql.startswith("SELECT") else [],
        )

    async def set_type_codec(self, *args, **kwargs): ...
    async def reload_schema_state(self): ...
    def is_closed(self): return self.dead
    async def close(self, timeout=None): self.dead = True
    def terminate(self): self.dead = True


def bare_engine(creator):
    engine = create_async_engine(
        "postgresql+asyncpg://", async_creator=creator, pool_pre_ping=True,
        hide_parameters=True, _initialize=False,   # undocumented: no first-connect queries
    )
    engine.dialect.default_isolation_level = "READ COMMITTED"
    engine.dialect.server_version_info = (17, 0)
    return engine


async def engine_over(script):
    """A warmed engine: one idle pooled connection, so the next checkout pre-pings."""
    async def creator(*args, **kwargs):
        return FakeAsyncpgConnection(script)

    engine = bare_engine(creator)
    kept = script.fail, script.cancel_at, script.swallow_at
    script.fail, script.cancel_at, script.swallow_at = {}, None, None
    async with engine.connect():
        pass
    script.wire.clear()
    script.fail, script.cancel_at, script.swallow_at = kept
    return engine


@pytest.fixture(autouse=True)
def _clean_ledger():
    reset_ledger()
    yield
    reset_ledger()


@pytest.fixture
def enabled(monkeypatch):
    """The gate forced open, as ``test_db_repos``' ``enabled_log`` does it."""
    monkeypatch.setattr(
        engine_module, "registered", lambda: SimpleNamespace(project="a-project", db_url=lambda: FAKE_URL)
    )
    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)


@pytest.fixture
def run_over(monkeypatch, enabled):
    """
    Run ``act(AsyncCallLog())`` over a warmed engine that follows ``script``, in
    the task the script cancels. Gives back what it returned or raised.
    """
    def run(script, act):
        async def scenario():
            engine = await engine_over(script)
            monkeypatch.setattr(engine_module, "get_async_engine", lambda: engine)
            script.task = asyncio.current_task()
            try:
                return await act(AsyncCallLog())
            finally:
                script.task = None

        return asyncio.run(scenario())

    return run


# --------------------------------------------------------------------------
# The five methods
# --------------------------------------------------------------------------


def write(log):
    return log.finish_run(RUN_ID, WHEN, seam_matched=1, seam_unmatched=0)


def read(log):
    return log.read(lambda: [text("SELECT 1")], lambda rows: "shaped", what="r")


def pending(log):
    return log.pending_enrichment("openrouter", limit=5)


def newest(log):
    return log.newest_pending("openrouter")


def sweep_pass(log):
    return log.enrich_attempts(PASS)


METHODS = {
    "write": write, "read": read, "pending": pending, "newest": newest, "pass": sweep_pass,
}
READS = {"read": read, "pending": pending, "newest": newest}
# What each returns when nothing is wrong. The pass's is `EnrichmentLanded(2)`,
# which compares on its counts.
SUCCEEDED = {
    "write": True, "read": "shaped", "pending": [], "newest": None,
    "pass": statements.EnrichmentLanded(2),
}
READ_FAILED = {"read": None, "pending": [], "newest": None}


def nothing_booked() -> None:
    assert (LEDGER.failures, LEDGER.read_failures, LEDGER.written, LEDGER.reads_ran) == (
        {}, {}, 0, 0,
    )


def booked_as_cancelled(name: str) -> None:
    """One count per operation, and ``_write`` none: its caller counts it."""
    if name == "write":
        nothing_booked()
    elif name == "pass":
        assert (LEDGER.failures, LEDGER.written) == ({"CancelledError": 1}, 0)
        assert LEDGER.read_failures == {}
    else:
        assert (LEDGER.read_failures, LEDGER.reads_ran) == ({"CancelledError": 1}, 0)
        assert LEDGER.failures == {}


# --------------------------------------------------------------------------
# Controls: each holds with and without the fix
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", METHODS)
def test_a_cancel_over_a_healthy_database_propagates(run_over, name):
    script = a_script(cancel_at="PING")

    with pytest.raises(asyncio.CancelledError):
        run_over(script, METHODS[name])

    booked_as_cancelled(name)


@pytest.mark.parametrize("name", READS)
def test_a_cancel_in_a_healthy_closing_rollback_propagates(run_over, name):
    script = a_script(cancel_at="ROLLBACK")

    with pytest.raises(asyncio.CancelledError):
        run_over(script, READS[name])

    assert script.wire[-1] == "ROLLBACK"
    booked_as_cancelled(name)


@pytest.mark.parametrize("name", METHODS)
def test_a_cancel_already_requested_on_entry_does_not_count(run_over, name):
    """
    The recorder writes the call row from inside the handler of a cancelled
    call, in a task whose ``cancelling()`` is already 1. That row is written.
    """
    async def in_a_cancelled_task(log):
        task = asyncio.current_task()
        task.cancel()
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            pass                                              # no `uncancel()`
        before = task.cancelling()
        result = await METHODS[name](log)
        return before, result, task.cancelling()

    before, result, after = run_over(a_script(), in_a_cancelled_task)

    assert (before, after) == (1, 1)
    assert result == SUCCEEDED[name]
    assert LEDGER.failures == {} and LEDGER.read_failures == {}
    assert (LEDGER.written, LEDGER.reads_ran) == {
        "write": (1, 0), "read": (0, 1), "pending": (0, 1), "newest": (0, 1), "pass": (2, 0),
    }[name]


@pytest.mark.parametrize("name", METHODS)
def test_a_failed_pre_ping_with_no_cancel_reconnects_and_succeeds(run_over, name):
    script = a_script(fail={"PING ROLLBACK": a_dead_connection()})

    assert run_over(script, METHODS[name]) == SUCCEEDED[name]

    assert "PING ROLLBACK" in script.wire
    assert LEDGER.failures == {} and LEDGER.read_failures == {}


def test_an_ordinary_failure_with_no_cancel_fails_the_write(run_over):
    assert run_over(a_script(fail={"UPDATE": a_dead_connection()}), write) is False

    assert (LEDGER.failures, LEDGER.written) == ({"OperationalError": 1}, 0)


def test_an_ordinary_failure_with_no_cancel_is_still_tried_again(run_over, caplog):
    script = a_script(fail={"UPDATE": a_dead_connection()})

    assert run_over(script, sweep_pass) == statements.EnrichmentLanded(0)

    assert "SAVEPOINT" in script.wire
    assert TRYING_AGAIN in caplog.text
    assert LEDGER.failures == {"PendingRollbackError": 1}


@pytest.mark.parametrize("name", READS)
def test_a_failed_closing_rollback_with_no_cancel_fails_the_read(run_over, name):
    script = a_script(fail={"ROLLBACK": a_dead_connection()})

    assert run_over(script, READS[name]) == READ_FAILED[name]

    assert (LEDGER.read_failures, LEDGER.reads_ran) == ({"OperationalError": 1}, 0)


@pytest.mark.parametrize("name", METHODS)
def test_a_timeout_inside_the_driver_is_not_a_cancel_of_ours(monkeypatch, enabled, name):
    """``asyncio.timeout`` cancels and then uncancels, so the count goes back."""
    async def never_connects(*args, **kwargs):
        async with asyncio.timeout(0.01):
            await asyncio.sleep(30)

    async def scenario():
        engine = bare_engine(never_connects)
        monkeypatch.setattr(engine_module, "get_async_engine", lambda: engine)
        task = asyncio.current_task()
        before = task.cancelling()
        result = await METHODS[name](AsyncCallLog())
        return before, result, task.cancelling()

    before, result, after = asyncio.run(scenario())

    assert (before, after) == (0, 0)
    assert result == {
        **READ_FAILED, "write": False, "pass": statements.EnrichmentLanded(0),
    }[name]
    assert (LEDGER.failures, LEDGER.read_failures) == (
        ({"TimeoutError": 1}, {}) if name in ("write", "pass") else ({}, {"TimeoutError": 1})
    )


# --------------------------------------------------------------------------
# The defect: a cancel replaced on its way out
# --------------------------------------------------------------------------

# The first word of each of the log's own statements. None may be sent once a
# cancel has arrived.
STATEMENT_WORDS = {"INSERT", "UPDATE", "SELECT", "SAVEPOINT"}


def a_cancel_the_pre_ping_loses(**overrides):
    return a_script(cancel_at="PING", fail={"PING ROLLBACK": a_dead_connection()}, **overrides)


@pytest.mark.parametrize("name", METHODS)
def test_a_cancel_the_pre_ping_loses_is_raised(run_over, name):
    """
    The pool takes the failed ``ROLLBACK`` for a dead connection and
    reconnects, so nothing raises at all. Nothing is sent over the new one.
    """
    script = a_cancel_the_pre_ping_loses()

    with pytest.raises(asyncio.CancelledError):
        run_over(script, METHODS[name])

    assert "PING ROLLBACK" in script.wire
    assert STATEMENT_WORDS.isdisjoint(script.wire)
    booked_as_cancelled(name)


@pytest.mark.parametrize("name", READS)
def test_a_cancel_the_closing_rollback_replaces_is_raised(run_over, name):
    """The ``OperationalError`` that replaced it is not counted as well."""
    script = a_script(cancel_at="ROLLBACK", fail={"ROLLBACK": a_dead_connection()})

    with pytest.raises(asyncio.CancelledError):
        run_over(script, READS[name])

    assert script.wire[-1] == "ROLLBACK"
    booked_as_cancelled(name)


@pytest.mark.parametrize("name", METHODS)
def test_the_raised_cancel_is_still_requested(run_over, name):
    """
    No ``uncancel()``: whoever cancelled settles the count. One deadline alone
    would not show it, since its own ``uncancel()`` stops at zero; an outer
    cancel beside it would.
    """
    async def then_count(log):
        try:
            await METHODS[name](log)
        except asyncio.CancelledError:
            return asyncio.current_task().cancelling()
        return "nothing was raised"

    assert run_over(a_cancel_the_pre_ping_loses(), then_count) == 1


def a_refused_value() -> Exception:
    return asyncpg.exceptions.UntranslatableCharacterError("unsupported Unicode escape sequence")


def test_a_pass_is_not_tried_again_after_a_cancel_the_pre_ping_loses(run_over, caplog):
    script = a_script(
        cancel_at="PING",
        fail={"PING ROLLBACK": a_dead_connection(), "UPDATE": a_dead_connection()},
    )

    with pytest.raises(asyncio.CancelledError):
        run_over(script, sweep_pass)

    assert "SAVEPOINT" not in script.wire
    assert TRYING_AGAIN not in caplog.text
    booked_as_cancelled("pass")


def test_a_cancel_the_retrys_own_pre_ping_loses_is_raised(run_over, caplog):
    """
    The first try fails at an ``UPDATE`` with the connection still alive, so the
    retry's checkout pings it, and the cancel lands in that second ping.
    """
    script = a_script(
        cancel_at="PING", cancel_nth=2,
        fail={"UPDATE": a_refused_value(), "PING ROLLBACK": a_dead_connection()},
        fail_nth={"PING ROLLBACK": 2},
        survives={"UPDATE"},
    )

    with pytest.raises(asyncio.CancelledError):
        run_over(script, sweep_pass)

    assert script.wire.count("PING") == 2
    assert script.wire.count("UPDATE") == 1
    assert TRYING_AGAIN in caplog.text
    assert MAY_HAVE_LANDED not in caplog.text
    booked_as_cancelled("pass")


# --------------------------------------------------------------------------
# A driver that eats the cancel: made up, for the check as the method ends
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", [*READS, "write"])
def test_a_method_that_ends_normally_still_raises_the_cancel(run_over, name):
    word = "UPDATE" if name == "write" else "SELECT"
    script = a_script(swallow_at=word)

    with pytest.raises(asyncio.CancelledError):
        run_over(script, METHODS[name])

    assert word in script.wire
    booked_as_cancelled(name)


def test_an_ordinary_failure_after_the_cancel_was_eaten_does_not_fail_the_write(run_over):
    """``_write`` counts nothing: the ``OperationalError`` is not its row's outcome."""
    script = a_script(swallow_at="UPDATE", fail={"UPDATE": a_dead_connection()})

    with pytest.raises(asyncio.CancelledError):
        run_over(script, write)

    nothing_booked()


def test_a_pass_noticed_only_after_every_write_is_said_to_have_maybe_landed(run_over, caplog):
    """#465's case: the commit was made, and nobody may report it as clean."""
    script = a_script(swallow_at="UPDATE")

    with pytest.raises(asyncio.CancelledError):
        run_over(script, sweep_pass)

    assert script.wire.count("UPDATE") == 2
    assert "COMMIT" in script.wire
    assert MAY_HAVE_LANDED in caplog.text
    booked_as_cancelled("pass")


def test_a_failed_commit_after_the_cancel_was_eaten_is_the_cancel(run_over, caplog):
    script = a_script(swallow_at="UPDATE", fail={"COMMIT": a_dead_connection()})

    with pytest.raises(asyncio.CancelledError):
        run_over(script, sweep_pass)

    assert MAY_HAVE_LANDED in caplog.text
    assert TRYING_AGAIN not in caplog.text
    booked_as_cancelled("pass")


def test_a_cancel_asked_for_between_the_two_tries_counts(run_over):
    """
    It arrived during the method, so the retry compares with the count the
    method was entered with and not with its own. Asked for from the line that
    announces the retry, as ``asyncio.run``'s SIGINT handler would between two
    bytecodes, and eaten by the retry's first ``BEGIN``.
    """
    script = a_script(
        eats_at="BEGIN", eats_nth=3,
        fail={"UPDATE": a_refused_value()}, survives={"UPDATE"}, once={"UPDATE"},
    )

    class CancelsOnTheRetryLine(logging.Handler):
        def emit(self, record):
            if TRYING_AGAIN in record.getMessage():
                script.task.cancel()

    logger = logging.getLogger("ai_common.call_log.repos.call_log")
    handler = CancelsOnTheRetryLine()
    logger.addHandler(handler)
    try:
        with pytest.raises(asyncio.CancelledError):
            run_over(script, sweep_pass)
    finally:
        logger.removeHandler(handler)

    assert script.wire.count("BEGIN") >= 3
    assert STATEMENT_WORDS & set(script.wire[script.wire.index("ROLLBACK") + 1:]) == set()
    booked_as_cancelled("pass")


def test_a_retry_that_ends_normally_still_raises_the_cancel(run_over, caplog):
    """
    A lost pass like any other, as #526 has it for the retry: no *may have
    landed* line, and nothing counted as landed.
    """
    script = a_script(
        swallow_at="UPDATE", swallow_nth=2,
        fail={"UPDATE": a_refused_value()}, survives={"UPDATE"}, once={"UPDATE"},
    )

    with pytest.raises(asyncio.CancelledError):
        run_over(script, sweep_pass)

    assert "SAVEPOINT" in script.wire
    assert "COMMIT" in script.wire
    assert MAY_HAVE_LANDED not in caplog.text
    booked_as_cancelled("pass")


# --------------------------------------------------------------------------
# A cancel asked for and not yet delivered: it arrives once
# --------------------------------------------------------------------------
# `task.cancel()` from synchronous code only asks. With an `await` still to come
# the cancel arrives there. Without one, `cancelling()` has grown all the same,
# and raising by hand left the request to arrive a second time, in the caller's
# cleanup.


async def cancelled_and_then(log, method):
    """What came out of ``method``, then what the caller's next ``await`` got."""
    try:
        await method(log)
        came_out = "nothing"
    except asyncio.CancelledError:
        came_out = "CancelledError"
    try:
        await asyncio.sleep(0)
    except asyncio.CancelledError:
        return came_out, "cancelled again", asyncio.current_task().cancelling()
    return came_out, "not cancelled", asyncio.current_task().cancelling()


ARRIVED_ONCE = ("CancelledError", "not cancelled", 1)


@pytest.mark.parametrize("name", METHODS)
def test_a_cancel_asked_for_after_the_last_await_arrives_once(run_over, monkeypatch, name):
    """
    Asked for as the connection's close returns, where ``asyncio.run``'s SIGINT
    handler can put one. Only synchronous code is left in the method.
    """
    script = a_script()
    closes = AsyncConnection.__aexit__

    async def close_then_cancel(self, *exc_info):
        await closes(self, *exc_info)
        if script.task is not None:                     # not the warming checkout
            script.task.cancel()

    monkeypatch.setattr(AsyncConnection, "__aexit__", close_then_cancel)

    outcome = run_over(script, lambda log: cancelled_and_then(log, METHODS[name]))

    assert outcome == ARRIVED_ONCE
    booked_as_cancelled(name)


@pytest.mark.parametrize("ends", ["returns", "raises"])
def test_a_cancel_asked_for_while_a_read_shapes_arrives_once(run_over, ends):
    """A shaping that raises leaves the method by its other exit."""
    script = a_script()

    def shape(rows):
        script.task.cancel()
        if ends == "raises":
            raise ValueError("unreadable row")
        return "shaped"

    def shaping_read(log):
        return log.read(lambda: [text("SELECT 1")], shape, what="r")

    outcome = run_over(script, lambda log: cancelled_and_then(log, shaping_read))

    assert outcome == ARRIVED_ONCE
    booked_as_cancelled("read")


# --------------------------------------------------------------------------
# What the swallow cost: the deadline, and the callers that count a write
# --------------------------------------------------------------------------


class StallsInThePing(FakeAsyncpgConnection):
    """A pre-ping that no answer comes to."""

    async def fetchrow(self, sql):
        self.pinged = True
        await asyncio.sleep(30)


def write_under_a_deadline_that_fires_in_the_pre_ping(monkeypatch, script):
    """
    ``with_deadline`` around a write and more work, over an engine whose ping
    never answers. Gives back what was reached after the write, and raises what
    came out of the deadline.
    """
    reached = []

    async def judged():
        await write(AsyncCallLog())
        reached.append("the work after the write")

    async def scenario():
        fail, script.fail = script.fail, {}

        async def creator(*args, **kwargs):
            return StallsInThePing(script)

        engine = bare_engine(creator)
        async with engine.connect():
            pass
        script.wire.clear()
        script.fail = fail
        monkeypatch.setattr(engine_module, "get_async_engine", lambda: engine)
        script.task = asyncio.current_task()
        await with_deadline(0.05, judged())

    with pytest.raises(TimeoutError):
        asyncio.run(scenario())
    return reached


def test_a_deadline_that_fires_in_the_pre_ping_still_stops_the_work_after_it(
    monkeypatch, enabled,
):
    script = a_script(fail={"PING ROLLBACK": a_dead_connection()})

    assert write_under_a_deadline_that_fires_in_the_pre_ping(monkeypatch, script) == []

    assert "PING ROLLBACK" in script.wire
    nothing_booked()


def test_a_deadline_over_a_healthy_database_raises_timeout_error(monkeypatch, enabled):
    """A control: the same deadline in the same ping, with nothing lost."""
    script = a_script()

    assert write_under_a_deadline_that_fires_in_the_pre_ping(monkeypatch, script) == []

    assert "PING ROLLBACK" in script.wire
    nothing_booked()


def a_call_row() -> LlmCall:
    return LlmCall(
        call_id=uuid.UUID("22222222-2222-4222-8222-222222222222"), run_id=RUN_ID,
        model="deepseek-v4-flash-0731", llm_server="openrouter", status="OK",
        call_seconds=12.5, started_at=WHEN, prompt_sha256="d" * 64,
    )


def an_attempt_row() -> LlmAttempt:
    return LlmAttempt(
        attempt_id=FIRST_ATTEMPT, run_id=RUN_ID, seq=1, llm_server="openrouter",
        started_at=WHEN, request_seconds=11.9, metadata_header="injected",
    )


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda: recorder.record_call(a_call_row()), id="recorder"),
        pytest.param(lambda: socket_patch._write_async(an_attempt_row()), id="socket"),
    ],
)
def test_a_caller_counts_the_swallowed_cancel_once(run_over, monkeypatch, call):
    """``_write`` books nothing, so the caller's count is the only one."""
    monkeypatch.setattr(RUN, "written", True)

    with pytest.raises(asyncio.CancelledError):
        run_over(a_cancel_the_pre_ping_loses(), lambda log: call())

    assert LEDGER.report() == (
        "Call log: 0 of 1 writes landed; 1 failed (1× CancelledError)."
    )
