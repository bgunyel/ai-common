"""
Tests for the entry-point seam, ``call_log_run()`` / ``call_log_run_sync()`` (#433).

**The seam is observed from outside.** What it does is read at three far ends:
``httpx``'s two ``send`` methods (installed or not, by identity), the calls
that reach the repository boundary and the engine module (replaced by
recorders), and the log records it emits. Nothing here connects to a database:
the log is enabled through the gate's own inputs, as ``test_db_socket``'s
``rows`` fixture does, and every function that would open a connection —
warm-up, ``finish_run``, dispose — is a recorder.

**The seam under test is the log's own**, :mod:`ai_common.call_log.run`, which leaves
the root logger alone (#588): configuring it is the application's.

Expected values are literals: the log lines, the order of events, the values
handed to ``finish_run``.
"""
import asyncio
import io
import logging
import sys
import uuid
from datetime import datetime, timezone
from types import ModuleType, SimpleNamespace

import httpx
import pytest

from ai_common.call_log import run as seam
from ai_common.call_log import settings as settings_module
from ai_common.call_log.settings import CallLogSettings
import ai_common.call_log as db_package
from ai_common.call_log import engine as engine_module
from ai_common.call_log.capture import context as context_module
from ai_common.call_log.capture import socket_patch
from ai_common.call_log.capture.context import (
    RUN, UNATTRIBUTED, UNDECLARED_DEADLINES, reset_forgotten, reset_run,
)
from ai_common.call_log.models import LlmRun
from ai_common.call_log.repos import LEDGER, call_log, reset_ledger
from ai_common.call_log.repos.statements import EnrichmentLanded
from ai_common.call_log.repos import ledger as ledger_module
from ai_common.call_log.call import llm_call, llm_call_sync

RUN_ID = uuid.UUID("66666666-6666-4666-8666-666666666666")
WHEN = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)

ORIGINAL_ASYNC_SEND = httpx.AsyncClient.send
ORIGINAL_SYNC_SEND = httpx.Client.send
# Taken before any fixture replaces them, for the tests that run the real ones.
REAL_SWEEP_ASYNC = seam._sweep_async
REAL_SWEEP_SYNC = seam._sweep_sync
REAL_FINISH_ASYNC = call_log.AsyncCallLog.finish_run
REAL_FINISH_SYNC = call_log.SyncCallLog.finish_run


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    """
    Pin both ``send`` methods so an install is undone, and register settings
    with no ``DB_URL``, so that no test depends on what an earlier module's
    import registered. ``events`` is the order the seam did things in.
    """
    reset_run()
    reset_ledger()
    reset_forgotten()
    monkeypatch.setattr(httpx.AsyncClient, "send", ORIGINAL_ASYNC_SEND)
    monkeypatch.setattr(httpx.Client, "send", ORIGINAL_SYNC_SEND)
    events: list = []
    monkeypatch.setattr(settings_module, "_registered", CallLogSettings(
        project="a-project", db_url=lambda: "", openrouter_api_key=lambda: "",
        code_version=lambda: ("c6cf492", []),
    ))
    yield events
    reset_run()
    reset_ledger()
    reset_forgotten()


@pytest.fixture
def events(_isolated):
    return _isolated


def run_async(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------
# The log disabled: nothing installed, one line
# --------------------------------------------------------------------------


def seam_records(caplog):
    return [r for r in caplog.records if r.name == "ai_common.call_log.run"]


def test_a_disabled_log_installs_nothing_and_says_so_once(caplog, events):
    """
    Under pytest ``is_enabled()`` is structurally false, which is the state a
    fresh clone with no ``DB_URL`` is in: HTTP is left exactly as it was — the
    same function objects, not merely equivalent ones — and the seam logs one
    INFO line, and only one.
    """
    async def body():
        async with seam.call_log_run() as verdict:
            assert httpx.AsyncClient.send is ORIGINAL_ASYNC_SEND
            assert httpx.Client.send is ORIGINAL_SYNC_SEND
            return verdict

    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.run"):
        verdict = run_async(body())

    assert verdict is False
    assert httpx.AsyncClient.send is ORIGINAL_ASYNC_SEND
    assert httpx.Client.send is ORIGINAL_SYNC_SEND
    assert [(r.levelname, r.getMessage()) for r in seam_records(caplog)] == [
        ("INFO", "Call log disabled (no DB_URL, or a test run) — capture not installed."),
    ]
    assert events == []


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_seam_with_no_settings_registered_warns_and_runs_the_body(
    monkeypatch, events, caplog, flavour
):
    """
    #588: an application that enters the seam meant to log, so the forgotten
    ``register`` is a warning and not the disabled log's INFO line. The gate is
    forced past pytest's own guard, so that it answers from the settings.
    """
    monkeypatch.setattr(settings_module, "_registered", None)
    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)

    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.run"):
        verdict = run_seam(flavour, lambda: events.append("body"))

    assert verdict is False
    assert events == ["body"]
    assert httpx.AsyncClient.send is ORIGINAL_ASYNC_SEND
    assert [(r.levelname, r.getMessage()) for r in seam_records(caplog)] == [(
        "WARNING",
        "Call log disabled: the application registered no settings "
        "(ai_common.call_log.settings.register) — capture not installed.",
    )]


def test_the_sync_seam_leaves_http_alone_too(caplog, events):
    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.run"):
        with seam.call_log_run_sync() as verdict:
            assert httpx.Client.send is ORIGINAL_SYNC_SEND

    assert verdict is False
    assert httpx.AsyncClient.send is ORIGINAL_ASYNC_SEND
    assert httpx.Client.send is ORIGINAL_SYNC_SEND
    assert [(r.levelname, r.getMessage()) for r in seam_records(caplog)] == [
        ("INFO", "Call log disabled (no DB_URL, or a test run) — capture not installed."),
    ]
    assert events == []


# --------------------------------------------------------------------------
# The log enabled: the lifecycle
# --------------------------------------------------------------------------


@pytest.fixture
def enabled(events, monkeypatch):
    """
    Enable the log through the gate's own inputs and record every step that
    would touch the database. ``warm_up`` answers ``True`` unless a test says
    otherwise through ``enabled.verdict``.
    """
    state = SimpleNamespace(verdict=True, events=events)

    async def warm_up_async():
        events.append("warm_up")
        return state.verdict

    def warm_up_sync():
        events.append("warm_up")
        return state.verdict

    async def dispose_async():
        events.append("dispose_async")

    def dispose_sync():
        events.append("dispose_sync")

    async def finish_async(self, run_id, finished_at, *, seam_matched, seam_unmatched):
        events.append(("finish_run", run_id, seam_matched, seam_unmatched))
        return True

    def finish_sync(self, run_id, finished_at, *, seam_matched, seam_unmatched):
        events.append(("finish_run", run_id, seam_matched, seam_unmatched))
        return True

    async def sweep_async():
        events.append("sweep")

    def sweep_sync():
        events.append("sweep")

    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)
    monkeypatch.setattr(
        engine_module, "registered",
        lambda: SimpleNamespace(project="a-project", db_url=lambda: "postgresql://h/d"),
    )
    monkeypatch.setattr(engine_module, "warm_up_async", warm_up_async)
    monkeypatch.setattr(engine_module, "warm_up_sync", warm_up_sync)
    monkeypatch.setattr(engine_module, "dispose_async", dispose_async)
    monkeypatch.setattr(engine_module, "dispose_sync", dispose_sync)
    monkeypatch.setattr(call_log.AsyncCallLog, "finish_run", finish_async)
    monkeypatch.setattr(call_log.SyncCallLog, "finish_run", finish_sync)
    monkeypatch.setattr(seam, "_sweep_async", sweep_async)
    monkeypatch.setattr(seam, "_sweep_sync", sweep_sync)
    monkeypatch.setattr(
        context_module, "_build_run_row",
        lambda: LlmRun(
            run_id=RUN_ID, entry_point="probe.py", commit_sha="c6cf492",
            git_dirty_paths=[], started_at=WHEN, hostname="workstation",
        ),
    )
    return state


def a_run_that_wrote(matched: int, unmatched: int, written: int) -> None:
    """What the socket and the recorder would leave on ``RUN`` during a body."""
    RUN.row()
    RUN.written = True
    for _ in range(matched):
        RUN.count_matched(attributed=True)
    for _ in range(unmatched):
        RUN.count_unmatched()
    for _ in range(written):
        RUN.count_attempt_written()
        LEDGER.record_written()


def run_seam(flavour: str, body=lambda: None, **kwargs):
    """Enter the seam of one flavour around ``body`` and return its verdict."""
    if flavour == "sync":
        with seam.call_log_run_sync(**kwargs) as verdict:
            body()
        return verdict

    async def main():
        async with seam.call_log_run(**kwargs) as verdict:
            body()
        return verdict

    return asyncio.run(main())


DISPOSE = {"async": ["dispose_sync", "dispose_async"], "sync": ["dispose_sync"]}


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_enabled_run_goes_through_every_step_in_order(enabled, events, caplog, flavour):
    """
    Enter: warm-up, install. Normal exit: ``finish_run`` with the
    socket's counters, then the sweep. ``finally``: the report, then dispose.
    """
    def body():
        events.append("body")
        assert socket_patch.installed()
        assert seam.entered()
        a_run_that_wrote(matched=3, unmatched=2, written=3)

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        verdict = run_seam(flavour, body)

    assert verdict is True
    assert socket_patch.installed()
    assert not seam.entered()
    assert events == [
        "warm_up", "body",
        ("finish_run", RUN_ID, 3, 2), "sweep", *DISPOSE[flavour],
    ]
    assert [r.getMessage() for r in seam_records(caplog)] == [
        "Call log: 3 of 3 writes landed.",
        "Call log seam: 3 requests matched, 2 passed through, 3 attempt rows written.",
    ]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_the_report_states_matched_requests_that_have_no_row(enabled, caplog, flavour):
    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        run_seam(flavour, lambda: a_run_that_wrote(matched=5, unmatched=0, written=2))

    assert [r.getMessage() for r in seam_records(caplog)][1] == (
        "Call log seam: 5 requests matched, 0 passed through, 2 attempt rows written. "
        "3 matched requests have no attempt row."
    )


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_the_report_leaves_out_registers_nothing_was_observed_in(enabled, caplog, flavour):
    """They are fed by an application's own adapter, and most applications have none."""
    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        run_seam(flavour)

    assert [r.getMessage() for r in seam_records(caplog)][-1].startswith("Call log seam: ")
    assert "judge call" not in caplog.text


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_warm_up_that_raises_costs_one_warning_and_the_body_runs(
    enabled, events, monkeypatch, caplog, flavour
):
    """
    The warm-up asks the gate again, and an application may read its settings
    anew each time: the second reading can fail where the first did not.
    """
    def broken():
        raise RuntimeError("settings defect")

    async def broken_async():
        broken()

    monkeypatch.setattr(engine_module, "warm_up_async", broken_async)
    monkeypatch.setattr(engine_module, "warm_up_sync", broken)

    with caplog.at_level(logging.WARNING, logger="ai_common.call_log.run"):
        verdict = run_seam(flavour, lambda: events.append("body"))

    assert verdict is False
    assert events == ["body", "sweep", *DISPOSE[flavour]]
    assert [r.getMessage() for r in seam_records(caplog)] == [
        "Call log: warming up failed (RuntimeError: settings defect).",
    ]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_the_report_states_judge_calls_that_named_no_case(enabled, caplog, flavour):
    """
    #21's register, printed as a line of its own beside the ledger's: a
    forgotten ``with_case`` is stated in the run's own output, by stage.
    """
    def body():
        for stage in ("A2", "A2", "C"):
            UNATTRIBUTED.observe(stage, forgotten=True)
        UNATTRIBUTED.observe("B", forgotten=False)

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        run_seam(flavour, body)

    assert [r.getMessage() for r in seam_records(caplog)][-1] == (
        "Call log: 3 of 4 judge calls named no case (A2: 2, C: 1), written with a null case_id."
    )


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_the_report_states_judge_calls_that_declared_no_outer_deadline(enabled, caplog, flavour):
    """
    The deadline's register (#435 review round 1), the report's last line: a
    forgotten deadline declaration — a judge call under no ``with_deadline``
    or ``without_deadline`` — is stated in the run's own output, by stage.
    """
    def body():
        for stage in ("B", "A2", "B"):
            UNDECLARED_DEADLINES.observe(stage, forgotten=True)

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        run_seam(flavour, body)

    assert [r.getMessage() for r in seam_records(caplog)][-1] == (
        "Call log: 3 of 3 judge calls declared no outer deadline (A2: 1, B: 2), written as undeclared."
    )


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_run_does_not_inherit_the_registers_counts_of_the_last(enabled, flavour):
    """
    Reset on entry with the run and the ledger, so a second lifecycle in one
    process starts at zero — and on entry only, so the first one's counts are
    still readable after its block.
    """
    def first():
        UNATTRIBUTED.observe("B", forgotten=True)
        UNDECLARED_DEADLINES.observe("C", forgotten=True)

    run_seam(flavour, first)
    after_first = (UNATTRIBUTED.by_stage(), UNDECLARED_DEADLINES.by_stage())
    seen = []

    run_seam(flavour, lambda: seen.append(
        (UNATTRIBUTED.by_stage(), UNDECLARED_DEADLINES.by_stage())
    ))

    assert after_first == ({"B": 1}, {"C": 1})
    assert seen == [({}, {})]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_entry_point_that_measures_the_wire_gets_the_lifecycle_without_the_patch(
    enabled, events, caplog, flavour
):
    """
    ``capture_attempts=False`` (#450 review round 1, G1): the patch would sit
    inside a probe's own wrapper of ``send``, writing the metadata header and
    awaiting a row inside its timer. So ``send`` is left as it was — by
    identity — and everything else still happens: warm-up, ``finish_run`` for a
    run whose call rows opened it, the sweep, the report, dispose. The seam
    counters go to ``finish_run`` as ``None`` and the report says the socket
    was off: nobody counted, so a 0 would be a count nobody took (round 2, G4).
    """
    def body():
        events.append("body")
        assert httpx.AsyncClient.send is ORIGINAL_ASYNC_SEND
        assert httpx.Client.send is ORIGINAL_SYNC_SEND
        assert seam.entered()
        a_run_that_wrote(matched=0, unmatched=0, written=0)

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        verdict = run_seam(flavour, body, capture_attempts=False)

    assert verdict is True
    assert httpx.AsyncClient.send is ORIGINAL_ASYNC_SEND
    assert httpx.Client.send is ORIGINAL_SYNC_SEND
    assert events == [
        "warm_up", "body",
        ("finish_run", RUN_ID, None, None), "sweep", *DISPOSE[flavour],
    ]
    assert [r.getMessage() for r in seam_records(caplog)] == [
        "Call log: this entry point measures the wire, so the socket patch is left "
        "off and no llm_attempt row is written.",
        "Call log: nothing was written (no writes were attempted).",
        "Call log seam: the socket patch was not installed, so no request was "
        "counted and no attempt row written.",
    ]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_failed_install_writes_null_counters_and_says_the_socket_was_off(
    enabled, events, caplog, monkeypatch, flavour
):
    """
    The reachable half of G4 (#450 review round 2): the default
    ``capture_attempts`` and an install that raises. The run's call rows still
    open and finish it, with null counters, and the failure is logged.
    """
    def broken_install():
        raise RuntimeError("no patch today")

    monkeypatch.setattr(socket_patch, "install", broken_install)

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        run_seam(flavour, lambda: a_run_that_wrote(matched=0, unmatched=0, written=0))

    assert ("finish_run", RUN_ID, None, None) in events
    assert [(r.levelname, r.getMessage()) for r in seam_records(caplog)] == [
        ("WARNING", "Call log: installing the socket patch failed (RuntimeError: no patch today)."),
        ("INFO", "Call log: nothing was written (no writes were attempted)."),
        ("INFO", "Call log seam: the socket patch was not installed, so no request was "
                 "counted and no attempt row written."),
    ]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_failed_install_over_a_patch_left_on_still_writes_the_counters(
    enabled, events, monkeypatch, flavour
):
    """
    Counted is a fact about the patch, not about this lifecycle's install: one
    an earlier lifecycle left on is still counting, so a failed reinstall
    writes the counters it took rather than nulls, and not the earlier run's.
    """
    run_seam(flavour, lambda: a_run_that_wrote(matched=4, unmatched=0, written=4))

    def broken_install():
        raise RuntimeError("no patch today")

    monkeypatch.setattr(socket_patch, "install", broken_install)
    events.clear()
    run_seam(flavour, lambda: a_run_that_wrote(matched=1, unmatched=1, written=1))

    assert ("finish_run", RUN_ID, 1, 1) in events


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_failed_install_after_a_counting_run_is_not_read_as_counting(
    enabled, events, monkeypatch, flavour
):
    """
    The converse: the earlier lifecycle counted, the patch is gone, and this
    one's install fails. Nothing is counting now, so the counters are null —
    whatever the earlier lifecycle's state said.
    """
    run_seam(flavour, lambda: a_run_that_wrote(matched=4, unmatched=0, written=4))
    monkeypatch.setattr(httpx.AsyncClient, "send", ORIGINAL_ASYNC_SEND)
    monkeypatch.setattr(httpx.Client, "send", ORIGINAL_SYNC_SEND)

    def broken_install():
        raise RuntimeError("no patch today")

    monkeypatch.setattr(socket_patch, "install", broken_install)
    events.clear()
    run_seam(flavour, lambda: a_run_that_wrote(matched=0, unmatched=0, written=0))

    assert ("finish_run", RUN_ID, None, None) in events


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_opting_out_after_an_earlier_install_says_the_patch_stays_on(
    enabled, events, caplog, flavour
):
    """
    The installer never uninstalls, so an opt-out cannot take off a patch an
    earlier lifecycle in this process put on. The seam says so rather than
    claiming the patch is off, and writes the counters, which were taken.
    """
    socket_patch.install()

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        run_seam(
            flavour, lambda: a_run_that_wrote(matched=2, unmatched=1, written=2),
            capture_attempts=False,
        )

    assert ("finish_run", RUN_ID, 2, 1) in events
    assert [(r.levelname, r.getMessage()) for r in seam_records(caplog)] == [
        ("WARNING", "Call log: this entry point measures the wire, but an earlier seam "
                    "in this process installed the socket patch, which cannot be taken "
                    "off; it stays on and attempt rows are written."),
        ("INFO", "Call log: 2 of 2 writes landed."),
        ("INFO", "Call log seam: 2 requests matched, 1 passed through, 2 attempt rows written."),
    ]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_opting_out_on_a_disabled_log_still_says_one_line(events, caplog, flavour):
    """The disabled line wins: with no log there is no patch to leave off."""
    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.run"):
        run_seam(flavour, capture_attempts=False)

    assert [(r.levelname, r.getMessage()) for r in seam_records(caplog)] == [
        ("INFO", "Call log disabled (no DB_URL, or a test run) — capture not installed."),
    ]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_unreachable_log_at_warm_up_is_still_swept_at_exit(enabled, events, flavour):
    """
    For the patch's reason, below: an exit can come hours after a warm-up that
    failed once, and the database may be back. #436's review round 4 asked
    whether a ``False`` verdict should skip the sweep; it should not.
    """
    enabled.verdict = False

    run_seam(flavour, lambda: None)

    assert "sweep" in events


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_unreachable_log_still_gets_the_patch(enabled, flavour):
    """
    The install is gated on ``is_enabled()``, never on the warm-up: one
    transient failure at process start must not leave the whole run uncaptured.
    """
    enabled.verdict = False

    verdict = run_seam(flavour, lambda: None)

    assert verdict is False
    assert socket_patch.installed()


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_run_that_wrote_no_row_is_not_finished_but_is_swept_and_reported(
    enabled, events, caplog, flavour
):
    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        run_seam(flavour)

    assert events == ["warm_up", "sweep", *DISPOSE[flavour]]
    assert [r.getMessage() for r in seam_records(caplog)] == [
        "Call log: nothing was written (no writes were attempted).",
        "Call log seam: 0 requests matched, 0 passed through, 0 attempt rows written.",
    ]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_the_exit_sweeps_writes_are_reported_apart_from_the_runs(
    enabled, events, monkeypatch, caplog, flavour
):
    """
    #436's review round 5, C9: the sweep writes through the run's ledger, so a
    run that wrote nothing reported the sweep's four writes and a set-aside
    row's refusal as its own — on every exit while that row is pending. The
    run's line is its own writes; the sweep's are on a line of their own.
    """
    def sweep_writes():
        events.append("sweep")
        for _ in range(4):
            LEDGER.record_written()
        LEDGER.record_failed(ValueError("JSONB refused it"), what="t", where="t")

    async def sweep_writes_async():
        sweep_writes()

    monkeypatch.setattr(seam, "_sweep_async", sweep_writes_async)
    monkeypatch.setattr(seam, "_sweep_sync", sweep_writes)

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        run_seam(flavour)

    assert [r.getMessage() for r in seam_records(caplog)][:2] == [
        "Call log: nothing was written (no writes were attempted).",
        "Call log, the exit sweep: 4 of 5 writes landed; 1 failed (1× ValueError).",
    ]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_exit_sweep_whose_working_set_could_not_be_read_has_a_line(
    enabled, events, monkeypatch, caplog, flavour
):
    """
    #440: the working-set read's failure was a write's, so the sweep's line
    appeared for it. Counted as a read now, it must still appear: a sweep that
    could not reach the database wrote nothing, and saying nothing would be the
    silent failure the ledger exists to prevent.
    """
    def sweep_fails_to_read():
        LEDGER.record_read_failed(OSError("could not connect"), what="t", where="t")

    async def sweep_fails_to_read_async():
        sweep_fails_to_read()

    monkeypatch.setattr(seam, "_sweep_async", sweep_fails_to_read_async)
    monkeypatch.setattr(seam, "_sweep_sync", sweep_fails_to_read)

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        run_seam(flavour)

    assert [r.getMessage() for r in seam_records(caplog)][:2] == [
        "Call log: nothing was written (no writes were attempted).",
        "Call log, the exit sweep: no writes were attempted; 0 of 1 reads ran; "
        "1 failed (1× OSError).",
    ]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_exit_sweep_that_only_read_an_empty_working_set_has_no_line(
    enabled, events, monkeypatch, caplog, flavour
):
    """
    The sweep reads its working set whenever it runs, so a read that ran and
    found nothing is no news, and prints no line.
    """
    def sweep_reads():
        LEDGER.record_read()

    async def sweep_reads_async():
        sweep_reads()

    monkeypatch.setattr(seam, "_sweep_async", sweep_reads_async)
    monkeypatch.setattr(seam, "_sweep_sync", sweep_reads)

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        run_seam(flavour)

    lines = [r.getMessage() for r in seam_records(caplog)]
    assert lines[0] == "Call log: nothing was written (no writes were attempted)."
    assert not any(line.startswith("Call log, the exit sweep") for line in lines)


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_read_the_run_failed_is_the_runs_and_never_the_exit_sweeps(
    enabled, events, monkeypatch, caplog, flavour
):
    """
    #478's review round 1, F1, at the seam: the run's own failed read is on
    the run's line, and a sweep whose read ran prints no line of its own. The
    sweep line's condition reads the sweep's difference and not the ledger's
    total, or this run would print a failure its sweep did not have.
    """
    def sweep_reads():
        LEDGER.record_read()

    async def sweep_reads_async():
        sweep_reads()

    monkeypatch.setattr(seam, "_sweep_async", sweep_reads_async)
    monkeypatch.setattr(seam, "_sweep_sync", sweep_reads)

    def body():
        LEDGER.record_read_failed(OSError("could not connect"), what="t", where="t")

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        run_seam(flavour, body)

    lines = [r.getMessage() for r in seam_records(caplog)]
    assert lines[0] == "Call log: no writes were attempted; 0 of 1 reads ran; 1 failed (1× OSError)."
    assert not any(line.startswith("Call log, the exit sweep") for line in lines)


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_run_whose_sweep_wrote_nothing_has_no_sweep_line(enabled, caplog, flavour):
    """The run's own writes on its line, and no second line for a sweep that attempted none."""
    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        run_seam(flavour, lambda: a_run_that_wrote(matched=1, unmatched=0, written=1))

    lines = [r.getMessage() for r in seam_records(caplog)]
    assert lines[0] == "Call log: 1 of 1 writes landed."
    assert not any(line.startswith("Call log, the exit sweep") for line in lines)


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_the_exit_sweeps_fetches_are_not_the_runs_passed_through(
    enabled, events, monkeypatch, caplog, flavour
):
    """
    The same split for the socket's count (round 5, C9, swept): the sweep's
    ``/generation`` fetches pass through the socket, and were the run's
    *passed through* — which ``llm_run.seam_unmatched``, stamped before the
    sweep, never counted. The run's figure is the one it stamped.
    """
    def sweep_fetches():
        events.append("sweep")
        for _ in range(3):
            RUN.count_unmatched()

    async def sweep_fetches_async():
        sweep_fetches()

    monkeypatch.setattr(seam, "_sweep_async", sweep_fetches_async)
    monkeypatch.setattr(seam, "_sweep_sync", sweep_fetches)

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        run_seam(flavour, lambda: a_run_that_wrote(matched=2, unmatched=1, written=2))

    assert (
        "Call log seam: 2 requests matched, 1 passed through, 2 attempt rows written. "
        "The exit sweep's 3 fetches passed through besides."
    ) in [r.getMessage() for r in seam_records(caplog)]
    assert ("finish_run", RUN_ID, 2, 1) in events


class Crash(Exception):
    pass


@pytest.mark.parametrize("flavour", ["async", "sync"])
@pytest.mark.parametrize("raised", [Crash, KeyboardInterrupt, SystemExit])
def test_an_exceptional_exit_is_not_finished_and_still_reports_and_disposes(
    enabled, events, caplog, flavour, raised
):
    """
    ``finished_at`` stays null on a run that did not finish normally, and the
    seam re-raises what it was handed. ``SystemExit`` is in the list on purpose:
    an entry point that calls ``sys.exit`` inside the block reads as unfinished.
    """
    def body():
        a_run_that_wrote(matched=1, unmatched=0, written=1)
        raise raised()

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        with pytest.raises(raised):
            run_seam(flavour, body)

    assert events == ["warm_up", *DISPOSE[flavour]]
    assert [r.getMessage() for r in seam_records(caplog)] == [
        "Call log: 1 of 1 writes landed.",
        "Call log seam: 1 requests matched, 0 passed through, 1 attempt rows written.",
    ]
    assert not seam.entered()


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_nested_seam_warns_and_leaves_the_outer_in_charge(enabled, events, caplog, flavour):
    """
    The inner block resets nothing, warms nothing, finishes nothing and
    disposes nothing; it yields the outer verdict. The run's counts survive it,
    and the outer exit is the only one that reports.
    """
    inner_verdicts = []

    if flavour == "sync":
        with seam.call_log_run_sync():
            a_run_that_wrote(matched=1, unmatched=0, written=1)
            with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
                with seam.call_log_run_sync() as inner:
                    inner_verdicts.append(inner)
                    events.append("inner body")
            assert seam.entered()
    else:
        async def main():
            async with seam.call_log_run():
                a_run_that_wrote(matched=1, unmatched=0, written=1)
                with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
                    async with seam.call_log_run() as inner:
                        inner_verdicts.append(inner)
                        events.append("inner body")
                assert seam.entered()

        asyncio.run(main())

    assert inner_verdicts == [True]
    assert events == [
        "warm_up", "inner body",
        ("finish_run", RUN_ID, 1, 0), "sweep", *DISPOSE[flavour],
    ]
    inner_records = [
        (r.levelname, r.getMessage()) for r in seam_records(caplog)
        if r.getMessage().startswith("call_log_run")
    ]
    assert inner_records == [(
        "WARNING",
        "call_log_run() entered inside an open seam; "
        "the outer one owns the run, and this one does nothing.",
    )]
    assert not seam.entered()


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_second_seam_in_one_process_starts_a_fresh_run(enabled, events, flavour):
    """
    Sequential, not nested: the depth went back to 0, so the second lifecycle
    runs in full, and it does not inherit the first one's run row, its
    ``written`` flag or its counts.
    """
    run_seam(flavour, lambda: a_run_that_wrote(matched=2, unmatched=1, written=2))
    first = list(events)
    events.clear()

    seen = {}

    def second_body():
        seen.update(written=RUN.written, matched=RUN.seam_matched, ledger=LEDGER.attempted)

    run_seam(flavour, second_body)

    assert first[-len(DISPOSE[flavour]) - 2] == ("finish_run", RUN_ID, 2, 1)
    assert seen == {"written": False, "matched": 0, "ledger": 0}
    assert events == ["warm_up", "sweep", *DISPOSE[flavour]]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_failing_exit_step_is_logged_and_the_next_still_runs(
    enabled, events, monkeypatch, caplog, flavour
):
    """Nothing in the call log raises: a broken report costs the report, not dispose."""
    def broken_report():
        raise RuntimeError("report defect")

    monkeypatch.setattr(seam, "_report", broken_report)

    with caplog.at_level(logging.WARNING, logger="ai_common.call_log.run"):
        run_seam(flavour)

    assert events[-len(DISPOSE[flavour]):] == DISPOSE[flavour]
    assert [r.getMessage() for r in seam_records(caplog)] == [
        "Call log: the exit report failed (RuntimeError: report defect).",
    ]


def test_the_wrong_flavour_fails_at_the_call_site():
    """The reason there are two names: a mismatch is an error, never a silent pick."""
    with pytest.raises(TypeError):
        with seam.call_log_run():
            pass

    async def main():
        async with seam.call_log_run_sync():
            pass

    with pytest.raises(TypeError):
        asyncio.run(main())

    assert not seam.entered()


# --------------------------------------------------------------------------
# Import cost
# --------------------------------------------------------------------------


def test_importing_the_seam_loads_nothing_heavy():
    """
    Every entry point imports the seam, and ``build_structured_llm`` imports it
    on each build to ask :func:`entered`. A fresh interpreter, because this one
    has long since imported all three. SQLAlchemy is the storage layer, ``httpx``
    the patch; both are the seam's to import inside the functions that use them.
    The torch leg is ``test_importing_a_judge_stage_does_not_load_torch``'s.
    """
    import subprocess
    import sys
    from pathlib import Path

    probe = (
        "import sys\n"
        "import ai_common.call_log.run\n"
        "loaded = [m for m in ('sqlalchemy', 'httpx', 'torch', 'langchain_core') if m in sys.modules]\n"
        "print(','.join(loaded))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True,
    )

    assert result.stdout.strip() == ""


# --------------------------------------------------------------------------
# Review round 1: the literal no-DB_URL case, and failures around the body
# --------------------------------------------------------------------------


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_absent_db_url_outside_pytest_installs_nothing_and_says_so_once(
    monkeypatch, events, caplog, flavour
):
    """
    The fresh-clone case itself, not the suite's stand-in for it: the
    structural pytest guard is lowered and ``DB_URL`` is empty, so the gate
    the seam asks is answering from the URL alone.
    """
    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)
    monkeypatch.setattr(
        engine_module, "registered",
        lambda: SimpleNamespace(project="a-project", db_url=lambda: "  "),
    )

    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.run"):
        verdict = run_seam(flavour)

    assert verdict is False
    assert httpx.AsyncClient.send is ORIGINAL_ASYNC_SEND
    assert httpx.Client.send is ORIGINAL_SYNC_SEND
    assert [(r.levelname, r.getMessage()) for r in seam_records(caplog)] == [
        ("INFO", "Call log disabled (no DB_URL, or a test run) — capture not installed."),
    ]
    assert events == []


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_failing_finish_never_turns_a_finished_body_into_a_raise(
    enabled, events, monkeypatch, caplog, flavour
):
    """
    ``finish_run`` is on the normal path; a defect there is logged, and the
    sweep, the report and dispose still run.
    """
    def broken(*args, **kwargs):
        raise RuntimeError("finish defect")

    monkeypatch.setattr(seam, "_finish_fields", broken)

    with caplog.at_level(logging.WARNING, logger="ai_common.call_log.run"):
        run_seam(flavour, lambda: a_run_that_wrote(matched=1, unmatched=0, written=1))

    assert events == ["warm_up", "sweep", *DISPOSE[flavour]]
    assert [r.getMessage() for r in seam_records(caplog)] == [
        "Call log: finishing the run failed (RuntimeError: finish defect).",
    ]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_failing_sweep_is_named_as_the_sweep_and_never_raises(
    enabled, events, monkeypatch, caplog, flavour
):
    """
    The sweep has its own guard and its own label (#436's review round 2, C5):
    before, it shared the finish's, so a sweep defect was reported as *finishing
    the run* failing, on a run whose finish had landed.
    """
    async def broken_async():
        raise RuntimeError("sweep defect")

    def broken_sync():
        raise RuntimeError("sweep defect")

    monkeypatch.setattr(seam, "_sweep_async", broken_async)
    monkeypatch.setattr(seam, "_sweep_sync", broken_sync)

    with caplog.at_level(logging.WARNING, logger="ai_common.call_log.run"):
        run_seam(flavour, lambda: a_run_that_wrote(matched=1, unmatched=0, written=1))

    assert events == [
        "warm_up", ("finish_run", RUN_ID, 1, 0), *DISPOSE[flavour],
    ]
    assert [r.getMessage() for r in seam_records(caplog)] == [
        "Call log: the enrichment sweep failed (RuntimeError: sweep defect).",
    ]


# A DSN with a password, as a driver's connection error quotes one. No current
# path is known to put it in the seam's or the check's exception (#452); the
# faults that carry it are stand-ins for the shape, not for a known failure.
SECRET_URL = "postgresql://user:hunter2@db.example:5432/postgres"


class UnforeseenError(Exception):
    """
    Derives from ``Exception`` and from nothing narrower, so a guard driven with
    it goes red when narrowed to a built-in subclass (#493's review).
    """


def _cannot_import(module: str):
    """A set-up fault: ``None`` in ``sys.modules`` makes ``module``'s import raise, as a broken module would."""
    def fault(monkeypatch):
        monkeypatch.setitem(sys.modules, module, None)
    return fault


def _redactor_raises(monkeypatch):
    """
    A redactor that imports and whose call raises. A fake, because the real
    ``redact`` withholds an unprintable message itself since #493, so only a
    defect in it reaches the guard on the call. Its message quotes the URL, as
    the defect's own could: it must not reach the line either.
    """
    def broken(message):
        raise UnforeseenError(f"redactor defect at {SECRET_URL}")

    monkeypatch.setattr(engine_module, "redact", broken)


def _redactor_import_raises(monkeypatch):
    """
    A redactor whose import raises something other than an ``ImportError``, as a
    module that fails while executing does. The stand-in is in ``sys.modules``
    only: ``from ai_common.call_log import engine`` is answered from the package's
    attribute, so just ``from ai_common.call_log.engine import redact`` meets it.
    """
    def fails(name):
        raise UnforeseenError(f"ai_common.call_log.engine failed to execute, at {SECRET_URL}")

    broken = ModuleType("ai_common.call_log.engine")
    broken.__getattr__ = fails
    monkeypatch.setitem(sys.modules, "ai_common.call_log.engine", broken)


def _raises_import_error(module, name: str, named: str | None):
    """
    A fault that is a plain ``ImportError``, not the ``ModuleNotFoundError``
    ``_cannot_import`` gives: what ``from m import x`` raises with no ``x``
    (#451's review round 3, N12). ``named`` is its ``.name``; with ``None`` it
    names no module.
    """
    def fault(monkeypatch):
        def broken(*args, **kwargs):
            raise ImportError(f"cannot import, at {SECRET_URL}", name=named)

        monkeypatch.setattr(module, name, broken)
    return fault


class _Broke(Exception):
    """
    What a broken name raises here. A class of this file's own, straight under
    ``Exception``, so a guard narrowed to any builtin lets it out. Not
    ``AttributeError`` in particular: ``getattr``'s default takes that one, and
    a read raising it would pass with no guard at all.
    """


class _Interrupt(BaseException):
    """
    An interrupt: under ``BaseException`` and not ``Exception``. Not
    ``KeyboardInterrupt``, which pytest lets through when it renders a failing
    test's values: a fixture raising that one can end the session instead of
    failing the test.
    """


class _UntestableName:
    """An ``ImportError``'s ``.name`` whose truth cannot be tested (#563)."""

    def __init__(self, broke=_Broke):
        self._broke = broke

    def __bool__(self):
        raise self._broke("bool broke")


class _UnformattableName:
    """An ``ImportError``'s ``.name`` that cannot be put into a line (#563)."""

    def __init__(self, broke=_Broke):
        self._broke = broke

    def __str__(self):
        raise self._broke("str broke")


class _UnreadableNameError(ImportError):
    """An ``ImportError`` whose ``.name`` cannot be read (#563)."""

    broke = _Broke

    @property
    def name(self):
        raise self.broke("name broke")


class _InterruptedNameError(_UnreadableNameError):
    """One whose read is interrupted, which no guard may take for a failure."""

    broke = _Interrupt


def _raises_an_import_error_with_no_readable_name(
    module, name: str, error: type[ImportError] = _UnreadableNameError
):
    """A fault that is an ``ImportError`` whose ``.name`` raises when read."""
    def fault(monkeypatch):
        def broken(*args, **kwargs):
            raise error(f"cannot import, at {SECRET_URL}")

        monkeypatch.setattr(module, name, broken)
    return fault


def _raises_attribute_error_naming(module, name: str):
    """
    A fault that carries ``.name`` and is not an ``ImportError``: since Python
    3.10 an ``AttributeError`` does. ``_failed`` and the seam check name
    ``exc.name`` only for an import, so this one is withheld plain (#492's
    review round 1, M5; #493).
    """
    def fault(monkeypatch):
        def broken(*args, **kwargs):
            raise AttributeError(f"{SECRET_URL} has no attribute", name="not_a_module")

        monkeypatch.setattr(module, name, broken)
    return fault


def _settings_unreadable(monkeypatch):
    """
    A set-up fault: the gate raises the way it really can, from the settings
    (#451's review round 1, N1; ``test_db_socket``'s ``_raise_from_the_settings``
    says why). Replacing ``is_enabled`` instead left the redactor reading
    settings, and pinned a message no real run can log.
    """
    def unreadable():
        raise RuntimeError("settings defect")

    monkeypatch.setattr(engine_module, "registered", lambda: SimpleNamespace(project="a-project", db_url=unreadable))


def _raises(module, name: str):
    """A set-up fault that is not an import: ``module.name`` raises when called."""
    def fault(monkeypatch):
        def broken():
            raise RuntimeError(f"{name} defect")

        monkeypatch.setattr(module, name, broken)
    return fault


def _engine_cannot_import(monkeypatch):
    """
    A set-up fault: ``ai_common.call_log.engine`` cannot import, a stand-in for a storage
    layer that cannot. Not what a broken SQLAlchemy logs, which names
    ``sqlalchemy`` (review round 3, N11): that module is loaded in this
    process for good, so the module above it is broken in its place, and the
    warning's shape — withheld, with a module named — is what is pinned.
    ``from ai_common.call_log import engine`` reads the package's
    attribute before ``sys.modules``, so both are taken away.
    """
    monkeypatch.delattr(db_package, "engine")
    monkeypatch.setitem(sys.modules, "ai_common.call_log.engine", None)


# Every step of `_set_up_run` that can fail, in the order it runs, with the
# warning each one logs (review round 2, N9). The first is the first statement
# inside the `try`, so a gate lowered anywhere but before it is driven by this
# table (review round 1, G2); each later one is a step the guard must cover.
SET_UP_FAULTS = {
    "context": (
        _cannot_import("ai_common.call_log.capture.context"),
        "Call log: setting up the run failed (ModuleNotFoundError: "
        "import of ai_common.call_log.capture.context halted; None in sys.modules).",
    ),
    "reset_run": (
        _raises(context_module, "reset_run"),
        "Call log: setting up the run failed (RuntimeError: reset_run defect).",
    ),
    "reset_forgotten": (
        _raises(context_module, "reset_forgotten"),
        "Call log: setting up the run failed (RuntimeError: reset_forgotten defect).",
    ),
    "ledger": (
        _cannot_import("ai_common.call_log.repos.ledger"),
        "Call log: setting up the run failed (ModuleNotFoundError: "
        "import of ai_common.call_log.repos.ledger halted; None in sys.modules).",
    ),
    "reset_ledger": (
        _raises(ledger_module, "reset_ledger"),
        "Call log: setting up the run failed (RuntimeError: reset_ledger defect).",
    ),
    "engine": (
        _engine_cannot_import,
        "Call log: setting up the run failed (ModuleNotFoundError: "
        "<message withheld: the redactor could not be loaded>; "
        "the import named ai_common.call_log.engine).",
    ),
    "gate": (
        _settings_unreadable,
        "Call log: setting up the run failed (RuntimeError: "
        "<message withheld: DB_URL unreadable, so it cannot be redacted>).",
    ),
}


@pytest.mark.parametrize("fault", list(SET_UP_FAULTS))
@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_seam_whose_entry_raises_runs_the_body_and_does_not_act_on_the_last_run(
    enabled, events, monkeypatch, caplog, flavour, fault
):
    """
    A set-up that raises is a call-log failure, and the call log never raises
    into a run (#451): the body runs, the verdict is ``False``, and one warning
    names the step. Before #451 this test pinned the raise.

    After an enabled lifecycle, the second one must not warm up, finish,
    sweep, report or dispose on the first one's state, whichever step fails:
    the gate is lowered before the first of them (review round 1, G2, whose
    mutant moved the lowering inside the ``try`` and stayed green while only
    the gate was driven). And no disabled line — a log that could not be set
    up is not one that was switched off.
    """
    inject, warning = SET_UP_FAULTS[fault]
    run_seam(flavour)
    events.clear()
    inject(monkeypatch)

    def body():
        events.append("body")
        assert seam.entered()

    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.run"):
        verdict = run_seam(flavour, body)

    assert verdict is False
    assert events == ["body"]
    assert [(r.levelname, r.getMessage()) for r in seam_records(caplog)] == [
        ("WARNING", warning),
    ]
    assert not seam.entered()


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_storage_layer_that_cannot_import_does_not_stop_the_body(
    enabled, events, monkeypatch, caplog, flavour
):
    """
    The case #451 was filed for: an entry point that makes no model call —
    ``generate_chunks``, ``golden_qa`` — must not depend on the storage layer
    importing. ``None`` in ``sys.modules`` makes the import raise, as a broken
    module would. HTTP is left exactly as it was, and on an enabled log, so
    that the absence of ``warm_up`` from the events is evidence and not the
    disabled log's own short cut.
    """
    monkeypatch.setitem(sys.modules, "ai_common.call_log.repos.ledger", None)

    def body():
        events.append("body")

    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.run"):
        verdict = run_seam(flavour, body)

    assert verdict is False
    assert events == ["body"]
    assert httpx.AsyncClient.send is ORIGINAL_ASYNC_SEND
    assert httpx.Client.send is ORIGINAL_SYNC_SEND
    assert [(r.levelname, r.getMessage()) for r in seam_records(caplog)] == [
        (
            "WARNING",
            "Call log: setting up the run failed (ModuleNotFoundError: "
            "import of ai_common.call_log.repos.ledger halted; None in sys.modules).",
        ),
    ]
    assert not seam.entered()


# What the guard's warning says when the redactor cannot load: the module, when
# the failure is an ImportError that names one, and nothing more otherwise.
WITHHELD_FAULTS = {
    "an import": (
        _cannot_import("ai_common.call_log.repos.ledger"),
        "Call log: setting up the run failed (ModuleNotFoundError: "
        "<message withheld: the redactor could not be loaded>; "
        "the import named ai_common.call_log.repos.ledger).",
    ),
    "not an import": (
        _raises(context_module, "reset_run"),
        "Call log: setting up the run failed (RuntimeError: "
        "<message withheld: the redactor could not be loaded>).",
    ),
    "a plain ImportError": (
        _raises_import_error(context_module, "reset_run", "ai_common.call_log.models"),
        "Call log: setting up the run failed (ImportError: "
        "<message withheld: the redactor could not be loaded>; "
        "the import named ai_common.call_log.models).",
    ),
    "an ImportError naming no module": (
        _raises_import_error(context_module, "reset_run", None),
        "Call log: setting up the run failed (ImportError: "
        "<message withheld: the redactor could not be loaded>).",
    ),
    # Since Python 3.10 an `AttributeError` carries `.name`, and it names no
    # module (#493).
    "a .name that is not an import's": (
        _raises_attribute_error_naming(context_module, "reset_run"),
        "Call log: setting up the run failed (AttributeError: "
        "<message withheld: the redactor could not be loaded>).",
    ),
    # The three steps of naming the module can each raise (#563): reading
    # `.name`, testing its truth, and formatting it into the line.
    "a .name that cannot be read": (
        _raises_an_import_error_with_no_readable_name(context_module, "reset_run"),
        "Call log: setting up the run failed (_UnreadableNameError: "
        "<message withheld: the redactor could not be loaded>).",
    ),
    "a .name whose truth cannot be tested": (
        _raises_import_error(context_module, "reset_run", _UntestableName()),
        "Call log: setting up the run failed (ImportError: "
        "<message withheld: the redactor could not be loaded>).",
    ),
    "a .name that cannot be formatted": (
        _raises_import_error(context_module, "reset_run", _UnformattableName()),
        "Call log: setting up the run failed (ImportError: "
        "<message withheld: the redactor could not be loaded>).",
    ),
}


@pytest.mark.parametrize("fault", list(WITHHELD_FAULTS))
@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_redactor_that_cannot_import_withholds_the_message_and_never_raises(
    enabled, events, monkeypatch, caplog, flavour, fault
):
    """
    The guard's own warning redacts through ``ai_common.call_log.engine``, so a storage
    layer that cannot import can take the redactor down with it (#451). The
    warning still names the step and the exception's class, and withholds the
    message, which may quote ``DB_URL`` and cannot be redacted (#449's reason).
    An ``ImportError`` that names a module has it said as well: a module's name
    cannot quote the URL and is the one thing #451's own case needs (review
    round 1, N4).
    """
    inject, warning = WITHHELD_FAULTS[fault]
    inject(monkeypatch)
    # ``ai_common.call_log.engine`` fails only the redactor's import: the set-up's own
    # ``from ai_common.call_log import engine`` is answered from the package's attribute
    # and never consults ``sys.modules`` — which is also why a second fault is
    # needed, since this one alone fails nothing.
    monkeypatch.setitem(sys.modules, "ai_common.call_log.engine", None)

    def body():
        events.append("body")

    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.run"):
        verdict = run_seam(flavour, body)

    assert verdict is False
    assert events == ["body"]
    assert [(r.levelname, r.getMessage()) for r in seam_records(caplog)] == [
        ("WARNING", warning),
    ]
    assert not seam.entered()


# A redactor that raises, at its call or at its import, and what the line then
# says in the message's place.
RAISING_REDACTORS = {
    "its call": (_redactor_raises, "<message withheld: the redactor raised>"),
    "its import": (_redactor_import_raises, "<message withheld: the redactor could not be loaded>"),
}


@pytest.mark.parametrize("redactor", list(RAISING_REDACTORS))
@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_redactor_that_raises_withholds_the_message_and_never_raises(
    enabled, events, monkeypatch, caplog, flavour, redactor
):
    """
    #493: only the redactor's import was driven, so moving its call out of the
    guard stayed green. A redactor whose call raises is not said to be one that
    could not be loaded, because it did load. Both faults raise
    ``UnforeseenError``, so neither guard can be narrowed to the failure
    expected of it.
    """
    break_redactor, withheld = RAISING_REDACTORS[redactor]
    _raises(context_module, "reset_run")(monkeypatch)
    break_redactor(monkeypatch)

    def body():
        events.append("body")

    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.run"):
        verdict = run_seam(flavour, body)

    assert verdict is False
    assert events == ["body"]
    assert [(r.levelname, r.getMessage()) for r in seam_records(caplog)] == [
        ("WARNING", f"Call log: setting up the run failed (RuntimeError: {withheld})."),
    ]
    assert SECRET_URL not in caplog.text
    assert not seam.entered()


# What the body reads after the set-up failed at each step: RUN's row and
# match count, both forgotten-context registers' totals, the ledger's attempts.
# A ledger that cannot import cannot be reset, and nothing writes through it.
FRESH_AFTER = {
    "ledger": (False, 0, 0, 0, 1),
    "gate": (False, 0, 0, 0, 0),
}


@pytest.mark.parametrize("fault", list(FRESH_AFTER))
@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_set_up_that_fails_still_leaves_every_register_it_reached_fresh(
    enabled, events, monkeypatch, flavour, fault
):
    """
    Each register is counted into after a later set-up step fails, so each must
    be reset before that step is tried (#451's self-review; review round 1, G2).
    An earlier lifecycle can leave the socket patch on, and the patch writes
    under ``RUN`` and counts a raising gate into the ledger; ``stage_call``
    counts into the forgotten registers whether or not a row is written. A
    stale ``RUN`` puts the body's attempts under the last lifecycle's run row; a
    stale ledger or register swallows the first-of-its-kind warning. The body
    reads them as those writers would.
    """
    def first_body():
        a_run_that_wrote(matched=1, unmatched=0, written=1)
        UNATTRIBUTED.observe("A", forgotten=True)
        UNDECLARED_DEADLINES.observe("A", forgotten=True)

    run_seam(flavour, first_body)
    SET_UP_FAULTS[fault][0](monkeypatch)

    seen = []
    run_seam(flavour, lambda: seen.append((
        RUN.written, RUN.seam_matched,
        UNATTRIBUTED.total(), UNDECLARED_DEADLINES.total(),
        LEDGER.attempted,
    )))

    assert seen == [FRESH_AFTER[fault]]


class _ModelThatAnswers:
    """A runnable that records being invoked and answers ``"the answer"``."""

    def __init__(self, events):
        self._events = events

    def invoke(self, prompt):
        self._events.append("model")
        return {"raw": None, "parsed": "the answer", "parsing_error": None}

    async def ainvoke(self, prompt):
        return self.invoke(prompt)


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_body_that_calls_a_model_runs_it_unlogged_when_the_storage_layer_is_broken(
    enabled, events, monkeypatch, caplog, flavour
):
    """
    The seam's guard (#451) and the wrappers' (#491) together, over one broken
    storage layer: the seam warns and runs the body, the body does its work,
    and its model call is made, warns and returns the model's answer. Between
    the two issues the call raised instead, after the body's work was done.

    ``ai_common.call_log.capture.context`` is the module broken because the set-up and both
    wrappers import it by name, so it fails both whatever this process has
    already imported.
    """
    monkeypatch.setitem(sys.modules, "ai_common.call_log.capture.context", None)
    model = _ModelThatAnswers(events)

    def sync_main():
        with seam.call_log_run_sync() as verdict:
            events.append(("work", verdict))
            return llm_call_sync(model, "the prompt", model_params={"model": "m"})

    async def async_main():
        async with seam.call_log_run() as verdict:
            events.append(("work", verdict))
            return await llm_call(model, "the prompt", model_params={"model": "m"})

    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.run"):
        response = sync_main() if flavour == "sync" else asyncio.run(async_main())

    assert response.value == "the answer"
    assert events == [("work", False), "model"]
    assert [(r.levelname, r.getMessage()) for r in seam_records(caplog)] == [
        (
            "WARNING",
            "Call log: setting up the run failed (ModuleNotFoundError: "
            "import of ai_common.call_log.capture.context halted; None in sys.modules).",
        ),
        (
            "WARNING",
            "Call log: setting up a model call's row failed (ModuleNotFoundError: "
            "import of ai_common.call_log.capture.context halted; None in sys.modules).",
        ),
    ]
    assert not seam.entered()


# --------------------------------------------------------------------------
# The exit hook reaches the enrichment sweep (#436)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_the_exit_hook_runs_one_sweep_pass_on_the_flavours_repository(monkeypatch, flavour):
    """
    The hook, unreplaced: the async seam sweeps through ``AsyncCallLog`` and an
    awaited sweep, the sync one through ``SyncCallLog``. One pass at exit,
    because an exit is not where a backlog is cleared; the standalone command
    is. That the hook runs on a normal exit only is the lifecycle tests' above.
    Under the exit budget of 45 s (#468), so a slow generation endpoint cannot
    hold the exit.
    """
    from ai_common.call_log import sweep

    calls = []

    async def sweep_async(log, *, passes, budget):
        calls.append((type(log).__name__, passes, budget))

    def sweep_sync(log, *, passes, budget):
        calls.append((type(log).__name__, passes, budget))

    monkeypatch.setattr(sweep, "sweep_async", sweep_async)
    monkeypatch.setattr(sweep, "sweep_sync", sweep_sync)

    if flavour == "async":
        asyncio.run(seam._sweep_async())
    else:
        seam._sweep_sync()

    assert calls == [("AsyncCallLog" if flavour == "async" else "SyncCallLog", 1, 45.0)]


# --------------------------------------------------------------------------
# The exit sweep's fetches are quiet (#466)
# --------------------------------------------------------------------------


@pytest.fixture
def swept_for_real(enabled, monkeypatch):
    """
    The real exit sweep in place of ``enabled``'s recorder, over three young
    rows the generation endpoint answers with its own 404, and an application's
    console handler at INFO on a stream the test reads. Every client the sweep or the
    body builds is answered by ``endpoint`` at its default transport; the key
    is a literal. ``httpx`` starts at NOTSET, the level nothing configured gives
    it, unless a test sets another.
    """
    def endpoint(request: httpx.Request) -> httpx.Response:
        if request.url.host == "openrouter.ai":
            gid = request.url.params["id"]
            return httpx.Response(
                404, json={"error": {"message": f"Generation {gid} not found", "code": 404}}
            )
        return httpx.Response(200, json={})

    rows = [
        (uuid.UUID(f"aaaaaaaa-0000-4000-8000-00000000000{n}"), f"gen-{n}", False)
        for n in (1, 2, 3)
    ]

    class Log:
        def pending_enrichment(self, llm_server, *, limit):
            return rows

        def newest_pending(self, llm_server):
            return None

        def enrich_attempts(self, writes):
            return EnrichmentLanded(len(writes))

    class AsyncLog(Log):
        async def pending_enrichment(self, llm_server, *, limit):
            return rows

        async def newest_pending(self, llm_server):
            return None

        async def enrich_attempts(self, writes):
            return EnrichmentLanded(len(writes))

    async def handle_async(self, request):
        return endpoint(request)

    from ai_common.call_log import repos, sweep

    monkeypatch.setattr(seam, "_sweep_async", REAL_SWEEP_ASYNC)
    monkeypatch.setattr(seam, "_sweep_sync", REAL_SWEEP_SYNC)
    monkeypatch.setattr(repos, "SyncCallLog", Log)
    monkeypatch.setattr(repos, "AsyncCallLog", AsyncLog)
    monkeypatch.setattr(sweep, "_api_key", lambda: "sk-or-test-key")
    # At the default transport, so the client classes stay the ones the
    # socket patch installs on.
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, r: endpoint(r))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async)

    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    httpx_logger = logging.getLogger("httpx")
    httpx_level = httpx_logger.level
    httpx_logger.setLevel(0)
    stream = io.StringIO()
    root.handlers.clear()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    )
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    yield stream
    root.handlers.clear()
    root.handlers.extend(handlers)
    root.setLevel(level)
    httpx_logger.setLevel(httpx_level)


def messages(stream: io.StringIO) -> list[str]:
    """Each line the handler wrote, without its time and level: ``HH:MM:SS LEVEL   ``."""
    return [line[17:] for line in stream.getvalue().splitlines()]


@pytest.mark.parametrize("before", [0, 20])
@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_the_exit_sweep_prints_no_request_line_and_the_body_still_does(
    swept_for_real, flavour, before
):
    """
    #466: three fetches at exit printed three ``HTTP Request:`` lines between
    the entry point's output and the exit report. Now the body's own request
    line is there, the sweep's are not, and the sweep's report and the seam's
    report are as they were. ``httpx`` is back afterwards at the level it
    started at: NOTSET (0), or INFO (20) as somebody set it.
    """
    logging.getLogger("httpx").setLevel(before)

    def body():
        with httpx.Client() as client:
            client.get("https://example.test/body")

    run_seam(flavour, body)

    assert messages(swept_for_real) == [
        'HTTP Request: GET https://example.test/body "HTTP/1.1 200 OK"',
        "Enrichment sweep: 3 fetched in 1 pass — 0 found, 0 absent, 0 unreachable, "
        "3 deferred; 3 writes committed.",
        "Call log: nothing was written (no writes were attempted).",
        "Call log seam: 0 requests matched, 1 passed through, 0 attempt rows written. "
        "The exit sweep's 3 fetches passed through besides.",
    ]
    assert logging.getLogger("httpx").level == before


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_exit_sweep_that_raises_is_logged_as_before_and_httpx_comes_back(
    swept_for_real, monkeypatch, flavour
):
    """
    The seam's guard still logs the sweep's failure under its own label, and
    the ``httpx`` level the sweep ran under — WARNING, seen from inside — is
    NOTSET again after it.
    """
    from ai_common.call_log import sweep

    seen = []

    def raises(log, *, passes, budget):
        seen.append(logging.getLogger("httpx").level)
        raise RuntimeError("the sweep raised")

    async def raises_async(log, *, passes, budget):
        raises(log, passes=passes, budget=budget)

    monkeypatch.setattr(sweep, "sweep_sync", raises)
    monkeypatch.setattr(sweep, "sweep_async", raises_async)

    run_seam(flavour)

    assert seen == [30]
    assert logging.getLogger("httpx").level == 0
    assert messages(swept_for_real)[0] == (
        "Call log: the enrichment sweep failed (RuntimeError: the sweep raised)."
    )


# --------------------------------------------------------------------------
# An interrupted exit (#526): counted once, reported, and still raised
# --------------------------------------------------------------------------

INTERRUPTS = {"async": asyncio.CancelledError, "sync": KeyboardInterrupt}
INTERRUPTED_FINISH = {
    "async": "Call log: 0 of 1 writes landed; 1 failed (1× CancelledError).",
    "sync": "Call log: 0 of 1 writes landed; 1 failed (1× KeyboardInterrupt).",
}


def raised_by_seam(flavour: str, body=lambda: None):
    """What the seam raises, or ``None``; caught inside the loop, so it is the same object."""
    if flavour == "sync":
        try:
            run_seam("sync", body)
        except BaseException as exc:  # noqa: BLE001 — the test's own question
            return exc
        return None

    async def main():
        try:
            async with seam.call_log_run():
                body()
        except BaseException as exc:  # noqa: BLE001
            return exc
        return None

    return asyncio.run(main())


class _Raising:
    """An engine whose connection, or transaction, opens and raises at its first ``execute``."""

    def __init__(self, exc):
        self.exc = exc

    def connect(self):
        return self

    begin = connect

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def execution_options(self, **options):
        return self

    def execute(self, statement):
        raise self.exc


class _AsyncRaising(_Raising):
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def execution_options(self, **options):
        return self

    async def execute(self, statement):
        raise self.exc


def the_real_finish_raises(monkeypatch, exc) -> None:
    """The repository's own ``finish_run`` back in place of ``enabled``'s recorder, over ``exc``."""
    monkeypatch.setattr(call_log.AsyncCallLog, "finish_run", REAL_FINISH_ASYNC)
    monkeypatch.setattr(call_log.SyncCallLog, "finish_run", REAL_FINISH_SYNC)
    monkeypatch.setattr(engine_module, "get_async_engine", lambda: _AsyncRaising(exc))
    monkeypatch.setattr(engine_module, "get_sync_engine", lambda: _Raising(exc))


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_interrupted_finish_is_one_failed_write_in_the_exit_report(
    enabled, events, monkeypatch, caplog, flavour
):
    """
    A Ctrl-C during the finishing write printed a report that left out the
    write it interrupted. Driven through the real repository, so a count added
    there as well would show here as two. The interrupt ends the exit: no
    sweep, and the ``finally`` still reports and disposes.
    """
    interrupt = INTERRUPTS[flavour]()
    the_real_finish_raises(monkeypatch, interrupt)

    with caplog.at_level(logging.INFO):
        raised = raised_by_seam(flavour, lambda: a_run_that_wrote(matched=0, unmatched=0, written=0))

    assert raised is interrupt
    assert seam_records(caplog)[0].getMessage() == INTERRUPTED_FINISH[flavour]
    said = [r.getMessage() for r in caplog.records if r.name == "ai_common.call_log.repos.ledger"]
    assert [line.partition(" at ")[0] for line in said] == [
        "Call log write failed (run.finished_at)"
    ]
    assert events == ["warm_up", *DISPOSE[flavour]]
    assert not seam.entered()


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_finish_that_fails_without_an_interrupt_is_counted_once_and_not_raised(
    enabled, events, monkeypatch, caplog, flavour
):
    """The repository's count alone: the seam's is for what the repository does not take."""
    the_real_finish_raises(monkeypatch, OSError("connection reset"))

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        raised = raised_by_seam(flavour, lambda: a_run_that_wrote(matched=0, unmatched=0, written=0))

    assert raised is None
    assert seam_records(caplog)[0].getMessage() == (
        "Call log: 0 of 1 writes landed; 1 failed (1× OSError)."
    )
    assert "sweep" in events


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_ctrl_c_while_a_failed_finish_is_being_counted_is_counted_on_top_of_it(
    enabled, monkeypatch, caplog, flavour
):
    """
    A known miscount, pinned as it is and not as it should be (#550): one
    write, and two in the report. The repository has counted the failure when
    the Ctrl-C lands in the warning that says so, and the seam cannot see that.
    A fix changes this test's literal.
    """
    interrupt = KeyboardInterrupt()
    the_real_finish_raises(monkeypatch, OSError("connection reset"))
    real, said = ledger_module.logger.warning, []

    def interrupted_once(message, *args, **kwargs):
        said.append(message)
        if len(said) == 1:
            raise interrupt
        real(message, *args, **kwargs)

    monkeypatch.setattr(ledger_module.logger, "warning", interrupted_once)

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        assert raised_by_seam(
            flavour, lambda: a_run_that_wrote(matched=0, unmatched=0, written=0)
        ) is interrupt

    assert seam_records(caplog)[0].getMessage() == (
        "Call log: 0 of 2 writes landed; 2 failed (1× KeyboardInterrupt, 1× OSError)."
    )


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_finish_that_raises_past_the_repository_is_logged_and_not_counted(
    enabled, monkeypatch, caplog, flavour
):
    """An ``Exception`` out of ``finish_run`` keeps its path: the seam's guard logs it."""
    def broken(self, *args, **kwargs):
        raise RuntimeError("finish defect")

    monkeypatch.setattr(call_log.AsyncCallLog, "finish_run", broken)
    monkeypatch.setattr(call_log.SyncCallLog, "finish_run", broken)

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        assert raised_by_seam(
            flavour, lambda: a_run_that_wrote(matched=0, unmatched=0, written=0)
        ) is None

    assert [r.getMessage() for r in seam_records(caplog)][:2] == [
        "Call log: finishing the run failed (RuntimeError: finish defect).",
        "Call log: nothing was written (no writes were attempted).",
    ]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_interrupt_before_the_finishing_write_is_not_counted_as_one(
    enabled, monkeypatch, caplog, flavour
):
    """Computing the finish fields is not a write, so nothing was lost there."""
    interrupt = INTERRUPTS[flavour]()

    def interrupted():
        raise interrupt

    monkeypatch.setattr(seam, "_finish_fields", interrupted)

    with caplog.at_level(logging.INFO, logger="ai_common.call_log.run"):
        assert raised_by_seam(flavour) is interrupt

    assert seam_records(caplog)[0].getMessage() == (
        "Call log: nothing was written (no writes were attempted)."
    )


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_finish_count_that_fails_never_replaces_the_interrupt(
    enabled, monkeypatch, caplog, flavour
):
    interrupt = INTERRUPTS[flavour]()
    name = {"async": "CancelledError", "sync": "KeyboardInterrupt"}[flavour]
    the_real_finish_raises(monkeypatch, interrupt)

    def a_broken_count(self, exc, **kwargs):
        raise OSError("the ledger is broken")

    monkeypatch.setattr(ledger_module.WriteLedger, "record_failed", a_broken_count)

    with caplog.at_level(logging.INFO):
        assert raised_by_seam(
            flavour, lambda: a_run_that_wrote(matched=0, unmatched=0, written=0)
        ) is interrupt

    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert [e.partition("\n")[0] for e in errors] == [
        f"Call log: the run's finish was lost ({name}) and could not be counted (OSError), at:"
    ]


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_exit_sweep_interrupted_at_its_write_is_counted_once_across_the_layers(
    swept_for_real, monkeypatch, flavour
):
    """
    The real sweep over the real ``enrich_attempts``, whose engine raises. The
    repository counts the pass and the seam adds nothing, so the sweep's line
    reads one, and the run's line none.
    """
    from ai_common.call_log import repos

    interrupt = INTERRUPTS[flavour]()
    rows = [(uuid.UUID("aaaaaaaa-0000-4000-8000-000000000001"), "gen-1", False)]

    class SyncLog(call_log.SyncCallLog):
        def pending_enrichment(self, llm_server, *, limit):
            return rows

    class AsyncLog(call_log.AsyncCallLog):
        async def pending_enrichment(self, llm_server, *, limit):
            return rows

    monkeypatch.setattr(repos, "SyncCallLog", SyncLog)
    monkeypatch.setattr(repos, "AsyncCallLog", AsyncLog)
    monkeypatch.setattr(engine_module, "get_async_engine", lambda: _AsyncRaising(interrupt))
    monkeypatch.setattr(engine_module, "get_sync_engine", lambda: _Raising(interrupt))

    assert raised_by_seam(flavour) is interrupt

    ledger_lines = [m for m in messages(swept_for_real) if " landed" in m or "nothing was" in m]
    assert ledger_lines == [
        "Call log: nothing was written (no writes were attempted).",
        {
            "async": "Call log, the exit sweep: 0 of 1 writes landed; 1 failed (1× CancelledError).",
            "sync": "Call log, the exit sweep: 0 of 1 writes landed; 1 failed (1× KeyboardInterrupt).",
        }[flavour],
    ]
