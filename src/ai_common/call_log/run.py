"""
The entry-point seam: one ``with`` per process that owns the call log's run.

``async with call_log_run()`` for an entry point that runs ``asyncio.run``,
``with call_log_run_sync()`` for one that does not. Everything the call log
needs at the edges of a process happens here, and nowhere else (#12, #433):

- **Enter.** Logging is the seam's only output channel, and configuring it is the
  application's (#588): an application that leaves the root logger alone drops
  INFO, and the exit report with it. Only when the depth goes from 0 to 1, ``reset_run()`` and
  ``reset_ledger()`` — on entry and not on exit, so a second lifecycle in one
  process starts fresh and a test can still read the first one's ledger after
  the block; the two forgotten-context registers (#435) are reset with them. Then the warm-up. Then the socket patch is installed **if
  ``is_enabled()``**, unless the entry point passed ``capture_attempts=False``
  (below) — never on the warm-up's result, which is ``False`` both
  for *disabled* and for *enabled but unreachable*, and only the first
  justifies leaving the patch out: one transient failure at process start
  would otherwise disable attempt capture for the whole run while the ledger
  recovered and said nothing. When the log is disabled the seam installs
  nothing and logs one INFO line saying so — or one warning, when no settings
  were registered (#588) — and that is all the seam itself
  logs: HTTP is the caller's, unmodified.
- **Entering never raises past logging** (#451). Setting up the run — the
  storage layer's imports, the resets, ``is_enabled()`` and the settings it reads — is
  guarded the way every exit step is: on a failure the seam warns once, naming
  the step, yields ``False`` with nothing warmed up or installed, and does
  nothing at exit. No disabled line: a log that could not be set up was not
  switched off. Before #451 the failure propagated before ``main()`` ran, so an
  entry point that never calls a model — ``generate_chunks``, ``golden_qa`` —
  failed on a storage layer it does not use. **An entry point that does call a
  model runs too, unlogged** (#491): ``llm_call`` and ``llm_call_sync`` import
  the same storage layer and ask the same gate behind the same guard, so while
  the fault lasts each model call warns once, through :func:`_failed`, and is
  made. **The trade:** a paid run on a storage layer that stays broken goes to
  its end with no row, where before #451 it stopped before it began, and the
  warnings are all that says so. The
  yielded ``False`` does not: it is also what every clone with no ``DB_URL``
  gets, and the seam exposes nothing that tells the two apart, so an entry
  point that refused on it would refuse every unlogged run, not only a broken
  one (#451's review round 2).
  ``test_a_body_that_calls_a_model_runs_it_unlogged_when_the_storage_layer_is_broken``
  pins the pair. If the fault clears mid-run, the calls after it are logged,
  under a run this seam does not finish (#562, and the ``finally`` bullet
  below). The warm-up has a guard of its own: it asks
  the gate again, and an application whose settings are read anew each time can
  fail on the second reading. The application's logging setup is not
  guarded: it runs before the seam is entered (#588).
- **Normal exit.** ``finish_run`` only if the run row was written, stamping
  ``finished_at`` and the run's ``seam_matched`` / ``seam_unmatched``; then the
  enrichment sweep (:mod:`ai_common.call_log.sweep`, #436), one pass over the **project's**
  working set, so any of its processes' pending rows and not only this run's, under
  ``sweep.EXIT_BUDGET`` seconds of wall clock for its fetches (#468), which
  does not bound their name lookup (#518, ``ai_common.call_log.sweep``). It runs
  whatever warm-up said, for the reason the patch goes on whatever it said: an
  exit can come hours after a warm-up that failed once, and the database may be
  back by then. When it is not, the sweep's first read costs a connect timeout
  (which does not bound a lookup of the database's host, #573) and one ledger
  failure, beside the run's own write failures, and fetches nothing (#436's
  review round 4 asked; this is why). After
  ``finish_run`` and not before, so a Ctrl-C during the sweep still leaves a
  finished run. A Ctrl-C or a cancellation that lands in the finishing write,
  or in a read or a write pass of the sweep, propagates and is counted once,
  so the report below states it (#526): the finishing write's here
  (:func:`_counting_an_interrupted_finish`), the sweep's in the repository, to
  which the seam adds nothing. One that lands in the counting around them can
  be missed, or counted twice (#550, ``call_log``'s module docstring). The
  sweep's fetches pass through the socket, and its writes go through the run's
  ledger, so the exit report states both apart from the run's own —
  the run's *passed through* and its ``Call log:`` line are what the run did,
  as the stamped ``seam_unmatched`` is (#436's review round 5, C9). In the
  standalone sweep command the sweep is the run's body, so there the run's line
  is the sweep's work, as it should be. The counters
  are null when the patch never went on — opted out, or the install failed —
  because then nobody counted, and a 0 would say somebody had.
- **``finally``.** The run's ledger line, the exit sweep's ledger line when
  the sweep attempted a write or a read of it failed, and the seam counters'
  line — requests matched, passed through, attempt rows written, how many
  matched requests have no row, and how many of the exit sweep's fetches
  passed through besides, or, when the patch never went on, one line
  saying the socket was off in place of zeros — then the two forgotten-context
  lines, judge calls that named no case and judge calls that declared no outer
  deadline, by stage (#435), then dispose. Not on a disabled log, where
  nothing can have been attempted: every row writer gates on ``is_enabled()``.
  The two registers do not — ``stage_call`` counts whether or not a row will
  be written — but with no row written their counts describe no row, and the
  warning ``stage_call`` logs on each stage's first is what a disabled run
  shows. Nor after a set-up
  that failed (#451), where nothing is written either while the fault lasts, by
  another route: a storage layer that cannot import fails each writer's own
  import of it, and a gate that raises fails each writer's own gate — the wrappers warn
  and make the call unlogged (#491), and a socket patch an earlier lifecycle left
  on passes the request through untouched, counting a matched one's lost row
  and warning once. **Two cases are known that do write.** One is a reset that
  raised, and the resets are in-memory counters: then the gate was never asked,
  and on an enabled log the body's model calls, and a patch an earlier
  lifecycle left on, write rows that no exit finishes or reports — under the
  earlier lifecycle's run row, already finished, if the reset that raised was
  ``reset_run`` (review round 3, N13) — through an engine they build and no exit
  disposes, so its pool is held until the process ends. Accepted rather than
  acted on, because acting on a partial set-up would mean an exit that guesses
  which steps ran. The other is a fault that clears while the body runs, such as
  a setting that is corrected: every call tries the imports and the gate again,
  so the calls after it write rows that no exit finishes or reports, through an
  engine no exit disposes. What to do about that one is #562's.

**``finish_run`` is the normal path's and never the ``finally``'s.** A run with
no ``finished_at`` is a run that did not finish (``statements.finish_run``), and
a ``finally`` would stamp every crashed run as finished, so the query that
column exists for would return nothing. The report and dispose *are* in the
``finally``, so a Ctrl-C'd probe still reports and still returns its pooler
connections. The seam never swallows: the body's exception, ``SystemExit``
included, is re-raised. So an entry point calls ``sys.exit`` *after* the block,
or its run reads as unfinished, and parses its arguments *before* it (#462),
because argparse leaves by ``SystemExit`` too: inside the block, ``--help`` or
a refused flag waits for the warm-up and is followed by the report's lines.
No row is left unfinished by it today, since the run row is written at the
first call and a parse comes before any; the order does not lean on that, and
``tests/test_call_log_run_adoption.py`` holds it.

**Two context managers, not one that sniffs for a running loop.** The choice is
the entry point author's, and ``async with`` on the sync one (or ``with`` on the
async one) fails at the call site. A single name that picked its flavour from
``asyncio.get_running_loop()`` would make the wrong choice silent. The two
bodies differ by their ``await``s; the engine-free steps are shared functions.
The async seam must be *inside* the coroutine ``asyncio.run`` runs, because
``asyncio.run`` closes the loop before ``atexit`` handlers fire and
``dispose_async`` needs one.

**The async seam disposes both engines, the sync seam only its own.** The socket
writes through the engine matching the client it intercepts, so a sync client
inside an async run builds the sync engine too (:mod:`ai_common.call_log.capture.socket_patch`
says why that is accepted); disposing it is a blocking call at exit and costs
nothing when nothing was built. The converse cannot be done: an async engine
built inside a sync process was built on a loop of its own that is gone by now.

**Re-entry is a depth counter, not a boolean.** An install-once guard answers
"has this ever happened"; the seam needs "am I the outermost one right now". A
flag that is never lowered would make the second *sequential* seam in a process
— every test that enters it twice — a silent no-op. A nested seam warns, yields
the outer one's verdict and does nothing else: the outer lifecycle owns the run
boundary. **No lock**: the seam is entered by ``main()``, not by tasks or
threads, unlike ``LEDGER`` and ``RUN``'s counters, which every writer in the
process counts into.

**:func:`entered` is the seam's, not the installer's.** ``socket_patch.installed()``
answers "is the patch on", which a hand-rolled install satisfies while skipping
warm-up, ``finish_run`` and the report. ``build_structured_llm`` asks
:func:`entered`, and it is set whether or not the seam installs.

**The installer never uninstalls; the seam disposes.** After the outermost block
exits the patch stays live with no engine, and an HTTP call made after it would
build an engine lazily and leave it undisposed. Nothing runs model calls after
the seam in production — the seam wraps ``main()`` — and the one place a process
runs code after the block is the test suite, where ``is_enabled()`` is false and
the patch writes nothing. The asymmetry is considered, not overlooked.

**The seam's patch is the innermost wrapper of ``send``, which is right for a
probe that injects and wrong for a probe that measures.** It is installed before
``main()`` runs, so a probe that patches ``httpx`` for itself wraps *outside* it.
For a fault injector that is the order wanted: inside the recorder, the log would
record fabricated failures as real (``probe_retry_visibility``). For a probe whose
question is the wire it is the wrong one, because the patch has two side effects
on what such a probe reads: it writes ``X-OpenRouter-Metadata`` into the request,
and it awaits the attempt row's write before returning. Measured on
``probe_header_ab``'s baseline arm with the log forced on and the write stubbed to
sleep 0.5 s (#450, review round 1): the header on the wire, ``True`` against
``False`` with no patch, and 0.554 s of "wire latency" against 0.000 s. So an
entry point that measures the wire passes ``capture_attempts=False``: the seam
does everything else — the run, the report, dispose — and leaves the patch off,
saying so in one INFO line. A nested seam's argument is ignored, as the rest of a
nested seam is. It cannot take off a patch an earlier lifecycle in the same
process installed — the installer never uninstalls — so in that case it warns
that the patch stays on, and the counters are written because they were taken. Every entry point that patches ``send`` passes the argument
explicitly, either way, so the order is a decision and not an inheritance;
``tests/test_call_log_run_adoption.py`` holds that, and pins which two say
``False``.

**What is left in, stated rather than fixed.** An entry point's own whole-call
timer — ``probe_a2_panel``'s and ``probe_reasoning_channel``'s per-cell seconds,
``probe_panel_roster``'s, ``probe_wire_params``' — now includes one attempt-row
write per request when the log is enabled, as the first two already included the
call row's through :func:`~ai_common.call_log.call.llm_call`. Those columns are
informational, every cell pays the same write, and opting them out would turn
the attempt log off for most paid probe runs, which is what it exists to record.
How long a write takes against the pooler has not been measured: no seamed run
with ``DB_URL`` set has been made.

**Import cost: stdlib only.** The engine (SQLAlchemy), the repositories, the
capture context and the socket patch (``httpx``) are imported inside the
functions that use them, so importing this module — which ``build_structured_llm``
does to ask :func:`entered` — costs nothing. Guarded by
``test_importing_a_judge_stage_does_not_load_torch``.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from typing import AsyncIterator, Iterator

from ai_common.call_log.settings import registered

logger = logging.getLogger(__name__)

DISABLED_LINE = "Call log disabled (no DB_URL, or a test run) — capture not installed."
# A warning where the line above is no news: whoever enters the seam meant to log.
NOT_REGISTERED_LINE = (
    "Call log disabled: the application registered no settings "
    "(ai_common.call_log.settings.register) — capture not installed."
)
SOCKET_OFF_LINE = (
    "Call log seam: the socket patch was not installed, so no request was "
    "counted and no attempt row written."
)
ALREADY_ON_LINE = (
    "Call log: this entry point measures the wire, but an earlier seam in this "
    "process installed the socket patch, which cannot be taken off; it stays on "
    "and attempt rows are written."
)
WIRE_LINE = (
    "Call log: this entry point measures the wire, so the socket patch is left off "
    "and no llm_attempt row is written."
)

WITHHELD_NO_REDACTOR = "<message withheld: the redactor could not be loaded>"
WITHHELD_NO_REDACTOR_MODULE = (
    "<message withheld: the redactor could not be loaded>; the import named {name}"
)
WITHHELD_REDACTOR_RAISED = "<message withheld: the redactor raised>"

_DEPTH = 0
_VERDICT = False
_ENABLED = False
_COUNTING = False
# The ledger as it stood when the exit sweep began, or None when no sweep ran:
# the run's line is printed from it, and the sweep's writes and reads on a line
# of their own (#436's review round 5, C9; #440).
_BEFORE_SWEEP = None
_PASSED_BEFORE_SWEEP: int | None = None
SWEEP_LEDGER_LABEL = "Call log, the exit sweep"


def entered() -> bool:
    """Whether a seam is open in this process right now."""
    return _DEPTH > 0


def seam_counters_line(passed_before_sweep: int | None = None) -> str:
    """
    The seam counters' line of the exit report: what the socket saw against what
    landed. A matched request with no attempt row is stated as a number, because
    a gap a reader has to subtract for is a gap nobody notices.

    ``passed_before_sweep`` is the passed-through count when the exit sweep
    began: the run's, which is what ``llm_run.seam_unmatched`` stamps. The
    sweep's own fetches pass through the socket too, and are stated apart,
    for the ledger line's reason (#436's review round 5, C9).
    """
    from ai_common.call_log.capture.context import RUN

    matched = RUN.seam_matched
    written = RUN.attempts_written
    passed = RUN.seam_unmatched if passed_before_sweep is None else passed_before_sweep
    line = (
        f"Call log seam: {matched} requests matched, "
        f"{passed} passed through, {written} attempt rows written."
    )
    if written < matched:
        line += f" {matched - written} matched requests have no attempt row."
    swept = RUN.seam_unmatched - passed
    if swept:
        line += f" The exit sweep's {swept} fetches passed through besides."
    return line


def _enter() -> bool:
    """
    The engine-free half of entering: the depth. Returns whether
    this is the outermost seam. A nested one warns and touches nothing.
    """
    global _DEPTH
    outermost = _DEPTH == 0
    if not outermost:
        logger.warning(
            "call_log_run() entered inside an open seam; "
            "the outer one owns the run, and this one does nothing."
        )
    _DEPTH += 1
    return outermost


def _set_up_run() -> bool:
    """
    Make the run fresh and read the gate, guarded: whether the run was set up
    (#451). Outermost only. On ``False`` the seam warns once, naming the step,
    and yields ``False`` with nothing warmed up or installed, and its exit does
    nothing.

    The previous lifecycle's verdict and gate are lowered *first*, outside the
    ``try``, so that whatever below raises, the first import included, the
    ``finally`` that follows acts on this run's state — nothing — and not on the
    last run's. The registers are reset as soon as their module has imported,
    each before the next step is tried: ``RUN`` and the two forgotten-context
    registers before the ledger is imported, the ledger before the gate is
    asked. Each is still counted into after a later step fails. An earlier
    lifecycle may have left the socket patch on, and it writes attempt rows
    under ``RUN`` and counts a raising gate into the ledger; ``stage_call``
    counts into the forgotten registers whether or not a row is written. A
    stale ``RUN`` would put this run's attempts under the last run's row, and a
    stale ledger or forgotten register swallows the first-of-its-kind warning,
    which is all a failed set-up shows of either (#451's self-review, and
    review round 1).

    **Labelled "setting up", not "opening", though #451 suggested the latter**:
    elsewhere *opening the run* is writing its ``llm_run`` row (the recorder,
    ``pin_read``), which this step never does, and a warning that said so would
    send a reader to the database for a fault in an import.
    """
    global _VERDICT, _ENABLED, _BEFORE_SWEEP, _PASSED_BEFORE_SWEEP
    _VERDICT = _ENABLED = False
    _BEFORE_SWEEP = _PASSED_BEFORE_SWEEP = None
    try:
        from ai_common.call_log.capture.context import reset_run, reset_forgotten

        reset_run()
        reset_forgotten()
        from ai_common.call_log.repos.ledger import reset_ledger

        reset_ledger()
        from ai_common.call_log import engine as engine_module

        _ENABLED = engine_module.is_enabled()
    except Exception as exc:  # noqa: BLE001 — the log never raises into a run
        _failed("setting up the run", exc)
        return False
    return True


def _install(enabled: bool, capture_attempts: bool) -> None:
    """
    Install the socket patch on an enabled log, unless the entry point measures
    the wire; otherwise say why it is off. Then record whether the patch is on,
    because only then are the seam counters being taken: a run whose patch never
    went on writes them as null and reports the socket as off, never as zeros.

    **Whether it is on, not whether this call put it there**, and asked after
    the ``try``, so a failed install is answered too: an earlier lifecycle in
    the process may have left the patch on, and then the counters are taken
    whatever this one did. ``_COUNTING`` is read only on an enabled log, and on
    that path this is the one place that assigns it, every time — which is why
    ``_set_up_run`` does not lower it: a reset nothing can read is a line no test
    can tell from its absence.
    """
    global _COUNTING
    if not enabled:
        if registered() is None:
            logger.warning(NOT_REGISTERED_LINE)
        else:
            logger.info(DISABLED_LINE)
        return
    try:
        from ai_common.call_log.capture import socket_patch

        if capture_attempts:
            socket_patch.install()
        elif socket_patch.installed():
            logger.warning(ALREADY_ON_LINE)
        else:
            logger.info(WIRE_LINE)
    except Exception as exc:  # noqa: BLE001 — the log never raises into a run
        _failed("installing the socket patch", exc)
    _COUNTING = _patch_on()


def _patch_on() -> bool:
    """
    Whether the socket patch is on. ``False`` if even asking fails, which can
    only follow an install that failed the same way and was logged just above.
    """
    try:
        from ai_common.call_log.capture import socket_patch

        return socket_patch.installed()
    except Exception:  # noqa: BLE001 — the log never raises into a run
        return False


def _report() -> None:
    """
    At INFO: the run's ledger line, the exit sweep's ledger line when it has
    news (below), the seam counters' line — or, when the patch never went on,
    the line saying so in place of counters nobody took — then the two
    forgotten-context registers' lines (#21, #435): judge calls made
    with no case set, and judge calls made under no declared outer deadline,
    by stage. Only when the application's adapter observed any call: one that has
    no such adapter would be told of judge calls it does not make. Lines of their own, because the ledger's says whether the rows
    landed and these whether they say what they claim; a reader of one must
    not take it as covering the other.

    **The ledger's line is the run's own writes and reads**; its writes are
    what to set against the run's row count (design §*Known gaps*), and its
    reads have no row to be set against (#440). The exit sweep writes through the same ledger, so
    its writes — any process's pending rows, a set-aside row's refusal on every
    exit — are printed apart, on a line labelled as the sweep's and only when
    it attempted any (#436's review round 5, C9). Until then a run that wrote
    nothing reported the sweep's four writes and one failure as its own.

    **Or when its working-set read failed** (#440). That failure was counted as
    a write, so it reached this line; counted as a read it must still reach
    it, or a sweep that could not read the database would leave no line at
    all. A read that ran is no news — the sweep reads its working set on
    every normal exit of an enabled outermost seam that has an
    ``OPENROUTER_API_KEY`` (``sweep_sync`` and ``sweep_async`` return before
    reading without one, and an exit by exception does not sweep) — so it
    alone prints nothing, as before. The line carries the sweep's reads as
    well as its writes, so the label names the sweep and not its writes.
    """
    from ai_common.call_log.capture.context import UNATTRIBUTED, UNDECLARED_DEADLINES
    from ai_common.call_log.repos.ledger import LEDGER

    if _BEFORE_SWEEP is None:
        logger.info(LEDGER.report())
    else:
        logger.info(_BEFORE_SWEEP.report())
        swept = LEDGER.since(_BEFORE_SWEEP)
        if swept.attempted or swept.reads_failed:
            logger.info(swept.report(SWEEP_LEDGER_LABEL))
    logger.info(seam_counters_line(_PASSED_BEFORE_SWEEP) if _COUNTING else SOCKET_OFF_LINE)
    for register in (UNATTRIBUTED, UNDECLARED_DEADLINES):
        if register.total():
            logger.info(register.report())


def _failed(what: str, exc: Exception) -> None:
    """
    A step of the seam failed: say so, redacted, and let the run go on. Also
    how ``llm_call`` and ``llm_call_sync`` say that a call's own set-up failed
    (#491), so the one redaction path that survives a broken storage layer is
    written once for both.

    **Never raises, and so imports and calls the redactor inside guards**
    (#451), and reads ``exc.name`` inside one. The redactor is
    ``ai_common.call_log.engine``'s, and the failure being reported can be that module
    failing to import; unguarded, the warning would raise out of the ``except``
    that called it. Where there is no redacted text the message is withheld, for
    :func:`~ai_common.call_log.engine.redact`'s own reason when it cannot read settings: a
    message that may quote ``DB_URL`` cannot be let through unredacted. The step
    and the exception's class are still named.

    **Two guards, so the line says which failed** (#493): a redactor that could
    not be imported, and one that was imported and raised. ``redact`` withholds
    what it cannot render rather than raising, so only a defect in it reaches
    the second guard. With one guard over both, the line said the redactor could
    not be loaded when it had loaded.

    For an ``ImportError`` the first also names ``exc.name`` (#451's review
    round 1, N4), worded as the module the failing import named, because that
    is all it is: the module that could not load for a ``ModuleNotFoundError``,
    but for ``from m import x`` with no ``x`` it is ``m``, which loaded (review
    round 3, N12). That is #451's own case, it is a module's name and cannot
    quote the URL, and without it the warning says an import failed and not
    which. An ``AttributeError`` carries a ``.name`` too, and it names no
    module.

    **Naming the module is guarded as one step** (#563): reading ``.name``,
    testing its truth and formatting it into the line each run code belonging to
    the exception or to the object it names, and a guard on the read alone lets
    a plain ``ImportError`` with an unprintable ``name`` through. A name that
    cannot be had is left out, and the line says only that the redactor could
    not be loaded.
    """
    try:
        from ai_common.call_log.engine import redact
    except Exception:  # noqa: BLE001 — a failure path's helper; see above
        # One guard over the read, the truth test and the format: each runs
        # code that belongs to the exception or to its `.name` (#563).
        try:
            name = getattr(exc, "name", None) if isinstance(exc, ImportError) else None
            detail = (
                WITHHELD_NO_REDACTOR_MODULE.format(name=name) if name else WITHHELD_NO_REDACTOR
            )
        except Exception:  # noqa: BLE001 — a failure path's helper; see above
            detail = WITHHELD_NO_REDACTOR
    else:
        try:
            detail = redact(exc)
        except Exception:  # noqa: BLE001 — a failure path's helper; see above
            detail = WITHHELD_REDACTOR_RAISED
    logger.warning("Call log: %s failed (%s: %s).", what, type(exc).__name__, detail)


def _finish_fields() -> dict | None:
    """
    ``finish_run``'s arguments, or ``None`` when no run row was written. The
    seam counters are ``None`` — written as null — when the patch never went on.
    """
    from ai_common.call_log.capture.context import RUN

    if not RUN.written:
        return None
    return {
        "run_id": RUN.row().run_id,
        "finished_at": datetime.now(timezone.utc),
        "seam_matched": RUN.seam_matched if _COUNTING else None,
        "seam_unmatched": RUN.seam_unmatched if _COUNTING else None,
    }


def _report_and_dispose_sync() -> None:
    """
    The ``finally`` steps both seams share: the report, then the sync engine.
    Each is guarded alone, so a failing report costs the report and not the
    dispose after it.
    """
    from ai_common.call_log import engine as engine_module

    for what, step in (
        ("the exit report", _report),
        ("disposing the sync engine", engine_module.dispose_sync),
    ):
        try:
            step()
        except Exception as exc:  # noqa: BLE001 — the log never raises into a run
            _failed(what, exc)


def _mark_sweep() -> None:
    """Snapshot the ledger and the passed-through count before the exit sweep adds to them."""
    global _BEFORE_SWEEP, _PASSED_BEFORE_SWEEP
    from ai_common.call_log.capture.context import RUN
    from ai_common.call_log.repos.ledger import LEDGER

    _BEFORE_SWEEP = LEDGER.snapshot()
    _PASSED_BEFORE_SWEEP = RUN.seam_unmatched


async def _sweep_async() -> None:
    """
    The exit sweep (#436): ``EXIT_PASSES`` passes of :mod:`ai_common.call_log.sweep`
    through the judge path's repository, under ``EXIT_BUDGET`` seconds of
    wall clock (#468), so that a slow generation endpoint does not hold the
    exit; what it does not reach is the standalone command's. A stalled name
    lookup can still hold it, and so can a trickling response on the sync path
    (``ai_common.call_log.sweep``, its two trades, #518). Imported here, so importing the
    seam loads neither ``httpx`` nor SQLAlchemy.

    Under :func:`~ai_common.call_log.quiet.quiet_httpx` (#466): ``httpx``'s line per
    fetch would land between the entry point's output and the exit report,
    one for each row the pass asks about and one for each control fetch. The
    body has returned by here, so the requests it made and waited for keep
    their line; one made during the sweep by a task or thread it left running
    loses it, since the logger is the process's.
    """
    from ai_common.call_log import sweep
    from ai_common.call_log.repos import AsyncCallLog
    from ai_common.call_log.quiet import quiet_httpx

    with quiet_httpx():
        await sweep.sweep_async(
            AsyncCallLog(), passes=sweep.EXIT_PASSES, budget=sweep.EXIT_BUDGET
        )


def _sweep_sync() -> None:
    """The exit sweep, through the product path's repository. See :func:`_sweep_async`."""
    from ai_common.call_log import sweep
    from ai_common.call_log.repos import SyncCallLog
    from ai_common.call_log.quiet import quiet_httpx

    with quiet_httpx():
        sweep.sweep_sync(SyncCallLog(), passes=sweep.EXIT_PASSES, budget=sweep.EXIT_BUDGET)


@contextmanager
def _counting_an_interrupted_finish() -> Iterator[None]:
    """
    Around the ``finish_run`` write and nothing else: a ``BaseException`` that
    interrupts it is counted as one failed write and goes on (#526). One
    definition for both seams, since it holds no ``await``.

    Here and not in the repository, whose ``_write`` leaves an interrupted row
    to its caller so that no attempt is counted twice (``call_log``'s module
    docstring); this is that write's only caller. Without it a Ctrl-C during
    the finish printed a report that left out the write it interrupted. **Counted
    as failed whether or not the row was updated**: the interrupt may land after
    the server applied it, and an outcome nobody can confirm must not read clean
    (#465's trade). An ``Exception`` is not this function's: the repository
    counts it, and one that escapes it is the caller's guard's to log.

    **Counted twice in one case** (#550): a Ctrl-C that lands while the
    repository is counting the finish's own outcome, the warning of a failed
    one included, is counted here on top of it, two writes for the one made.
    Accepted: telling the two apart would need the ledger's counts compared
    across the write, which another thread's write also moves, and the report
    errs towards saying more was lost.
    """
    try:
        yield
    except Exception:
        raise
    except BaseException as interrupt:
        from ai_common.call_log.counting import count_failed_write

        count_failed_write(interrupt, what="run.finished_at", lost="the run's finish")
        raise


@asynccontextmanager
async def call_log_run(*, capture_attempts: bool = True) -> AsyncIterator[bool]:
    """
    The seam for an ``asyncio.run`` entry point. Yields the warm-up verdict.

    ``capture_attempts=False`` leaves the socket patch off, for an entry point
    whose own wrapper of ``send`` measures the wire (module docstring).

    ``True`` means the log connected. ``False`` collapses three states —
    *disabled*, *enabled but unreachable*, and *not set up* (#451: the storage
    layer did not import, or the gate raised) — into the one a caller deciding
    whether to run unlogged cares about: no rows, but for the one case the
    module docstring's ``finally`` paragraph names. It is not "unreachable";
    the install is gated on ``is_enabled()`` and a ``False`` here does not mean
    no patch.
    """
    global _DEPTH, _VERDICT
    outermost = _enter()
    try:
        if outermost and _set_up_run():
            from ai_common.call_log import engine as engine_module

            try:
                _VERDICT = await engine_module.warm_up_async()
            except Exception as exc:  # noqa: BLE001 — the log never raises into a run
                _failed("warming up", exc)
            _install(_ENABLED, capture_attempts)
        yield _VERDICT
        if outermost and _ENABLED:
            # Only a normal exit reaches here; an exception in the body was
            # raised at the `yield`. Guarded, so a defect in finishing never
            # turns a run that succeeded into one that raised.
            try:
                fields = _finish_fields()
                if fields is not None:
                    from ai_common.call_log.repos import AsyncCallLog

                    with _counting_an_interrupted_finish():
                        await AsyncCallLog().finish_run(**fields)
            except Exception as exc:  # noqa: BLE001
                _failed("finishing the run", exc)
            # Its own guard and its own label: a sweep that raises is not the
            # run failing to finish, and a finish that raised still sweeps.
            try:
                _mark_sweep()
                await _sweep_async()
            except Exception as exc:  # noqa: BLE001
                _failed("the enrichment sweep", exc)
    finally:
        try:
            if outermost and _ENABLED:
                from ai_common.call_log import engine as engine_module

                _report_and_dispose_sync()
                try:
                    await engine_module.dispose_async()
                except Exception as exc:  # noqa: BLE001
                    _failed("disposing the async engine", exc)
        finally:
            _DEPTH -= 1


@contextmanager
def call_log_run_sync(*, capture_attempts: bool = True) -> Iterator[bool]:
    """The seam for a synchronous entry point. See :func:`call_log_run`."""
    global _DEPTH, _VERDICT
    outermost = _enter()
    try:
        if outermost and _set_up_run():
            from ai_common.call_log import engine as engine_module

            try:
                _VERDICT = engine_module.warm_up_sync()
            except Exception as exc:  # noqa: BLE001 — the log never raises into a run
                _failed("warming up", exc)
            _install(_ENABLED, capture_attempts)
        yield _VERDICT
        if outermost and _ENABLED:
            # See `call_log_run`: a normal exit only, and guarded.
            try:
                fields = _finish_fields()
                if fields is not None:
                    from ai_common.call_log.repos import SyncCallLog

                    with _counting_an_interrupted_finish():
                        SyncCallLog().finish_run(**fields)
            except Exception as exc:  # noqa: BLE001
                _failed("finishing the run", exc)
            try:
                _mark_sweep()
                _sweep_sync()
            except Exception as exc:  # noqa: BLE001
                _failed("the enrichment sweep", exc)
    finally:
        try:
            if outermost and _ENABLED:
                _report_and_dispose_sync()
        finally:
            _DEPTH -= 1
