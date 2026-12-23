"""
The count of writes that landed and did not, and of reads that ran and did not.

Design §Failure policy has two rules in deliberate tension. **A logging failure
must never fail a judged call** — the judgement is the valuable output and the
row is bookkeeping, so the repositories catch and do not raise. **A logging
failure must never be silent** — an instrument that quietly drops records is the
same defect class as every other finding this project made in August, so the
misses are counted and reported.

This module is the second rule. Without it the first one is just a bare
``except`` and the log becomes an instrument that reports 100% coverage of
whatever happened to get through.

**It counts what was attempted, so a row lost before that is outside it.** A
model call whose wrapper could not import the recorder is one such (#491): the
report can read complete without its row, and the wrapper's warning, one per
call, is what says so (:mod:`ai_common.call_log.call`).

**Reads are counted apart from writes** (#440). The acceptance reads and the
sweep's working-set reads were booked through :meth:`WriteLedger.record_failed`,
so a process that only read, and had one read of seven fail, reported "0 of 1
writes landed; 1 failed" — a write lost that was never attempted, and no word of
the six reads that ran. A read now books itself through :meth:`~WriteLedger.record_read`
or :meth:`~WriteLedger.record_read_failed`, into counts of its own, and a failed
read's warning says *read*. One ledger and one line rather than a second
ledger: a second would need its own reset and its own line at the seam, and would
be a second module-level singleton open to the rebinding trap :meth:`~WriteLedger.reset`
documents. The class keeps its name, which is now narrower than what it counts:
it is exported, and named in the design doc and in docstrings that contrast it
with the seam's registers, and the rename is churn the fix does not need.

**A failed read is warned of every time, a failed write once per failure type**
(#546). One type covers unlike causes: git not knowing a commit and git timing
out are both ``ValueError``, and each needs a different response, so the second
must not fall silent behind the first. No read is made per model call, as one or
more writes are (:meth:`~WriteLedger.record_failed`). Bertan's call, 2026-12-23,
narrowing Departure 5 for reads; design §Failure policy says what it gives up,
the one read that can repeat many times in a run included.

**The report is per process, not per run.** It counts what this process
attempted, which is what a process can honestly claim; `llm_run` is a database
row and a run whose writes all failed has no row to attach a count to.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class WriteLedger:
    """
    Attempted, written, failed — and what the failures were — for writes, and
    the same for reads, kept apart: a read's failure never moves a write count,
    and a write's never moves a read count (#440).

    Mutable and shared, because the socket patch writes attempts from whatever
    thread httpx is on while the wrapper writes calls from the caller's. The
    lock guards a few integer increments in front of a network round trip and
    is not worth optimising away.
    """

    attempted: int = 0
    written: int = 0
    failed: int = 0
    # Failure type -> how many. Kept by type rather than as a list of messages
    # so that a database down for a whole run costs one dictionary entry rather
    # than 150 stored strings.
    failures: dict[str, int] = field(default_factory=dict)
    # Reads: attempted, ran (returned a result), failed, and the failures by
    # type, apart from the writes' so that each kind's are said under that kind.
    reads_attempted: int = 0
    reads_ran: int = 0
    reads_failed: int = 0
    read_failures: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_written(self) -> None:
        with self._lock:
            self.attempted += 1
            self.written += 1

    def record_failed(
        self, exc: BaseException, *, what: str, where: str, withhold_message: bool = False
    ) -> None:
        """
        Count a failed write and say so, once per failure kind. ``exc`` may be
        a ``BaseException``: an interrupted write is a failed one, counted
        here and re-raised by whoever caught it (#526).

        **Not once per failure.** An unreachable database fails every write in
        the run, and 150 identical warnings would bury the output the run exists
        to produce — including, on a judged run, the findings themselves. Every
        failure is counted, and the first of each kind is also a warning; the
        count is reported at the end, which is the number that actually matters. ``where`` is
        :func:`~ai_common.call_log.engine.safe_target` and never the URL.

        ``withhold_message`` says the type and not the message, for a caller
        whose statement binds what must not reach a log. The enrichment
        sweep's writes bind a whole generation record, ``workspace_id``
        included (#436's review round 6, C10). Every other write's message
        goes through :func:`~ai_common.call_log.engine.redact`, which withholds the bound
        parameters (#464) and what the driver's text holds after its main
        line (#509), but keeps that line, and a value quoted there with it — so
        a message may still quote a bound value, and that is the reason
        withholding gives.
        """
        kind = type(exc).__name__
        with self._lock:
            self.attempted += 1
            self.failed += 1
            first_of_kind = kind not in self.failures
            self.failures[kind] = self.failures.get(kind, 0) + 1
        _say_failed(
            "write", exc, kind, first_of_kind, what, where, withhold_message=withhold_message
        )

    def record_read(self) -> None:
        """Count a read that ran: it returned its result, empty or not."""
        with self._lock:
            self.reads_attempted += 1
            self.reads_ran += 1

    def record_read_failed(self, exc: BaseException, *, what: str, where: str) -> None:
        """
        Count a read that did not run, and say so as a read, **every time** and
        with its own message (#546): one failure kind covers causes that call
        for different responses. A read's kinds are counted apart from the
        writes', and a failed read never uses up a write's first warning of a
        kind. ``exc`` may be a ``BaseException``, as for :meth:`record_failed`.
        Its message is redacted, not withheld. The sweep withholds because its
        writes bind a generation record, and with it ``workspace_id``; no read
        binds one. A read does bind values — run ids, generation ids, candidate
        sets — and a driver's message can quote them. #464 answered that for the
        reads with the writes: the engines hide parameters and
        :func:`~ai_common.call_log.engine.redact` cuts what the driver's text holds after
        its main line, leaving a value that line quotes (#509).
        """
        kind = type(exc).__name__
        with self._lock:
            self.reads_attempted += 1
            self.reads_failed += 1
            self.read_failures[kind] = self.read_failures.get(kind, 0) + 1
        _say_failed("read", exc, kind, None, what, where, withhold_message=False)

    def reset(self) -> None:
        """
        Zero the counts **in place**.

        In place, and not by rebinding :data:`LEDGER` to a fresh instance: any
        module that did ``from ledger import LEDGER`` would keep counting into
        the old object while the report read the new one, and the symptom would
        be a run reporting zero writes having made hundreds.
        """
        with self._lock:
            self.attempted = 0
            self.written = 0
            self.failed = 0
            self.failures = {}
            self.reads_attempted = 0
            self.reads_ran = 0
            self.reads_failed = 0
            self.read_failures = {}

    def report(self, label: str = "Call log") -> str:
        """
        One line, for an entry point to log at the end of a run: the writes,
        then the reads, each kind's failures under that kind.

        Says nothing reassuring when nothing was attempted: "0 of 0" would read
        as success to a reader skimming, and a run that logged nothing at all is
        exactly the case worth noticing. A process that wrote and did not read
        gets the line it got before reads were counted, byte for byte; one that
        read and did not write says no write was attempted, and never "0 of N
        writes" (#440).
        """
        with self._lock:
            if self.attempted == 0 and self.reads_attempted == 0:
                return f"{label}: nothing was written (no writes were attempted)."
            if self.attempted == 0:
                writes = "no writes were attempted"
            else:
                writes = _clause(
                    self.written, self.attempted, "writes landed", self.failed, self.failures
                )
            if self.reads_attempted == 0:
                return f"{label}: {writes}."
            reads = _clause(
                self.reads_ran, self.reads_attempted, "reads ran",
                self.reads_failed, self.read_failures,
            )
            return f"{label}: {writes}; {reads}."

    def snapshot(self) -> "WriteLedger":
        """
        A copy of the counts as they stand, which counts nothing further. The
        seam takes one before the exit sweep, so that the run's line covers the
        run's writes and the sweep's are reported apart (#436's review round 5).
        """
        with self._lock:
            return WriteLedger(
                attempted=self.attempted, written=self.written, failed=self.failed,
                failures=dict(self.failures),
                reads_attempted=self.reads_attempted, reads_ran=self.reads_ran,
                reads_failed=self.reads_failed, read_failures=dict(self.read_failures),
            )

    def since(self, earlier: "WriteLedger") -> "WriteLedger":
        """What was counted after ``earlier``, a :meth:`snapshot` of this ledger."""
        with self._lock:
            return WriteLedger(
                attempted=self.attempted - earlier.attempted,
                written=self.written - earlier.written,
                failed=self.failed - earlier.failed,
                failures=_grown(self.failures, earlier.failures),
                reads_attempted=self.reads_attempted - earlier.reads_attempted,
                reads_ran=self.reads_ran - earlier.reads_ran,
                reads_failed=self.reads_failed - earlier.reads_failed,
                read_failures=_grown(self.read_failures, earlier.read_failures),
            )


def _grown(now: dict[str, int], earlier: dict[str, int]) -> dict[str, int]:
    """The failure kinds that grew since ``earlier``, by how much."""
    return {
        kind: count - earlier.get(kind, 0)
        for kind, count in now.items()
        if count > earlier.get(kind, 0)
    }


def _clause(done: int, attempted: int, verb: str, failed: int, failures: dict[str, int]) -> str:
    """``3 of 4 writes landed; 1 failed (1× OSError)`` — one kind's part of the line."""
    if failed == 0:
        return f"{done} of {attempted} {verb}"
    kinds = ", ".join(f"{count}× {kind}" for kind, count in sorted(failures.items()))
    return f"{done} of {attempted} {verb}; {failed} failed ({kinds})"


def _say_failed(
    kind_of_act: str, exc: BaseException, kind: str, first_of_kind: bool | None,
    what: str, where: str, *, withhold_message: bool,
) -> None:
    """
    Say that an act — ``write`` or ``read`` — failed. **The two are said by
    different rules.** A write is warned of once per failure kind:
    ``first_of_kind`` ``True`` is a warning that says so, ``False`` a debug line
    with the type only. A read has no such rule and passes ``None``: every
    failed read is a warning with its own message (#546). Outside the lock,
    because :func:`~ai_common.call_log.engine.redact` and logging have no business holding
    it.
    """
    from ai_common.call_log.engine import redact

    if first_of_kind is False:
        logger.debug("Call log %s failed (%s): %s", kind_of_act, what, kind)
        return
    message = (
        "message withheld: it may quote a bound value"
        if withhold_message else redact(exc)
    )
    further = (
        "" if first_of_kind is None
        else " Further failures of this kind are counted, not logged."
    )
    logger.warning(
        "Call log %s failed (%s) at %s — %s: %s.%s",
        kind_of_act, what, where, kind, message, further,
    )


# The process-wide ledger. A module-level singleton for the same reason the
# engines are: every writer in the process is counting into one total, and
# threading a ledger through the socket patch would mean the patch taking an
# argument at install time that only exists to be counted into.
LEDGER = WriteLedger()


def reset_ledger() -> None:
    """Zero the counts. For tests, and for a long-lived process starting a run."""
    LEDGER.reset()
