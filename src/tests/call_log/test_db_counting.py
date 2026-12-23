"""
The guard around counting a loss (``src/ai_common/call_log/counting.py``, #526).

What its four callers do with it is tested where they are: the socket's nets
in ``test_db_socket``, the recorder's in ``test_db_capture``, the repository's in
``test_db_repos``, the seam's in ``test_call_log_run``. Here is what none of them
can show: which exceptions the guard takes, and what is inside it.
"""
from __future__ import annotations

import asyncio
import logging
import sys

import pytest

import ai_common.call_log
import ai_common.call_log.repos
from ai_common.call_log import counting
from ai_common.call_log.repos import LEDGER, WriteLedger, reset_ledger


@pytest.fixture(autouse=True)
def clean_ledger():
    reset_ledger()
    yield
    reset_ledger()


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), asyncio.CancelledError()], ids=repr)
def test_an_interrupt_of_the_counting_itself_is_not_swallowed(monkeypatch, caplog, interrupt):
    """
    The guard takes an ``Exception`` and nothing wider. The loss being counted
    is an ordinary one here, so nobody above re-raises anything: a guard that
    took this would lose a Ctrl-C without a trace.
    """
    def interrupted(self, exc, **kwargs):
        raise interrupt

    monkeypatch.setattr(WriteLedger, "record_failed", interrupted)

    with caplog.at_level(logging.DEBUG), pytest.raises(type(interrupt)) as raised:
        counting.count_failed_write(OSError("reset"), what="attempt", lost="an attempt")

    assert raised.value is interrupt
    assert caplog.records == []


@pytest.mark.parametrize(
    ("package", "name", "module"),
    [(ai_common.call_log, "engine", "ai_common.call_log.engine"), (ai_common.call_log.repos, "ledger", "ai_common.call_log.repos.ledger")],
    ids=["engine", "ledger"],
)
def test_a_storage_layer_that_does_not_import_is_logged_and_not_raised(
    monkeypatch, caplog, package, name, module
):
    """Both imports are deferred into the guard; at module level either would raise past it."""
    monkeypatch.delattr(package, name)
    monkeypatch.setitem(sys.modules, module, None)

    with caplog.at_level(logging.DEBUG):
        counting.count_failed_write(OSError("reset"), what="attempt", lost="an attempt")

    (record,) = caplog.records
    assert record.levelname == "ERROR"
    assert record.getMessage().partition("(")[0] == "Call log: an attempt was lost "
    assert "could not be counted (" in record.getMessage()
    assert LEDGER.attempted == 0
