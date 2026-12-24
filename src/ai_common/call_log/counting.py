"""
Counting a loss without the counting becoming a failure of its own.

The call log counts what it loses in ``LEDGER`` (design §Failure policy), and it
counts from inside ``except`` blocks: the socket's safety nets, and, since #526,
the handlers that count a ``BaseException`` and re-raise it. An exception raised
by the counting there would escape into a judged call, or replace the interrupt
on its way out — and a ``CancelledError`` that arrives above as an ``OSError``
is a cancellation nobody honours. So the counting runs inside this guard.

One copy, because the socket, the recorder, the repository and the entry-point
seam all need it. Beside :mod:`ai_common.call_log.engine` and not in :mod:`ai_common.call_log.repos`, whose
``__init__`` loads SQLAlchemy: the socket patch and the seam import this module
without paying for storage. Stdlib only.
"""
from __future__ import annotations

import logging
import traceback
from collections.abc import Callable

logger = logging.getLogger(__name__)


def count_guarded(count: Callable[[], None], exc: BaseException, *, lost: str) -> None:
    """
    Run ``count``, which books the loss of ``lost`` to ``exc``. If it raises an
    ``Exception``, log the loss instead: never silent, and never raised.

    ``count`` is a callable and not a ledger method's arguments so that its own
    imports, and the target it describes, are inside the guard too.

    **The fallback logs exception types and the failing frames, never a
    message** (#488's review round 2, C6). It runs inside the handler of
    ``exc``, whose text can quote a secret, and ``logger.exception`` printed
    both this exception's message and, as the chained context, the one it was
    raised while handling — measured: a settings fault's quoted ``.env`` value
    reached an ERROR through the chain.
    """
    try:
        count()
    except Exception as counting:  # noqa: BLE001 — a failure path's helper; see above
        logger.error(
            "Call log: %s was lost (%s) and could not be counted (%s), at:\n%s",
            lost, type(exc).__name__, type(counting).__name__,
            "".join(traceback.format_tb(counting.__traceback__)).rstrip(),
        )


def count_failed_write(exc: BaseException, *, what: str, lost: str) -> None:
    """
    Count one write lost to ``exc`` in ``LEDGER`` under ``what``, guarded. For
    the three callers outside the repository that count a write: the socket,
    the recorder (#393) and the seam. The storage imports are deferred, and
    inside the guard.
    """
    def count() -> None:
        from ai_common.call_log import engine as engine_module
        from ai_common.call_log.repos.ledger import LEDGER

        LEDGER.record_failed(exc, what=what, where=engine_module.safe_target())

    count_guarded(count, exc, lost=lost)
