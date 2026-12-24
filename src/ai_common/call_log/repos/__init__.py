"""
The repository layer: the only place rows enter the call log.

Two things are enforced here rather than by the callers, because both are
invisible when they go wrong. **The enumerations** — decision 12 keeps them out
of the database on the grounds that repositories are the only writers, which is
only true while this stays the only write path. **The types** — a cost is
``Decimal(str(value))`` and an ``updated_at`` is maintained by Core ``update()``,
neither of which a caller reading a float off a JSON body would do unprompted.

``statements.py`` builds what is written and what the sweep reads;
``call_log.py`` executes it, and any read a caller brings; ``ledger.py`` counts
what did not land. The analysis of the rows is a caller, in
:mod:`src.log_analysis` (#587).
"""
from ai_common.call_log.repos.call_log import AsyncCallLog, SyncCallLog
from ai_common.call_log.repos.ledger import LEDGER, WriteLedger, reset_ledger

__all__ = [
    "LEDGER",
    "AsyncCallLog",
    "SyncCallLog",
    "WriteLedger",
    "reset_ledger",
]
