"""
Turning one finished model call into one row, and writing it.

**The recorder knows nothing about why the call was made.** It is handed an
outcome and a response; the wrapper above decides which outcome that was, and
the wrapper is where the knowledge of a particular response shape belongs. That
split is what lets the judge path and the product path — which agree on nothing
about what they call or what comes back — share one writing path.

Two orderings here are load-bearing and neither is obvious from reading a single
function.

**The run row is written before the first call row.** ``llm_call.run_id`` is a
foreign key, so a call whose run has not landed is rejected by the database —
the one enforced reference in the schema. Every later call finds the run already
written and pays nothing.

**The timer has already stopped by the time anything here runs.** The duration
this records is the caller's measurement of the bare invocation; design §The
timed region excludes the write, so that a run's per-call latency stays the
model's latency and not ours. The write costs ~90 ms against a call that takes
seconds, it is awaited inline, and it is outside the number. **The socket's
attempt writes are the exception**: they are awaited inline too, inside the
caller's ``ainvoke`` and so inside the timer, and :func:`build_call_row` takes
their seconds — which the socket times into the call's tally — back out (#432).
"""
from __future__ import annotations

import hashlib
import logging
import uuid
from datetime import datetime
from typing import Any

from ai_common.call_log.capture import response as response_reader
from ai_common.call_log.capture.context import RUN, CallContext, Deadline
from ai_common.call_log.counting import count_failed_write
from ai_common.call_log.error_types import qualified_name
from ai_common.call_log.models import CallStatus, LlmCall
from ai_common.call_log.repos import AsyncCallLog, SyncCallLog

logger = logging.getLogger(__name__)


def prompt_digest(prompt: Any) -> str:
    """
    The SHA-256 of the prompt as the runnable received it.

    **The prompt itself is not stored** (decision 11): it is a pure function of
    the case, the stage and the templates at ``commit_sha``, all three of which
    are on the row. What that reconstruction lacks is a way to *check* itself,
    and this is it — recompute the prompt from the recorded inputs, hash it, and
    compare.

    ``str()`` rather than a canonical encoding, because a prompt reaches here as
    whatever the call site passed: a string on every current path, and a list of
    message dicts on others. Python's repr of a list of dicts is stable within a
    process and across runs of the same code, which is all a check against a
    recorded ``commit_sha`` needs. It is **not** stable across a refactor that
    changes the container — a hash that stops matching means "recompute this
    differently", not "the prompt changed".
    """
    return hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()


def build_call_row(
    *,
    context: CallContext,
    model_params: dict,
    prompt: Any,
    status: CallStatus,
    started_at: datetime,
    call_seconds: float,
    raw: Any = None,
    error: BaseException | None = None,
    error_message: str | None = None,
    metadata: dict | None = None,
) -> LlmCall:
    """
    One ``llm_call`` row. Pure — it builds nothing that touches a database.

    Pure so that it can be checked: what the log is about to record about a call
    that failed is otherwise only observable by making a call fail against a
    live instance.

    ``raw`` is the message the provider's metadata rides on, and everything read
    off it is **what the caller believed** — on a retried call it describes the
    last attempt only. The truth about cost is ``SUM(llm_attempt.cost)``, which
    the socket writes and this function cannot see.
    """
    failed = status is not CallStatus.OK
    return LlmCall(
        call_id=context.call_id,
        run_id=context.run_id,
        stage=context.stage,
        case_id=context.case_id,
        # `.value`, never `.name` and never `str(member)` — decision 14. These
        # enums carry no `str` mixin, so the three shortcuts that look like they
        # work are all wrong.
        model=_enum_value(model_params.get("model")),
        channel=model_params.get("structured_output"),
        llm_server=_enum_value(model_params.get("model_provider")),
        # The routing constraint we sent, verbatim as it went on the wire. What
        # we asked for; `llm_attempt.served_provider` is what answered, and the
        # finding of 2026-08-25 is that they differ.
        requested_provider=(model_params.get("model_args") or {}).get("provider"),
        status=status.value,
        # The caller's timer ran across the socket's inline attempt writes; the
        # socket timed them into the tally, and they come back out here, so the
        # column stays the bare invocation (design §The timed region excludes
        # the write). Attempts are sequential within a call — a retry follows
        # its predecessor — so their write seconds sum without overlap; a call
        # that sent two requests concurrently would be over-corrected, and none
        # does. Floored at 0 all the same, with a warning (`_less_writes`, #449).
        call_seconds=_less_writes(
            call_seconds, context.tally.write_seconds, call_id=context.call_id
        ),
        started_at=started_at,
        generation_id=response_reader.generation_id_of(raw),
        cost=response_reader.cost_of(raw),
        finish_reason=response_reader.finish_reason_of(raw),
        prompt_tokens=response_reader.prompt_tokens_of(raw),
        completion_tokens=response_reader.completion_tokens_of(raw),
        reasoning_tokens=response_reader.reasoning_tokens_of(raw),
        prompt_sha256=prompt_digest(prompt),
        # Failures only, and in full. Storing it on every call would put every
        # generation this project has ever made into a public database's
        # backups; storing none of it is what made 2026-08-25's MiniMax failure
        # undiagnosable.
        raw_output=response_reader.content_of(raw) if failed else None,
        # The full name, by the same function the socket writes
        # `llm_attempt.error_type` with (#383), and never a classification.
        error_type=qualified_name(error) if error is not None else None,
        error_message=error_message,
        call_metadata=metadata,
        # The three NOT NULL columns of #428, which carry no default so that a
        # writer forgetting one is refused and counted rather than recorded as
        # a plausible value. The first and third are what the socket published
        # into this call's tally (#432): how many requests it matched, and the
        # distinct `request.extensions["timeout"]` values it saw on them. A
        # fresh tally is a real 0 and a real `[]` — nothing reached the socket,
        # whether because no request was made or because the patch is not
        # installed. The deadline is what the caller declared with
        # `deadline_in_force` around the call (#435), read by the wrapper into
        # the context; a context built without one is *undeclared* — `False`
        # and null, never *declared none*.
        seam_matched=context.tally.matched,
        outer_deadline_declared=context.deadline.declared,
        outer_deadline_seconds=context.deadline.seconds,
        request_timeouts=list(context.tally.request_timeouts),
    )


def _less_writes(call_seconds: float, write_seconds: float, *, call_id: uuid.UUID) -> float:
    """
    The caller's seconds less the socket's, floored at 0 (#449).

    Attempts are sequential within a call, so the writes fit inside the timer
    and the difference is never negative — unless a tally is charged after the
    timer stopped, or by two overlapping writes, neither of which any caller
    does today. A negative duration would be a value the column cannot mean,
    so it is clamped and the excess warned about rather than written. The 0 is
    not a measurement — the call's own seconds are unknown once the tally
    exceeds them — and null would say so honestly, but ``call_seconds`` is
    ``NOT NULL``; the warning is what marks the row, so it names the row's
    ``call_id``.
    """
    if write_seconds <= call_seconds:
        return call_seconds - write_seconds
    logger.warning(
        "Call log: attempt writes of %.3f s exceed the call's %.3f s by %.3f s; "
        "call_seconds is written as 0 on llm_call %s.",
        write_seconds, call_seconds, write_seconds - call_seconds, call_id,
    )
    return 0.0


def _enum_value(member: Any) -> Any:
    """
    ``member.value`` for an enum, the object itself otherwise.

    The config holds ``ModelNames`` and ``LlmServers`` members; a test or a
    future caller may hold the string already. Both must reach the column as the
    platform-neutral name — ``deepseek-v4-flash-0731``, not
    ``DEEPSEEK_V_4_FLASH_0731``, which is what `str()` on these enums produces.
    """
    return getattr(member, "value", member)


async def record_call(row: LlmCall) -> bool:
    """
    Write one call on the judge path, opening the run first if it is not open.

    Returns whether the row landed. A write that fails never raises an
    ``Exception``: the repositories absorb it and count it, and a caller can
    ignore the result, which is the common case.

    **A ``BaseException`` during the write is counted here and propagates**
    (#393). The case it was filed on is a second cancellation, or a Ctrl-C,
    while :func:`~ai_common.call_log.call.llm_call` is logging a call the first one
    ended. The repository's ``_write`` catches ``Exception`` only and leaves
    the count to its caller (#526); without one here the report left the write
    out, and said none had been attempted when it was the only one. It is one
    failed write, whether it cut short the call row or the run row opened
    before it, and it goes on by a bare ``raise``: swallowing a cancellation is
    worse than losing the row.

    **Counted twice in one case** (#550): a Ctrl-C that lands while the
    repository is counting either row's own outcome is counted here on top of
    it. Accepted for the reason the seam gives for the run's finish.
    """
    try:
        log = AsyncCallLog()
        if not RUN.written:
            RUN.written = await log.record_run(RUN.row())
        return await log.record_call(row)
    except Exception:
        raise  # not an interrupt, and the repository counts its own
    except BaseException as interrupt:
        count_failed_write(interrupt, what="call", lost="a call")
        raise


def record_call_sync(row: LlmCall) -> bool:
    """
    The product path's counterpart of :func:`record_call`: the run first, a
    failed write absorbed and counted below, and an interrupt counted here and
    re-raised. Here the interrupt is a Ctrl-C, since nothing cancels a sync call.
    """
    try:
        log = SyncCallLog()
        if not RUN.written:
            RUN.written = log.record_run(RUN.row())
        return log.record_call(row)
    except Exception:
        raise
    except BaseException as interrupt:
        count_failed_write(interrupt, what="call", lost="a call")
        raise


def new_call_context(
    stage: str | None, case_id: str | None, deadline: Deadline
) -> CallContext:
    """
    The context for a call that is about to be made.

    **The call id is generated here rather than by the database**, and that is
    the reason `statements.py` refuses to default a primary key: the socket
    writes attempt rows against this id while the request is in flight, long
    before the call row exists. An id the wrapper does not know is a call whose
    attempts can never be joined to it.

    The case and the deadline are what the wrapper read off their contextvars
    as the call began, and are fixed on the context from then on. The deadline
    has no default: a caller that forgot it would write *undeclared* without
    having asked, which is the one state that must only ever mean nobody said.
    """
    return CallContext(
        run_id=RUN.row().run_id,
        call_id=uuid.uuid4(),
        stage=stage,
        case_id=case_id,
        deadline=deadline,
    )
