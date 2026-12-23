"""
Which run, which call, which case — and how the socket gets to know.

Three scopes, each with a different lifetime and a different owner:

- **The run** is the process. Built once, lazily, by the first call or attempt
  row that needs it, so no entry point has to remember to open one and a script
  that never calls a model never writes a row.
- **The case** is set by whoever is iterating cases — a probe, the judge driver
  — and read by every call underneath it. It is a `contextvar` rather than an
  argument because the five stage functions take a question and an answer, not a
  case id, and threading one through five signatures to reach a log would put
  the log into the judge's API. The caller sets it with :func:`with_case`
  around each stage coroutine (#435); :data:`UNATTRIBUTED` counts the judge
  calls made without one.
- **The outer deadline** is declared by whoever imposes it, with
  :func:`deadline_in_force`, because the wrapper cannot see a ``wait_for``
  above it (#385, #435): a bound by :func:`with_deadline`, which imposes it
  in the same act, and *no deadline* by :func:`without_deadline`, which every
  judged entry point runs ``main()`` under at its root, so that *undeclared*
  means only *forgotten*;
  :data:`UNDECLARED_DEADLINES` counts the judge calls made without one.
- **The call** is set by the wrapper for the duration of one model call, and
  **read by the socket patch**, which otherwise sees an HTTP request with no
  idea what produced it.

``contextvars`` are the right primitive here rather than a convenience. Each
asyncio task gets its own copy of the context at creation, so eight panelists
running concurrently each see their own call id with no locking and no leakage
between them; the same mechanism works unchanged on the synchronous product
path, where there is one context and nothing to isolate.

**An attempt row with a null call id is a feature.** It means a request was made
outside any wrapper — the bypass trap 8 worries about — or inside one whose own
set-up failed (#491, :func:`current_call`), and this way the log reports it
instead of missing it.
"""
from __future__ import annotations

import asyncio
import inspect
import math
import numbers
import os
import socket
import sys
import threading
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Coroutine, Iterator, TypeVar

from ai_common.call_log.settings import registered

_T = TypeVar("_T")


class CallTally:
    """
    What the socket saw during one call: the call's half of the header condition.

    **The one mutable thing a ``CallContext`` holds, and it is owned by one
    call.** A context is built per call by ``new_call_context``, so each call
    gets its own tally and two concurrent calls never share one. What does share
    it is everything *inside* one call, which is correct: a call's retries are
    that call's attempts.

    ``matched`` counts requests the socket captured while the call was active —
    ``llm_call.seam_matched`` — and doubles as ``seq``: the n-th match is
    attempt n. It starts at a real 0, so a call no request reached writes 0
    and not a missing value (#34). ``request_timeouts`` is the distinct
    ``request.extensions["timeout"]`` dicts seen across those attempts (#385);
    empty means no matched request, not *no limit*.

    ``write_seconds`` is the time the socket spent *after* a response or a
    raise, building and writing its rows, while this call's timer was running
    (#432, review round 2 of #448). The socket writes inline, inside the
    caller's ``ainvoke``, so without it ``llm_call.call_seconds`` would carry
    every attempt write, against design §The timed region excludes the write;
    the recorder subtracts it.

    The lock is for the sync client, which may run on several threads; asyncio
    needs none, and a few integer operations are not worth a second code path.

    **A tally can move after its call row is built**, and nothing stops it
    (#449). When an outer task is cancelled while LangChain runs a sync
    ``invoke`` in an executor thread, the wrapper records the call and
    returns, and the thread keeps sending — each request counted into this
    tally after ``seam_matched`` was read. The row then reads
    ``seam_matched = 0`` (or short) beside attempt children that name it, the
    shape the design doc reads as a socket defect. Cancelling a thread is not
    possible, so this is documented and not fixed.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.matched = 0
        self.request_timeouts: list[dict] = []
        self.write_seconds = 0.0

    def count_match(self) -> int:
        """Count one matched request and return its ``seq``."""
        with self._lock:
            self.matched += 1
            return self.matched

    def spent_writing(self, seconds: float) -> None:
        """Add the socket's own seconds for one attempt's row."""
        with self._lock:
            self.write_seconds += seconds

    def saw_timeout(self, timeout: dict) -> None:
        """Publish one request's effective timeout, once per distinct value."""
        with self._lock:
            if timeout not in self.request_timeouts:
                self.request_timeouts.append(dict(timeout))


@dataclass(frozen=True)
class Deadline:
    """
    The outer deadline a caller declared for the calls underneath it (#385).

    **Three states, from two fields**, written as the two ``llm_call`` columns
    of the same meaning: declared with a bound (``True``, a positive number),
    declared none (``True``, ``None``), and undeclared (``False``, ``None``).
    *Undeclared* is the default and is never read as *no deadline*: a probe
    that forgot to declare the ``wait_for`` that cut its calls short must not
    publish them as unbounded.
    """

    declared: bool
    seconds: float | None


UNDECLARED = Deadline(declared=False, seconds=None)


@dataclass(frozen=True)
class CallContext:
    """
    What is in flight right now, as the socket will see it.

    Frozen, and replaced rather than mutated: a `contextvar` holding a mutable
    object would let one task's edit reach another's view of it, which is the
    one property the choice of `contextvars` was making. ``tally`` is the stated
    exception, and it is not one in substance: it is created with the context,
    so it is never shared between two calls (see :class:`CallTally`).
    """

    run_id: uuid.UUID
    call_id: uuid.UUID
    stage: str | None
    case_id: str | None
    deadline: Deadline = UNDECLARED
    tally: CallTally = field(default_factory=CallTally, compare=False, repr=False)


_current_call: ContextVar[CallContext | None] = ContextVar(
    "call_log_current_call", default=None
)
_current_case: ContextVar[str | None] = ContextVar(
    "call_log_current_case", default=None
)
_current_deadline: ContextVar[Deadline] = ContextVar(
    "call_log_current_deadline", default=UNDECLARED
)


def current_call() -> CallContext | None:
    """
    The call this code is running inside, or ``None``.

    **``None`` is a real answer and the socket must record it as one**: a
    request made outside any wrapper writes an attempt row with a null
    ``call_id``, which is how a bypassed wrapper reports itself. A wrapper whose
    own set-up failed publishes no call either, so its requests read the same;
    it logs a warning per call (#491, :mod:`ai_common.call_log.call`).
    """
    return _current_call.get()


def current_case() -> str | None:
    """The case id set by whoever is iterating cases, if anyone is."""
    return _current_case.get()


@contextmanager
def case_context(case_id: str | None) -> Iterator[None]:
    """
    Name the case every model call underneath this belongs to.

    ``None`` is allowed and clears it — the product path has no case, and design
    §Schema says that is not a gap.

    **Not the form a judge or probe call site uses**: around a ``gather`` it
    stamps every case with the first's id. :func:`with_case` is, and says why.
    """
    token = _current_case.set(case_id)
    try:
        yield
    finally:
        _current_case.reset(token)


def with_case(case_id: str, coro: Coroutine[object, object, _T]) -> Coroutine[object, object, _T]:
    """
    ``coro``, with ``case_id`` as the case of every model call inside it.

    **The form every case-iterating call site uses, and the only one** (#21).
    A coroutine does not snapshot the context when it is created; the Task
    that ``asyncio.gather`` wraps it in copies whatever is current *then*.
    Measured on #21, two cases each:

    - ``with case_context(...)`` around the comprehension element sets nothing
      — ``[('c1', None), ('c2', None)]`` — because the coroutine has not run
      by the time the block exits;
    - one ``with`` around the whole gather stamps every case with the first's
      id — ``[('c1', 'c1'), ('c2', 'c1')]`` — silently wrong;
    - this wrapper per coroutine — ``[('c1', 'c1'), ('c2', 'c2')]``.

    It works because the context is set *inside* the coroutine this function
    returns, so it is set in whichever Task ends up running it, and the stage
    coroutine is awaited directly in that same Task. A stage that gathers in
    turn (``stage_a_twocall.decompose``) hands the case on, because its child
    Tasks copy a context that already holds it.

    **Used at every site, including the three inside** ``judge.probe_case``
    where a per-case Task already exists and a bare ``with`` would do. Nesting
    is harmless — the contextvar is set to the same value — and one shape is
    what keeps the static test that enforces it (``tests/test_case_attribution``)
    a single clause.

    A golden case is named by its ``case_id``; an input that is not one is
    named ``synthetic:<name>`` (#21). Golden ids mint as ``gdpr_art{n}_case{i}``
    (``src/eval/dataset.py``), so whether an id resolves in the golden set is
    decidable from the string.

    **A plain function returning a coroutine, not a coroutine function** (#435
    review round 2). As ``async def`` its check ran only when the result was
    awaited, so ``gather(..., return_exceptions=True)`` turned the refusal into
    a list element while the Task it refused ran on unattributed.

    Raises:
        TypeError: at the call, when ``case_id`` is not a non-empty ``str``
            (#435 review round 5). ``""`` would be counted as attributed by
            ``stage_call``'s ``is None`` test while naming no case; ``None``
            would read as the product path's case; and a ``TestCase`` passed
            for its ``case_id`` reaches the row write, which fails and loses
            the call row. ``coro`` is closed with the refusal, and so is
            ``case_id`` when the two were passed the wrong way round.
        TypeError: at the call, when ``coro`` is not a coroutine — a Task or
            Future, say. One of those copied its context when it was
            scheduled, before this set the case, so its calls would write a
            null ``case_id`` under a wrap that reads as attributing them
            (#458).

    **What the check cannot see** (#459). A coroutine object already handed to
    ``asyncio.create_task`` is still a coroutine, and still ``CORO_CREATED``
    until the loop first steps it; nothing on it records that a Task holds
    it. It is accepted, its Task's calls write a null ``case_id`` — which
    :data:`UNATTRIBUTED` counts — and awaiting this wrap later raises
    ``RuntimeError``, since the coroutine is then already running.
    """
    if not isinstance(case_id, str) or not case_id:
        _close_unstarted(coro)
        _close_unstarted(case_id)  # the two arguments swapped
        raise TypeError(
            f"with_case({case_id!r}, ...) needs a non-empty str case id: a golden "
            f"case's case_id, or synthetic:<name> for an input that is not one."
        )
    if not inspect.iscoroutine(coro):
        raise TypeError(
            f"with_case({case_id!r}, ...) needs a coroutine, got "
            f"{type(coro).__name__}: a Task copied its context when it was "
            f"created, so the case set here would not reach it."
        )
    return _with_case(case_id, coro)


async def _with_case(case_id: str, coro: Coroutine[object, object, _T]) -> _T:
    with case_context(case_id):
        return await coro


class ForgottenContext:
    """
    How many judge calls were made, and how many of them with one of this
    module's contextvars never set, by stage (#21, #435). Two instances, one
    per contextvar: :data:`UNATTRIBUTED` for the case,
    :data:`UNDECLARED_DEADLINES` for the outer deadline.

    **Why it exists.** Each contextvar's default is a legitimate row value —
    ``None`` is the product path's ``case_id``, and *undeclared* is what every
    product row writes — so a judge call whose caller forgot :func:`with_case`
    or a deadline declaration writes a row that a product call could have
    written. The table cannot tell the two apart; this count, kept where the
    judge's adapter can see the difference, can. ``stage_call`` feeds both,
    and only ``stage_call``: the product path never passes through the judge's
    adapter, so it is never counted.

    **A sibling of the contextvars, not a widened** ``WriteLedger``. The ledger
    answers *are these all the rows?* — ``attempted == written + failed``, for
    every row a wrapper got as far as attempting (#491) — and
    a misattributed row that landed has no place in that sum. This answers *do
    the rows say what they claim?*, a different fact with a different reader,
    and it sits here because what it counts is that this module's contextvar
    was never set. It counts calls and not rows, so its line says *written* of
    a call whose row was lost, too.

    **Every forgotten call is counted, and the first of each stage is also
    logged.** :meth:`observe` says when a call is its stage's first forgotten
    one, so the warning volume is bounded by the number of stages however many
    sites forgot. Keying on stage collapses sites — seven call sites in scope
    call ``tag_claims`` — which is accepted: the static test names the site,
    and this only has to make the forgetting loud.

    **Every judge call is counted too**, so the report can say *how many* calls
    it checked — and say that none was made, on a run that made none (#435
    review round 2). Without it a product run, whose rows are all undeclared,
    printed *every judge call declared its outer deadline*: vacuously true, and
    read as a check of rows nobody checked.

    Locked for the reason :class:`RunRegistry`'s counters are: a few integer
    operations, from whatever thread or task.
    """

    def __init__(self, all_set: str, forgotten: str, none_made: str) -> None:
        self._lock = threading.Lock()
        self._total = 0
        self._counts: dict[str, int] = {}
        self._all_set = all_set
        self._forgotten = forgotten
        self._none_made = none_made

    def observe(self, stage: str, *, forgotten: bool) -> bool:
        """
        Count one judge call, and whether it was made with the contextvar unset.
        ``True`` when it is its stage's first forgotten call.
        """
        with self._lock:
            self._total += 1
            if not forgotten:
                return False
            self._counts[stage] = self._counts.get(stage, 0) + 1
            return self._counts[stage] == 1

    def by_stage(self) -> dict[str, int]:
        """The forgotten counts so far, by stage; empty when every call had it set."""
        with self._lock:
            return dict(self._counts)

    def total(self) -> int:
        """Every judge call observed, forgotten or not."""
        with self._lock:
            return self._total

    def report(self) -> str:
        """The register's line of the seam's exit report."""
        with self._lock:
            total, counts = self._total, dict(self._counts)
        if total == 0:
            return self._none_made
        if not counts:
            return self._all_set.format(total=total)
        n = sum(counts.values())
        per_stage = ", ".join(f"{stage}: {k}" for stage, k in sorted(counts.items()))
        return self._forgotten.format(
            n=n, total=total, calls="call" if total == 1 else "calls", per_stage=per_stage,
        )

    def reset(self) -> None:
        with self._lock:
            self._total = 0
            self._counts = {}


# One of each per process, reset at the run boundary with `RUN` and the ledger.
UNATTRIBUTED = ForgottenContext(
    "Call log: every judge call named its case ({total} of {total}).",
    "Call log: {n} of {total} judge {calls} named no case ({per_stage}), "
    "written with a null case_id.",
    "Call log: no judge call was made, so no case was checked.",
)
UNDECLARED_DEADLINES = ForgottenContext(
    "Call log: every judge call declared its outer deadline ({total} of {total}).",
    "Call log: {n} of {total} judge {calls} declared no outer deadline ({per_stage}), "
    "written as undeclared.",
    "Call log: no judge call was made, so no outer deadline was checked.",
)


def reset_forgotten() -> None:
    """Forget both registers' counts. At the seam's run boundary, and for tests."""
    UNATTRIBUTED.reset()
    UNDECLARED_DEADLINES.reset()


def current_deadline() -> Deadline:
    """The outer deadline declared around this code, or :data:`UNDECLARED`."""
    return _current_deadline.get()


def _bound(seconds: object, where: str) -> float:
    """
    ``seconds`` as a positive finite float, or ``ValueError``.

    ``bool`` is refused although Python counts it a number — ``True`` would be
    recorded as a 1-second bound — and so is anything that is not a real
    number (#458). The conversion is inside the ``try`` because ``float()`` of
    an ``int`` past the float range raises ``OverflowError``, not a value it
    could check (#435 review round 2: ``10**400``).
    """
    problem = None
    if isinstance(seconds, bool) or not isinstance(seconds, numbers.Real):
        problem = "it is not a real number"
    else:
        try:
            value = float(seconds)
        except (OverflowError, ValueError, TypeError):
            problem = "it does not convert to a float"
        else:
            if not (math.isfinite(value) and value > 0):
                problem = "it is not positive and finite"
    if problem is not None:
        raise ValueError(
            f"{where}({seconds!r}): a declared deadline must be a positive, "
            f"finite number of seconds, and {problem}."
        )
    return value


@contextmanager
def deadline_in_force(seconds: float | None) -> Iterator[None]:
    """
    Declare the outer deadline every model call underneath this runs under.

    **The wrapper cannot see an outer deadline, so the caller says it** (#385).
    A ``wait_for`` several frames above :func:`~ai_common.call_log.call.llm_call` leaves
    nothing the wrapper can read, and a call that deadline cut short would
    otherwise be a ``TRANSPORT_PROBLEM`` with no bound beside it.

    ``None`` declares *no outer deadline*, which is a statement; not entering
    this at all leaves the calls *undeclared*, which is the absence of one.
    The two are different rows (:class:`Deadline`).

    **Named nowhere in scope** (``src/eval/``, ``scripts/``). It is the
    building block of :func:`with_deadline` and :func:`without_deadline`,
    which declare inside the coroutine they return, and that is the only form
    a declaration takes there (#435 review rounds 1–3, ADR 0007). A ``with``
    block declares for the code *written* inside it, and a contextvar is read
    where a coroutine *runs*. A coroutine built in the block and run after
    it — assigned, returned, appended to a list — ran under whatever was
    outside, and three spellings of that were each measured green against a
    static check of the block. ``tests/test_case_attribution.py`` refuses the
    name in scope.

    **The declared bound, not the remaining budget.** A call made late under a
    90 s declaration records 90. What was left when it started is not what
    anybody chose, and comparing cells by it would compare scheduling.

    **A declaration never loosens a bound already in force** (#435 review
    round 5). Nested under an outer bound, the call is cut off by whichever
    fires first, so the row records the tighter of the two declared bounds:
    ``with_deadline(120, ...)`` inside ``with_deadline(30, ...)`` records 30,
    not 120, and ``None`` inside a bound records the bound. Both are still
    *declared* bounds, not a remaining budget. Before, the inner declaration
    replaced the outer one, and a call a 30 s deadline stopped was written as
    bounded at 120 — #385's misrecording, in a row the register counts as
    declared and so never reports. Held here rather than in each wrapper, so
    both wrappers, and anything else built on this, keep it.

    A contextvar, so a declaration reaches every call that runs inside it,
    and every Task created inside it, since a Task copies the context.

    Raises:
        ValueError: on a bound that is not a positive finite real number, at
            the declaration, so a bad value is found on the first run and
            before a model call is paid for (:func:`_bound`). Zero and
            negatives are #385's; NaN and infinity are refused too, because
            *no bound* is spelled ``None`` and a second spelling of it would be
            a state the columns lack.
    """
    bound = None if seconds is None else _bound(seconds, "deadline_in_force")
    outer = _current_deadline.get()
    if outer.seconds is not None and (bound is None or outer.seconds < bound):
        bound = outer.seconds
    deadline = Deadline(declared=True, seconds=bound)
    token = _current_deadline.set(deadline)
    try:
        yield
    finally:
        _current_deadline.reset(token)


def with_deadline(seconds: float, coro: Coroutine[object, object, _T]) -> Coroutine[object, object, _T]:
    """
    ``coro`` under an outer deadline of ``seconds``, imposed and declared at once.

    **The only way a bound is imposed in scope** (#435 review round 2). The
    returned coroutine enters :func:`deadline_in_force` with the bound and
    awaits ``asyncio.wait_for(coro, seconds)`` inside it. From Python 3.12
    ``wait_for`` awaits a coroutine directly, in the current Task, under
    ``asyncio.timeout`` (earlier versions wrapped it in a Task created there,
    which copies the declaration too), so ``coro`` and everything it starts
    runs inside the declaration, wherever the returned coroutine is awaited: built in one place and awaited in another, the bound still
    reaches the rows. That is the property the lexical pairing it replaced
    could not have, and why no static clause has to ask where it is awaited.

    The same plain-function shape as :func:`with_case`, for the same reason:
    a refusal is raised at the call, not when the result is awaited.

    Raises:
        ValueError: when ``seconds`` is not a positive finite real number —
            ``None`` included, since this imposes a deadline and *no deadline*
            is declared at the root with :func:`without_deadline`.
        TypeError: when ``coro`` is not a coroutine. A Task copied its context
            when it was created, outside this declaration. What
            :func:`with_case` says it cannot see, this cannot see either.

        On either, ``coro`` is closed, and so is every unstarted coroutine
        passed to it as an argument, transitively, and inside a tuple, list,
        set or frozenset, or a dict's key or value, so passed, of those exact types
        (:func:`_close_unstarted`): a refused
        ``with_deadline(0, with_case("c", stage(...)))`` would otherwise
        report the stage's coroutine as never awaited (#459). So
        ``with_deadline(0, run_all(my_list))`` closes ``my_list``'s. What a
        closure captures is not looked at, and neither is a ``coro`` that is
        not a coroutine, a list included: both are still the caller's.
    """
    try:
        if seconds is None:
            raise ValueError(
                "with_deadline(None, ...): this imposes a deadline; declare no "
                "deadline at the root with without_deadline(...)."
            )
        bound = _bound(seconds, "with_deadline")
        if not inspect.iscoroutine(coro):
            raise TypeError(
                f"with_deadline({seconds!r}, ...) needs a coroutine, "
                f"got {type(coro).__name__}: a Task copied its context when it "
                f"was created, outside this declaration."
            )
    except (ValueError, TypeError):
        _close_unstarted(coro)
        raise
    return _with_deadline(bound, coro)


async def _with_deadline(seconds: float, coro: Coroutine[object, object, _T]) -> _T:
    with deadline_in_force(seconds):
        return await asyncio.wait_for(coro, seconds)


def without_deadline(coro: Coroutine[object, object, _T]) -> Coroutine[object, object, _T]:
    """
    ``coro``, declared to run under no outer deadline.

    **The root's declaration** (#435 review round 3). Every judged entry point
    awaits ``without_deadline(main())`` inside ``call_log_run``: none of them
    imposes a deadline above ``main()``, and saying so is what lets an
    *undeclared* row mean *forgotten*. Bounds below it come from
    :func:`with_deadline`, which overrides this for the calls inside it.

    **A coroutine wrapper, as** :func:`with_deadline` **is, and for the same
    reason.** The declaration is made inside the coroutine this returns, so it
    holds wherever that coroutine runs. The root used to be a ``with
    deadline_in_force(None)`` block, and a ``main()`` built in it and run after
    it — ``pending = main()``, ``return main()``, ``coros.append(main())`` —
    ran undeclared under a static check that had read the block.

    **Only at a root.** *No deadline* is a statement about the whole process.
    Below a root, inside a caller's :func:`with_deadline`, it would be false.
    The runtime keeps the caller's tighter bound regardless
    (:func:`deadline_in_force`), and the static test names the site: it
    refuses this in any function that anything in the tree calls or names —
    another function, or module-level code — except the
    ``asyncio.run(f(...))`` that starts the process.

    Raises:
        TypeError: at the call, when ``coro`` is not a coroutine. A Task copied
            its context when it was created, outside this declaration.
    """
    if not inspect.iscoroutine(coro):
        raise TypeError(
            f"without_deadline(...) needs a coroutine, got {type(coro).__name__}: "
            f"a Task copied its context when it was created, outside this declaration."
        )
    return _without_deadline(coro)


async def _without_deadline(coro: Coroutine[object, object, _T]) -> _T:
    with deadline_in_force(None):
        return await coro


def _close_unstarted(coro: object) -> None:
    """
    Close a refused coroutine, and every unstarted coroutine it was handed.

    A coroutine that has not started keeps its arguments in its frame, so a
    wrapper's coroutine (``_with_case``'s, a stage's) can be found there and
    closed with it — and inside a tuple, list, set, frozenset, or a dict's key or value,
    passed as an argument, of those exact types (:func:`_coroutines_in`), transitively,
    since ``run_all(*coros)`` holds its arguments in
    a ``*args`` tuple (#460 item 8: ``with_deadline(0, run_all(with_case("c",
    stage())))`` reported both as never awaited when only the arguments
    themselves were looked at). So ``with_deadline(0, run_all(my_list))``
    closes the unstarted coroutines in ``my_list``: they were handed to the
    refused coroutine to run. Only ``CORO_CREATED`` ones: a coroutine that
    has started belongs to whoever is running it.

    Only the *parameters* are looked at (:func:`_arguments`), not the rest of
    the frame's locals: on 3.13 those include a closure's free variables, and
    a closure is never handed what it closes over — ``runner()`` gathering a
    ``pending`` list it captured closed all of ``pending`` (#499 review round
    2). And only a coroutine is looked inside: a refused argument that is not
    one — a list of coroutines passed where one belongs, a Task, a generator
    — is the caller's still, and nothing in it is closed (#499 review round
    1). **What this cannot tell apart**: a parameter's default is in the
    frame as though it had been passed, so ``async def runner(cs=PENDING)``
    closes ``PENDING``'s coroutines. Nothing on the coroutine reaches the
    function whose defaults they are, and a default holding coroutines,
    which can be awaited once, is already broken on the second call. Nor
    can it tell a coroutine already handed to ``asyncio.create_task``: it
    stays ``CORO_CREATED`` until the loop first steps it, so one passed
    inside a container is closed under a live Task, as :func:`with_case`
    says of one passed directly.
    """
    if not inspect.iscoroutine(coro) or inspect.getcoroutinestate(coro) != inspect.CORO_CREATED:
        return
    handed = _arguments(coro)
    coro.close()
    for inner in _coroutines_in(handed):
        _close_unstarted(inner)


def _arguments(coro: Coroutine[object, object, object]) -> list[object]:
    """
    The values an unstarted coroutine's parameters hold: positional, keyword-
    only, ``*args`` and ``**kwargs``, in ``co_varnames``'s order, where the
    parameters come first.
    """
    code = coro.cr_code
    count = (
        code.co_argcount + code.co_kwonlyargcount
        + bool(code.co_flags & inspect.CO_VARARGS) + bool(code.co_flags & inspect.CO_VARKEYWORDS)
    )
    frame = coro.cr_frame.f_locals
    return [frame[name] for name in code.co_varnames[:count] if name in frame]


def _coroutines_in(held: object) -> Iterator[Coroutine[object, object, object]]:
    """
    The coroutines ``held`` is or contains, through tuples, lists, sets,
    frozensets and dicts, keys and values — those exact types, not a subclass of
    one (#499 review round 7 took the keys). Iterating them
    runs no code of anyone's; a subclass may override ``__iter__`` or
    ``values``, and a ``Batch(dict)`` passed as ``self`` is an object with
    behaviour, not a container handed over (#499 review round 3). For the
    same reason a ``deque`` or any other iterable is not looked inside.
    """
    stack, seen = [held], set()
    while stack:
        value = stack.pop()
        if id(value) in seen:  # a container that holds itself
            continue
        seen.add(id(value))
        if inspect.iscoroutine(value):
            yield value
        elif type(value) in (tuple, list, set, frozenset):
            stack.extend(value)
        elif type(value) is dict:
            stack.extend(value)  # the keys
            stack.extend(value.values())


@contextmanager
def call_context(context: CallContext) -> Iterator[None]:
    """
    Publish one call to the socket for the duration of the model invocation.

    ``reset`` in a ``finally`` rather than setting back to ``None``: the two
    differ when contexts nest, and the token restores whatever was there before
    rather than asserting that nothing was.
    """
    token = _current_call.set(context)
    try:
        yield
    finally:
        _current_call.reset(token)


class RunRegistry:
    """
    The process's run row, built once and written on first use.

    **Built lazily and written even more lazily.** Constructing the row shells
    out to git, so a process that never calls a model never pays for it; and the
    row is only *written* when a call or an attempt is about to be recorded —
    by the recorder or by the socket patch's writers (#432) — so a run that
    recorded nothing leaves nothing behind.

    ``written`` is set only after a successful insert. A failed one leaves the
    flag down so the next call retries — which matters because ``llm_call.run_id``
    is a foreign key, and every call row in a run whose run row never landed
    would fail too.

    **The concurrent case needs no lock.** Two panelists starting at once can
    both find ``written`` false and both insert; the statement is
    ``ON CONFLICT DO NOTHING``, so the second is a no-op. A lock would not help
    anyway — it cannot be held across the ``await`` that does the writing.

    **The seam counters are the run's half of the header condition** (#15):
    ``seam_matched`` counts every request the socket captured in this process,
    inside a call or not, and ``seam_unmatched`` every request it saw and passed
    through. They are in-process counts that the entry-point seam
    (:mod:`ai_common.call_log.run`) writes at ``finish_run`` into the ``llm_run``
    columns of the same names. Those *do*
    take a lock — they are plain increments, held for nothing but the
    increment, and the sync client may be on any thread. ``attempts_written``
    counts the attempt rows the repository reported landed, under the same lock;
    the seam's exit report sets it against ``seam_matched`` (#433), so a
    matched request whose row was lost is a number rather than a subtraction
    nobody does. It is not written to ``llm_run``: ``COUNT(llm_attempt)`` is
    that column, and a stored copy could only disagree with it. ``unattributed`` is the
    ``seq`` of an attempt outside any call: its order among this run's
    unattributed attempts, the only order the socket can give a request it
    cannot attribute.

    **Building the row does take a lock, and not that one.** Since #432 the
    socket asks for the row from whatever thread a sync ``httpx.Client`` runs
    on, and two threads that both found no row would each build one, each with
    its own ``uuid4``: two ``run_id`` on the attempts, and one run opened (the
    first to insert wins). Measured by rev-agent-432 on #432's pull request:
    two threads behind a barrier and a 50 ms build gave two ``run_id``, 5 runs
    of 5. So :meth:`row` takes ``_build_lock`` on every call and checks under
    it, with no unlocked fast path, for the reason :mod:`ai_common.call_log.engine` gives
    for its own lazy builds: a double-checked lock makes each check redundant
    alone and so untestable alone. It is a lock of its own because the build
    runs git, and holding the counters' lock across a subprocess would stall
    every count in the process behind it.

    **The lock can block an event loop** (#449): when a sync client's thread is
    first to build, an ``AsyncClient`` request on the loop thread that asks for
    the row meanwhile waits on ``_build_lock`` for the git subprocess, with
    the loop blocked. It happens at most once per process, for the length of
    one build, and only in a process that sends through both clients, which
    none does today (``socket_patch``, *The writer follows the client*). Not
    fixed. Building off the loop would need ``to_thread`` here, which the sync
    path cannot await. Building eagerly at the seam's entry would remove the
    race, but it would also make every seamed process pay for git, including
    one that never calls a model, and that is the point of building lazily.
    """

    def __init__(self) -> None:
        self._row = None
        self.written = False
        self._build_lock = threading.Lock()
        self._lock = threading.Lock()
        self.seam_matched = 0
        self.seam_unmatched = 0
        self.attempts_written = 0
        self.unattributed = 0

    def count_matched(self, *, attributed: bool) -> int | None:
        """
        Count one captured request. Returns the next unattributed ``seq`` when
        the request belongs to no call, ``None`` when the call's tally gives it.
        """
        with self._lock:
            self.seam_matched += 1
            if attributed:
                return None
            self.unattributed += 1
            return self.unattributed

    def count_unmatched(self) -> None:
        """Count one request the socket saw and passed through untouched."""
        with self._lock:
            self.seam_unmatched += 1

    def count_attempt_written(self) -> None:
        """Count one attempt row the repository reported written."""
        with self._lock:
            self.attempts_written += 1

    def row(self):
        """The ``LlmRun`` for this process, built once, on first ask, by one thread."""
        with self._build_lock:
            if self._row is None:
                self._row = _build_run_row()
            return self._row

    def reset(self) -> None:
        """Forget the run. For tests, and for a process starting a second run."""
        with self._build_lock:
            self._row = None
        self.written = False
        with self._lock:
            self.seam_matched = 0
            self.seam_unmatched = 0
            self.attempts_written = 0
            self.unattributed = 0


def _build_run_row():
    """
    One row describing this process: where it ran, from what code, and when.

    Imported inside the function for the same reason everything heavy in this
    package is: the models pull SQLAlchemy, and a process that logs nothing
    should not pay for it. The commit and the dirty paths are the application's
    to say (``CallLogSettings.code_version``): counted from this file, the
    repository's root would be the environment's once the log is an installed
    package, and the row would name no commit with nothing raised (#588).
    """
    from ai_common.call_log.models import LlmRun

    settings = registered()
    commit, dirty_paths = settings.code_version()
    return LlmRun(
        run_id=uuid.uuid4(),
        project=settings.project,
        entry_point=_entry_point(),
        commit_sha=commit,
        # The paths, not a boolean — departure 1. An empty list is a clean tree
        # and `["<git unavailable>"]` reads as dirty, which is what
        # `git.git_version` intends: an unverifiable tree should never look
        # reproducible.
        git_dirty_paths=dirty_paths,
        started_at=datetime.now(timezone.utc),
        hostname=socket.gethostname(),
    )


def _entry_point() -> str:
    """
    What was run, as a name rather than a path.

    ``sys.argv[0]`` is the script; under ``python -m`` it is the module's file
    and under an interactive interpreter it is empty, which is why the fallback
    exists rather than letting a ``NOT NULL`` column decide. The basename and
    not the full path: the path is this machine's, and `hostname` already
    records which machine that was.
    """
    argv0 = sys.argv[0] if sys.argv else ""
    return os.path.basename(argv0) or "<interactive>"


# One registry per process, for the same reason the engines are process-wide:
# every writer in the process belongs to one run.
RUN = RunRegistry()


def reset_run() -> None:
    """Forget the process's run. For tests."""
    RUN.reset()
