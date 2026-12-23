"""
The case and the deadline in force (#435): ``with_case``, ``deadline_in_force``
and what is built on them, and the two forgotten-context registers.

**Observed at the call row.** Each test drives
:func:`ai_common.call_log.call.llm_call` with a fake runnable, and reads what
reached the repository boundary, which is a list. The log is enabled through the
gate's own inputs, as ``test_db_capture``'s ``wrapper`` fixture does, so nothing
here can reach a database.

Expected values are literals: the case ids, the deadline columns, the warning
text and the report line.
"""
import asyncio
import collections
import inspect
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from ai_common.call_log import engine as engine_module
from ai_common.call_log.capture import context as context_module
from ai_common.call_log.capture import recorder
from ai_common.call_log.capture.context import (
    deadline_in_force, reset_run, with_case, with_deadline, without_deadline,
)
from ai_common.call_log.models import LlmRun
from ai_common.call_log.call import llm_call, llm_call_sync

RUN_ID = uuid.UUID("77777777-7777-4777-8777-777777777777")
WHEN = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
MODEL_PARAMS = {"model": "deepseek-v4-flash-0731", "model_provider": "openrouter"}


@pytest.fixture(autouse=True)
def _clean_run():
    reset_run()
    yield
    reset_run()


@pytest.fixture
def rows(monkeypatch):
    """Enable the log through the gate's inputs and collect call rows in a list."""
    collected = []

    async def record_call(row):
        collected.append(row)
        return True

    def record_call_sync(row):
        collected.append(row)
        return True

    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)
    monkeypatch.setattr(
        engine_module, "registered",
        lambda: SimpleNamespace(project="a-project", db_url=lambda: "postgresql://h/d"),
    )
    monkeypatch.setattr(recorder, "record_call", record_call)
    monkeypatch.setattr(recorder, "record_call_sync", record_call_sync)
    monkeypatch.setattr(
        context_module, "_build_run_row",
        lambda: LlmRun(
            run_id=RUN_ID, entry_point="probe.py", commit_sha="c6cf492",
            git_dirty_paths=[], started_at=WHEN, hostname="workstation",
        ),
    )
    return collected


class _Runnable:
    """A built runnable that yields to the loop once, so gathered calls interleave."""

    async def ainvoke(self, prompt):
        await asyncio.sleep(0)
        message = SimpleNamespace(content="{}", response_metadata={}, usage_metadata={})
        return {"raw": message, "parsed": object(), "parsing_error": None}

    def invoke(self, prompt):
        message = SimpleNamespace(content="{}", response_metadata={}, usage_metadata={})
        return {"raw": message, "parsed": object(), "parsing_error": None}


async def _one(prompt: str, stage: str = "A2"):
    return await llm_call(
        _Runnable(), prompt, model_params=MODEL_PARAMS, stage=stage, metadata={"prompt": prompt},
    )


# --------------------------------------------------------------------------
# with_case
# --------------------------------------------------------------------------


def test_gathered_calls_under_with_case_each_carry_their_own_case(rows):
    """
    The shape #21 measured: a ``with`` around a gather stamps every case with
    the first's id; ``with_case`` per coroutine gives each its own.
    """
    async def main():
        await asyncio.gather(
            with_case("gdpr_art5_case1", _one("p1")),
            with_case("gdpr_art6_case2", _one("p2")),
            with_case("synthetic:a2_examples_3", _one("p3")),
        )

    asyncio.run(main())

    assert {row.call_metadata["prompt"]: row.case_id for row in rows} == {
        "p1": "gdpr_art5_case1",
        "p2": "gdpr_art6_case2",
        "p3": "synthetic:a2_examples_3",
    }
    assert len({row.call_id for row in rows}) == 3


def test_with_case_returns_the_coroutine_s_own_value_and_clears_after(rows):
    async def main():
        result = await with_case("gdpr_art5_case1", _one("p1"))
        return result, context_module.current_case()

    result, after = asyncio.run(main())

    assert rows[0].case_id == "gdpr_art5_case1"
    assert result.cost is None
    assert after is None


def test_with_case_re_raises_and_still_clears(rows):
    class Boom(Exception):
        pass

    async def fails():
        raise Boom()

    async def main():
        with pytest.raises(Boom):
            await with_case("gdpr_art5_case1", fails())
        return context_module.current_case()

    assert asyncio.run(main()) is None


def test_with_case_refuses_a_task_that_already_copied_its_context(rows):
    """
    A Task snapshots the context when it is created, so a case set by
    ``with_case`` afterwards would not reach it and its row would read null
    under a wrap that looks right (#458). Refused at the call itself, not when
    its result is awaited (#435 review round 2): under
    ``gather(..., return_exceptions=True)`` a refusal raised on await became a
    list element while the Task ran on.
    """
    async def main():
        task = asyncio.ensure_future(_one("early"))
        with pytest.raises(TypeError):
            with_case("gdpr_art5_case1", task)
        await task

    asyncio.run(main())

    assert [r.case_id for r in rows] == [None]


# --------------------------------------------------------------------------
# deadline_in_force
# --------------------------------------------------------------------------


def _call(flavour: str, runnable=None):
    runnable = runnable or _Runnable()
    if flavour == "async":
        return asyncio.run(llm_call(runnable, "p", model_params=MODEL_PARAMS, stage="A2"))
    return llm_call_sync(runnable, "p", model_params=MODEL_PARAMS, stage="generate")


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_undeclared_deadline_reaches_the_row_as_undeclared(rows, flavour):
    _call(flavour)

    assert (rows[0].outer_deadline_declared, rows[0].outer_deadline_seconds) == (False, None)


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_deadline_declared_none_reaches_the_row_as_declared_with_no_bound(rows, flavour):
    with deadline_in_force(None):
        _call(flavour)

    assert (rows[0].outer_deadline_declared, rows[0].outer_deadline_seconds) == (True, None)


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_declared_bound_reaches_the_row_as_that_bound(rows, flavour):
    with deadline_in_force(90):
        _call(flavour)

    assert (rows[0].outer_deadline_declared, rows[0].outer_deadline_seconds) == (True, 90.0)


@pytest.mark.parametrize(
    "seconds", [0, -1, -0.5, float("nan"), float("inf"), True, False, "90", 10**400],
)
def test_a_bound_that_is_not_a_positive_finite_number_raises_before_any_call(rows, seconds):
    """
    #385: a declaration of 0 or less raises at the declaration, so the bug is
    found on the first run and before a model call is paid for. NaN and
    infinity too: *no bound* is spelled ``None``, and a second spelling of it
    would be a fourth state the three-state columns cannot hold. A ``bool``,
    which Python counts as a number, and a string are refused as ``ValueError``
    too, so a bound is either recorded as what it says or refused (#458). So is
    an ``int`` past the float range, which ``float()`` refuses with
    ``OverflowError`` (#435 review round 2).
    """
    invoked = []

    class Spy(_Runnable):
        async def ainvoke(self, prompt):
            invoked.append(prompt)
            return await super().ainvoke(prompt)

    with pytest.raises(ValueError):
        with deadline_in_force(seconds):
            _call("async", Spy())

    assert invoked == []
    assert rows == []


def test_the_declared_bound_is_recorded_and_not_the_remaining_budget(rows):
    """
    The wrapper cannot see how much of the budget is left, and must not try:
    a call made late under a 90 s declaration records 90, not what remained.
    """
    async def main():
        with deadline_in_force(90):
            await asyncio.sleep(0.01)
            await _one("late")

    asyncio.run(main())

    assert rows[0].outer_deadline_seconds == 90.0


def test_an_inner_declaration_is_undone_on_exit(rows):
    with deadline_in_force(90):
        with deadline_in_force(30):
            _call("sync")
        _call("sync")
    _call("sync")

    assert [(r.outer_deadline_declared, r.outer_deadline_seconds) for r in rows] == [
        (True, 30.0), (True, 90.0), (False, None),
    ]


def test_gathered_calls_inherit_the_declaration_they_were_gathered_under(rows):
    """``asyncio.wait_for`` and ``gather`` run the call in a Task that copies the context."""
    async def main():
        with deadline_in_force(240):
            await asyncio.wait_for(
                asyncio.gather(with_case("gdpr_art5_case1", _one("p1")),
                               with_case("gdpr_art6_case2", _one("p2"))),
                timeout=240,
            )

    asyncio.run(main())

    assert [(r.outer_deadline_declared, r.outer_deadline_seconds) for r in rows] == [
        (True, 240.0), (True, 240.0),
    ]


# --------------------------------------------------------------------------
# with_deadline: a bound imposed and declared in one act
# --------------------------------------------------------------------------


def test_with_deadline_records_its_bound_wherever_its_coroutine_is_awaited(rows):
    """
    N1 of #435 review round 2, at run time. Built inside a root's ``None``
    and awaited after it, or built and awaited outside any declaration, the
    call records the bound ``with_deadline`` imposed: the declaration is made
    where the coroutine runs, not where it was written.
    """
    async def main():
        with deadline_in_force(None):
            pending = with_deadline(120, _one("built inside, awaited after"))
        await pending
        await with_deadline(30, _one("outside any declaration"))

    asyncio.run(main())

    assert [(r.call_metadata["prompt"], r.outer_deadline_declared, r.outer_deadline_seconds)
            for r in rows] == [
        ("built inside, awaited after", True, 120.0),
        ("outside any declaration", True, 30.0),
    ]


def test_with_deadline_imposes_the_deadline_it_declares():
    class Slow(_Runnable):
        async def ainvoke(self, prompt):
            await asyncio.sleep(5)

    async def main():
        await with_deadline(0.01, llm_call(Slow(), "p", model_params=MODEL_PARAMS, stage="A2"))

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(main())


@pytest.mark.parametrize("seconds", [None, 0, -1, float("inf"), True, "90", 10**400])
def test_with_deadline_refuses_a_bad_bound_at_the_call_and_closes_the_coroutine(seconds):
    async def never():
        raise AssertionError("ran")

    coro = never()

    with pytest.raises(ValueError):
        with_deadline(seconds, coro)

    assert coro.cr_frame is None  # closed, so never reported as never awaited


def test_with_deadline_says_where_no_deadline_is_declared():
    """``None`` is refused with the message that names the root's declaration, not as a non-number."""
    async def never():
        pass

    coro = never()

    with pytest.raises(ValueError, match=r"declare no deadline at the root with without_deadline"):
        with_deadline(None, coro)


def test_a_refusal_closes_the_coroutines_the_refused_one_holds():
    """
    #459: ``with_deadline(0, with_case("c", stage(...)))`` used to close the
    outer coroutine only, and Python then reported the stage's as never
    awaited. Every unstarted coroutine held as an argument is closed with it.
    """
    async def stage():
        raise AssertionError("ran")

    inner = stage()

    with pytest.raises(ValueError):
        with_deadline(0, with_case("c", inner))

    assert inner.cr_frame is None


async def _run_one(c):
    return c


async def _run_all(*cs):
    return cs


@pytest.mark.parametrize("hold", [
    lambda wc: _run_one(wc),  # the control: held directly in a local
    lambda wc: _run_all(wc),  # in a `*args` tuple (#460 item 8, measured)
    lambda wc: _run_one([wc]),
    lambda wc: _run_one({wc}),
    lambda wc: _run_one({"k": wc}),
    lambda wc: _run_one({wc: "k"}),  # a key (#499 review round 7)
    lambda wc: _run_one([("k", {"k": wc})]),  # containers inside containers
], ids=["local", "tuple", "list", "set", "dict-value", "dict-key", "nested"])
def test_a_refusal_closes_the_coroutines_held_inside_containers(hold):
    """
    #460 item 8: ``with_deadline(0, run_all(with_case("c", stage())))``
    reported both coroutines as never awaited, because only a coroutine held
    directly in a frame's locals was closed. Tuples, lists, sets and dict
    values are looked inside too, transitively.
    """
    async def stage():
        raise AssertionError("ran")

    inner = stage()
    wrapped = with_case("c", inner)

    with pytest.raises(ValueError):
        with_deadline(0, hold(wrapped))

    assert (wrapped.cr_frame, inner.cr_frame) == (None, None)


@pytest.mark.parametrize("refuse", [
    lambda pending: with_deadline(60, pending),
    lambda pending: with_case(pending, "gdpr_art5_case1"),  # the swapped-argument path
], ids=["with_deadline", "with_case"])
def test_a_refused_argument_that_is_not_a_coroutine_is_not_looked_inside(refuse):
    """
    #499 review round 1: ``with_deadline(60, pending)``, ``pending`` a list of
    coroutines the caller still holds, closed ``pending[0]`` once the walk
    into containers (#460 item 8) ran from the argument itself. Only what a
    refused *coroutine* holds is looked inside.
    """
    async def stage():
        raise AssertionError("ran")

    pending = [stage()]

    with pytest.raises(TypeError):
        refuse(pending)

    assert inspect.getcoroutinestate(pending[0]) == "CORO_CREATED"
    pending[0].close()


def test_a_refusal_leaves_what_a_closure_captured_alone():
    """
    #499 review round 2: on 3.13 an unstarted frame's locals include its free
    variables, and walking them closed a ``pending`` list the refused
    ``runner()`` had captured, never been handed. Only parameters are walked.
    """
    async def stage():
        raise AssertionError("ran")

    pending = [stage(), stage()]

    async def runner():
        return await asyncio.gather(*pending)

    with pytest.raises(ValueError):
        with_deadline(0, runner())

    assert [inspect.getcoroutinestate(c) for c in pending] == ["CORO_CREATED", "CORO_CREATED"]
    for c in pending:
        c.close()


class _Batch(dict):
    async def run(self):
        return await asyncio.gather(*self.values())


@pytest.mark.parametrize("make", [
    lambda c: _Batch(a=c).run(),
    lambda c: _gather_list(collections.deque([c])),
], ids=["dict-subclass-as-self", "deque"])
def test_a_refusal_looks_inside_the_named_container_types_only(make):
    """
    #499 review round 3: ``_Batch(dict)``, passed as ``self``, had its
    coroutines closed; a subclass may run code when iterated, and is an
    object, not a container handed over. Exact types only, as the docstring
    names them; a deque is not one either.
    """
    async def stage():
        raise AssertionError("ran")

    held = stage()

    with pytest.raises(ValueError):
        with_deadline(0, make(held))

    assert inspect.getcoroutinestate(held) == "CORO_CREATED"
    held.close()


async def _every_kind(a, /, b, *args, k, **kw):
    return a, b, args, k, kw


async def _captures(c):
    return await (lambda: c)()  # a parameter that is also a closure's cell


async def _gather_list(cs):
    return cs


_PENDING_DEFAULT: list = []


async def _defaulted(cs=_PENDING_DEFAULT):
    return cs


@pytest.mark.parametrize("hand, count", [
    (lambda c: _every_kind(c[0], c[1], c[2], k=c[3], z=c[4]), 5),
    (lambda c: _captures(c[0]), 1),
    # A list passed as an argument was handed to run, and is closed (#460 item 8).
    (lambda c: _gather_list(list(c)), 2),
    # The trade: a default is in the frame as though passed, and nothing on
    # the coroutine reaches the function whose default it is.
    (lambda c: (_PENDING_DEFAULT.extend(c), _defaulted())[1], 1),
], ids=["every-parameter-kind", "parameter-in-a-cell", "a-list-argument", "a-default"])
def test_a_refusal_closes_what_every_kind_of_parameter_holds(hand, count):
    async def stage():
        raise AssertionError("ran")

    held = [stage() for _ in range(count)]

    try:
        with pytest.raises(ValueError):
            with_deadline(0, hand(held))
    finally:
        _PENDING_DEFAULT.clear()

    assert [inspect.getcoroutinestate(c) for c in held] == ["CORO_CLOSED"] * count


def test_with_deadline_refuses_a_task_at_the_call(rows):
    async def main():
        task = asyncio.ensure_future(_one("early"))
        with pytest.raises(TypeError):
            with_deadline(30, task)
        await task

    asyncio.run(main())

    assert [(r.outer_deadline_declared, r.outer_deadline_seconds) for r in rows] == [(False, None)]


# --------------------------------------------------------------------------
# without_deadline: the root's declaration, as a coroutine wrapper
# --------------------------------------------------------------------------


def test_without_deadline_declares_none_wherever_its_coroutine_runs(rows):
    """
    R3-1 of #435 review round 3, at run time: the root's ``main()`` built in
    one place and run in another is declared, because the declaration is made
    inside the coroutine ``without_deadline`` returns.
    """
    async def main():
        coros = [without_deadline(_one("appended, run later"))]
        await asyncio.gather(*coros)
        await without_deadline(with_deadline(30, _one("a bound below the root")))

    asyncio.run(main())

    assert [(r.call_metadata["prompt"], r.outer_deadline_declared, r.outer_deadline_seconds)
            for r in rows] == [
        ("appended, run later", True, None),
        ("a bound below the root", True, 30.0),
    ]


def test_without_deadline_refuses_a_task_at_the_call(rows):
    async def main():
        task = asyncio.ensure_future(_one("early"))
        with pytest.raises(TypeError):
            without_deadline(task)
        await task

    asyncio.run(main())

    assert [(r.outer_deadline_declared, r.outer_deadline_seconds) for r in rows] == [(False, None)]


# --------------------------------------------------------------------------
# Nested declarations: never looser than the bound already in force
# --------------------------------------------------------------------------


def _deadline_of(rows):
    return [(r.call_metadata["prompt"], r.outer_deadline_declared, r.outer_deadline_seconds)
            for r in rows]


@pytest.mark.parametrize("outer, inner, recorded", [
    (30, 120, 30.0),
    (120, 30, 30.0),
    (60, 60, 60.0),
])
def test_a_nested_bound_records_the_tighter_of_the_two(rows, outer, inner, recorded):
    """
    R5-1 of #435 review round 5: the call is cut off by whichever bound fires
    first, so the row records the tighter one, in either nesting order.
    """
    asyncio.run(with_deadline(outer, with_deadline(inner, _one("nested"))))

    assert _deadline_of(rows) == [("nested", True, recorded)]


def test_a_bound_survives_a_cell_that_declares_its_own_looser_one(rows):
    """The review's probe: ``without_deadline(with_deadline(30, cell()))``, ``cell`` declaring 120."""
    async def cell():
        return await with_deadline(120, _one("leaf"))

    asyncio.run(without_deadline(with_deadline(30, cell())))

    assert _deadline_of(rows) == [("leaf", True, 30.0)]


def test_no_deadline_inside_a_bound_records_the_bound(rows):
    """``without_deadline`` below a bound cannot claim *no deadline*; and the root's *none* stands alone."""
    async def main():
        await with_deadline(90, without_deadline(_one("none inside a bound")))
        await without_deadline(_one("none at the root"))

    asyncio.run(main())

    assert _deadline_of(rows) == [
        ("none inside a bound", True, 90.0),
        ("none at the root", True, None),
    ]


def test_the_tighter_bound_is_undone_with_its_declaration(rows):
    with deadline_in_force(30):
        with deadline_in_force(120):
            _call("sync")
        with deadline_in_force(None):
            _call("sync")
    with deadline_in_force(120):
        _call("sync")

    assert [(r.outer_deadline_declared, r.outer_deadline_seconds) for r in rows] == [
        (True, 30.0), (True, 30.0), (True, 120.0),
    ]


# --------------------------------------------------------------------------
# with_case refuses a case id that names no case
# --------------------------------------------------------------------------


@pytest.mark.parametrize("case_id", ["", None, 5, SimpleNamespace(case_id="gdpr_art5_case1")])
def test_with_case_refuses_a_case_id_that_is_not_a_non_empty_str(case_id):
    """
    R5-2 of #435 review round 5. ``""`` passes ``stage_call``'s ``is None``
    test while naming no case; ``None`` reads as the product path's; and a
    ``TestCase`` passed for its ``case_id`` reaches the row write, which fails
    and loses the call row. Refused at the call, with the coroutine closed.
    """
    async def stage():
        raise AssertionError("ran")

    coro = stage()

    with pytest.raises(TypeError, match="needs a non-empty str case id"):
        with_case(case_id, coro)

    assert coro.cr_frame is None


def test_with_case_closes_both_arguments_when_they_are_swapped():
    async def stage():
        raise AssertionError("ran")

    coro = stage()

    with pytest.raises(TypeError):
        with_case(coro, "gdpr_art5_case1")

    assert coro.cr_frame is None


# --------------------------------------------------------------------------
# The two forgotten-context registers
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_registers():
    context_module.reset_forgotten()
    yield
    context_module.reset_forgotten()


def test_a_call_through_the_wrapper_alone_is_never_counted(rows):
    """The registers count what an application's adapter observes, not what the log records."""
    from ai_common.call_log.capture.context import UNATTRIBUTED, UNDECLARED_DEADLINES

    _call("sync")
    _call("async")

    assert UNATTRIBUTED.by_stage() == {}
    assert UNDECLARED_DEADLINES.by_stage() == {}
    assert (UNATTRIBUTED.total(), UNDECLARED_DEADLINES.total()) == (0, 0)


@pytest.mark.parametrize("register, made, forgotten, line", [
    ("UNATTRIBUTED", {}, {}, "Call log: no judge call was made, so no case was checked."),
    ("UNATTRIBUTED", {"A2": 2}, {}, "Call log: every judge call named its case (2 of 2)."),
    ("UNATTRIBUTED", {"A2": 1, "C": 5}, {"A2": 3, "B": 1},
     "Call log: 4 of 10 judge calls named no case (A2: 3, B: 1), written with a null case_id."),
    ("UNATTRIBUTED", {}, {"C": 1},
     "Call log: 1 of 1 judge call named no case (C: 1), written with a null case_id."),
    ("UNDECLARED_DEADLINES", {}, {},
     "Call log: no judge call was made, so no outer deadline was checked."),
    ("UNDECLARED_DEADLINES", {"B": 7}, {},
     "Call log: every judge call declared its outer deadline (7 of 7)."),
    ("UNDECLARED_DEADLINES", {}, {"B": 2, "A1": 1},
     "Call log: 3 of 3 judge calls declared no outer deadline (A1: 1, B: 2), "
     "written as undeclared."),
])
def test_the_registers_report_lines(register, made, forgotten, line):
    """
    Every call is counted and the forgotten ones by stage; a run that made no
    judge call says so rather than that every one was in order (#435 review
    round 2).
    """
    from ai_common.call_log.capture import context
    from ai_common.call_log.capture.context import reset_forgotten

    reset_forgotten()
    for counts, was_forgotten in ((made, False), (forgotten, True)):
        for stage, n in counts.items():
            for _ in range(n):
                getattr(context, register).observe(stage, forgotten=was_forgotten)

    assert getattr(context, register).report() == line
    reset_forgotten()


def test_the_first_forgotten_call_of_a_stage_is_counted_as_well_as_logged():
    """``observe`` counts every call, and answers *first* only for a stage's first forgotten one."""
    from ai_common.call_log.capture.context import UNATTRIBUTED, reset_forgotten

    reset_forgotten()
    answers = [
        UNATTRIBUTED.observe("A2", forgotten=False),
        UNATTRIBUTED.observe("A2", forgotten=True),
        UNATTRIBUTED.observe("A2", forgotten=True),
        UNATTRIBUTED.observe("B", forgotten=True),
    ]

    assert answers == [False, True, False, True]
    assert (UNATTRIBUTED.total(), UNATTRIBUTED.by_stage()) == (4, {"A2": 2, "B": 1})
    reset_forgotten()
