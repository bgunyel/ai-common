"""
Unit tests for the capture half: the response readers, the contexts, the row.

**Nothing here calls a model and nothing writes to a database.** The gate that
makes the second true is the same structural one `test_db_engine` covers, and
every test that needs the log *on* also replaces what the forced gate would
reach: the recorder, or, where the recorder is what is tested (#393), the
repository or the engine beneath it. So a forced gate reaches a fake in this file.

Three properties get most of the attention, because all three fail silently:

- **A row's fields are read off the right place.** A metadata key that moved
  yields ``None``, which is indistinguishable from a provider that did not
  report the field. The literal shapes below come from a real OpenRouter reply
  dumped 2026-08-23, not from the documentation.
- **A failed call is still logged.** The failure paths are where the money goes
  unaccounted for, so they are tested more heavily than the success path.
- **The timer excludes the write**, which is why the eval's latency numbers are
  the model's and not ours.

Expected values are literals: the digest is written out as a hex string rather
than recomputed with ``hashlib``, and the status strings as ``"OK"`` rather than
``CallStatus.OK.value``.
"""
import asyncio
import inspect
import logging
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace

import httpx
import pytest
from sqlalchemy.dialects import postgresql

import ai_common.call_log as db_package
import ai_common.call_log.capture as capture_package
from ai_common.call_log import engine as engine_module
from ai_common.call_log.capture import context as context_module
from ai_common.call_log.capture import recorder, response
from ai_common.call_log.capture.context import (
    CallContext,
    call_context,
    case_context,
    current_call,
    current_case,
    reset_run,
)
from ai_common.call_log.models import CallStatus, LlmRun
from ai_common.call_log.repos import LEDGER, WriteLedger, reset_ledger, statements
from ai_common.call_log.repos import ledger as ledger_module
from ai_common.call_log import call as call_module
from ai_common.call_log.call import CallRecord, LlmResponseError, llm_call, llm_call_sync

RUN_ID = uuid.UUID("44444444-4444-4444-8444-444444444444")
CALL_ID = uuid.UUID("55555555-5555-4555-8555-555555555555")
WHEN = datetime(2026, 8, 26, 12, 0, tzinfo=timezone.utc)

# A real OpenRouter reply's metadata, from the 2026-08-23 dev log. The keys are
# transcribed rather than derived; that is the whole point of the fixture.
LIVE_RESPONSE_METADATA = {
    "cost": 3.235e-05,
    "cost_details": {},
    "created": 1787636121,
    "finish_reason": "stop",
    "id": "gen-1787636121-eAEcEp3BID10rZPfqZgv",
    "logprobs": None,
    "model_name": "deepseek/deepseek-v4-flash",
    "model_provider": "openrouter",
    "object": "chat.completion",
}
LIVE_USAGE_METADATA = {
    "input_tokens": 287,
    "output_tokens": 180,
    "total_tokens": 467,
    "output_token_details": {"reasoning": 153},
}


def a_message(content="{}", **overrides):
    """An `AIMessage`-shaped object. Duck-typed, because the readers are."""
    return SimpleNamespace(
        content=content,
        response_metadata={**LIVE_RESPONSE_METADATA, **overrides.pop("metadata", {})},
        usage_metadata={**LIVE_USAGE_METADATA, **overrides.pop("usage", {})},
        **overrides,
    )


MODEL_PARAMS = {
    # Enum-shaped, like the real config entry: `.value` is the platform-neutral
    # name and `str()` on these members yields the Python identifier.
    "model": SimpleNamespace(value="deepseek-v4-flash-0731"),
    "model_provider": SimpleNamespace(value="openrouter"),
    "structured_output": "function_calling",
    "model_args": {"temperature": 0, "provider": {"require_parameters": True}},
}


@pytest.fixture(autouse=True)
def _clean_run():
    reset_run()
    reset_ledger()
    yield
    reset_run()
    reset_ledger()


@pytest.fixture
def fake_run(monkeypatch):
    """Stop the run row shelling out to git, and make it predictable."""
    monkeypatch.setattr(
        context_module,
        "_build_run_row",
        lambda: LlmRun(
            run_id=RUN_ID, entry_point="probe.py", commit_sha="c6cf492",
            git_dirty_paths=[], started_at=WHEN, hostname="workstation",
        ),
    )


def a_payload(parsed=None, raw=None, parsing_error=None):
    return {"raw": raw if raw is not None else a_message(), "parsed": parsed,
            "parsing_error": parsing_error}


# --------------------------------------------------------------------------
# Reading a response
# --------------------------------------------------------------------------


def test_every_field_is_read_off_the_shape_a_real_reply_had():
    message = a_message()

    assert response.generation_id_of(message) == "gen-1787636121-eAEcEp3BID10rZPfqZgv"
    assert response.cost_of(message) == 3.235e-05
    assert response.finish_reason_of(message) == "stop"
    assert response.prompt_tokens_of(message) == 287
    assert response.completion_tokens_of(message) == 180
    assert response.reasoning_tokens_of(message) == 153


def test_the_generation_id_is_the_providers_and_not_langchains():
    """
    `raw.id` is a LangChain run identifier minted in this process. It is the
    tempting attribute and it joins to nothing outside this process — while the
    provider's id is the only key by which a call can ever be found again.
    """
    message = a_message(id="lc_run--01a0376a-7f1a-4a5e-9c2f-000000000000")

    assert response.generation_id_of(message) == "gen-1787636121-eAEcEp3BID10rZPfqZgv"


def test_a_missing_field_reads_as_none_rather_than_raising():
    """A provider field, not a LangChain one: absence must not lose a judgement."""
    bare = SimpleNamespace(content="hi")

    assert response.cost_of(bare) is None
    assert response.generation_id_of(bare) is None
    assert response.reasoning_tokens_of(bare) is None
    assert response.cost_of(None) is None


def test_zero_reasoning_tokens_are_not_none():
    """
    `0` is a provider saying this call did no reasoning; `None` is a provider
    not saying. Only the first belongs in an average, and the panel's channel
    question turns on the difference.
    """
    message = a_message(usage={"output_token_details": {"reasoning": 0}})

    assert response.reasoning_tokens_of(message) == 0


def test_content_is_returned_whole():
    """
    Decision 10. `JudgeResponseError` quotes 300 characters, and on 2026-08-25
    that truncation was the reason a MiniMax failure could not be diagnosed.
    """
    long_answer = "x" * 5000

    assert response.content_of(a_message(content=long_answer)) == long_answer


# --------------------------------------------------------------------------
# The contexts
# --------------------------------------------------------------------------


def test_there_is_no_call_in_flight_outside_a_wrapper():
    """
    Trap 8. The socket writes a null `call_id` for a request made outside any
    wrapper, which is how a bypassed wrapper reports itself instead of hiding.
    """
    assert current_call() is None


def test_the_call_in_flight_is_visible_and_then_gone():
    context = CallContext(run_id=RUN_ID, call_id=CALL_ID, stage="A2", case_id="art7_case4")

    with call_context(context):
        assert current_call() is context

    assert current_call() is None


def test_a_nested_call_restores_the_outer_one():
    """
    `reset(token)` rather than setting back to `None`: the two differ when
    contexts nest, and only the token restores what was actually there.
    """
    outer = CallContext(run_id=RUN_ID, call_id=CALL_ID, stage="B", case_id="c1")
    inner = CallContext(run_id=RUN_ID, call_id=uuid.uuid4(), stage="C", case_id="c1")

    with call_context(outer):
        with call_context(inner):
            assert current_call() is inner
        assert current_call() is outer


def test_the_case_is_set_by_the_caller_and_cleared_after():
    assert current_case() is None
    with case_context("art15_case1"):
        assert current_case() == "art15_case1"
    assert current_case() is None


def test_a_case_of_none_is_allowed():
    """The product path has no case, and design §Schema says that is not a gap."""
    with case_context(None):
        assert current_case() is None


def test_the_call_context_cannot_be_mutated_in_place():
    """
    A contextvar holding a mutable object would let one task's edit reach
    another task's view of it — the one property the choice of contextvars was
    making.
    """
    context = CallContext(run_id=RUN_ID, call_id=CALL_ID, stage="A", case_id=None)

    with pytest.raises(Exception):
        context.stage = "B"


def test_the_run_row_is_built_once_per_process(fake_run):
    first = context_module.RUN.row()

    assert context_module.RUN.row() is first


def test_a_run_being_built_does_not_hold_up_the_counters(monkeypatch):
    """
    The build runs git; the counters are counted from every thread a sync
    client runs on. A count made while a build is in progress returns at once.
    """
    import threading

    building = threading.Event()
    release = threading.Event()

    def blocked_build():
        building.set()
        release.wait(5)
        return LlmRun(
            run_id=RUN_ID, entry_point="probe.py", commit_sha="c6cf492",
            git_dirty_paths=[], started_at=WHEN, hostname="workstation",
        )

    monkeypatch.setattr(context_module, "_build_run_row", blocked_build)
    builder = threading.Thread(target=context_module.RUN.row)
    builder.start()
    building.wait(5)
    counter = threading.Thread(target=context_module.RUN.count_unmatched)
    counter.start()
    counter.join(1)
    counted = not counter.is_alive()
    release.set()
    builder.join()
    counter.join()

    assert counted is True
    assert context_module.RUN.seam_unmatched == 1


def test_the_entry_point_is_a_name_and_not_a_path(monkeypatch):
    monkeypatch.setattr(context_module.sys, "argv", ["/home/x/scripts/probe_a2_panel.py"])

    assert context_module._entry_point() == "probe_a2_panel.py"


def test_an_interpreter_with_no_script_still_names_something(monkeypatch):
    """`entry_point` is NOT NULL, and `python -c` sets argv[0] to an empty string."""
    monkeypatch.setattr(context_module.sys, "argv", [""])

    assert context_module._entry_point() == "<interactive>"


# --------------------------------------------------------------------------
# Building the row
# --------------------------------------------------------------------------


def a_context(stage="A2", case_id="art7_case4"):
    return CallContext(run_id=RUN_ID, call_id=CALL_ID, stage=stage, case_id=case_id)


def build(status=CallStatus.OK, **overrides):
    fields = dict(
        context=a_context(), model_params=MODEL_PARAMS, prompt="the prompt",
        status=status, started_at=WHEN, call_seconds=12.5, raw=a_message(),
    )
    return recorder.build_call_row(**{**fields, **overrides})


def test_the_prompt_is_hashed_and_not_stored():
    """
    Decision 11: the prompt is a pure function of the case, the stage and the
    templates at `commit_sha`. The hash is what makes that reconstruction
    checkable rather than merely asserted.
    """
    row = build(prompt="hello")

    assert row.prompt_sha256 == (
        "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    )


def test_the_model_is_written_as_the_platform_neutral_value():
    """
    Decision 14. These enums carry no `str` mixin, so `str(member)` yields
    `DEEPSEEK_V_4_FLASH_0731` — a Python identifier, and the wrong string for a
    column that has to match what the alias table maps to a wire id.
    """
    row = build()

    assert row.model == "deepseek-v4-flash-0731"
    assert row.llm_server == "openrouter"


def test_a_model_already_given_as_a_string_is_left_alone():
    row = build(model_params={**MODEL_PARAMS, "model": "minimax-m3"})

    assert row.model == "minimax-m3"


def test_the_routing_constraint_is_recorded_as_it_was_sent():
    """
    What we asked for. `llm_attempt.served_provider` is what answered, and the
    finding of 2026-08-25 is that the two differ — trap 7.
    """
    row = build()

    assert row.requested_provider == {"require_parameters": True}


def test_the_call_carries_its_context():
    row = build()

    assert row.call_id == CALL_ID
    assert row.run_id == RUN_ID
    assert row.stage == "A2"
    assert row.case_id == "art7_case4"


def test_a_successful_call_stores_no_raw_output():
    """
    Storing it on every call would put every generation this project has made
    into a public database's backups.
    """
    row = build(status=CallStatus.OK)

    assert row.status == "OK"
    assert row.raw_output is None
    assert row.error_type is None


def test_a_failed_call_stores_what_the_model_said_in_full():
    row = build(
        status=CallStatus.STRUCTURE_PROBLEM,
        raw=a_message(content="y" * 4000),
        error=LlmResponseError("…", call=None),
        error_message="the model's output would not coerce",
    )

    assert row.status == "STRUCTURE_PROBLEM"
    assert row.raw_output == "y" * 4000
    assert row.error_type == "ai_common.call_log.call.LlmResponseError"
    assert row.error_message == "the model's output would not coerce"


def test_a_failed_call_still_records_what_it_cost():
    """
    The whole reason failures are logged. They were billed, and on the evidence
    of 2026-08-25 they are disproportionately the interesting ones.
    """
    row = build(status=CallStatus.TRANSPORT_PROBLEM, error=OSError("connection reset"))

    assert row.cost == 3.235e-05
    assert row.generation_id == "gen-1787636121-eAEcEp3BID10rZPfqZgv"


def test_a_call_no_request_reached_records_real_zeroes():
    """
    `llm_call`'s three `NOT NULL` columns from #428 carry no default, so the
    row must name them — or every call write is refused. A call whose tally the
    socket never touched, built with no deadline declared, has exactly one true
    value for each: nothing matched, nobody declared a deadline, no request
    timeout was observed. *Undeclared* is `False`, never *declared none*.
    """
    row = build()

    assert row.seam_matched == 0
    assert row.outer_deadline_declared is False
    assert row.outer_deadline_seconds is None
    assert row.request_timeouts == []


def test_the_socket_s_write_seconds_are_taken_out_of_the_call_s():
    """
    The socket writes inside the caller's timer and times its writes into the
    tally (#432); the row's `call_seconds` is the caller's figure less those.
    """
    context = a_context()
    context.tally.spent_writing(0.5)
    context.tally.spent_writing(0.25)

    row = build(context=context, call_seconds=2.0)

    assert row.call_seconds == 1.25


def test_a_call_no_attempt_reached_keeps_the_caller_s_seconds():
    assert build(call_seconds=12.5).call_seconds == 12.5


def test_write_seconds_past_the_call_s_own_floor_it_at_zero_and_say_so(caplog):
    """
    #449, round 4: the subtraction had no floor. A tally charged after the
    caller's timer stopped, or by two overlapping writes, would write a
    negative duration. It is clamped at 0 and the excess is warned about.
    """
    context = a_context()
    context.tally.spent_writing(2.5)

    row = build(context=context, call_seconds=2.0)

    assert row.call_seconds == 0.0
    # Review round 1 (F3): the warning is what marks the row, so it names it.
    assert (
        "Call log: attempt writes of 2.500 s exceed the call's 2.000 s by 0.500 s; "
        "call_seconds is written as 0 on llm_call 55555555-5555-4555-8555-555555555555."
    ) in caplog.text


def test_write_seconds_equal_to_the_call_s_are_a_zero_and_no_warning(caplog):
    context = a_context()
    context.tally.spent_writing(2.0)

    row = build(context=context, call_seconds=2.0)

    assert row.call_seconds == 0.0
    assert caplog.text == ""


def test_the_call_row_carries_what_the_socket_published_into_its_tally():
    """`seam_matched` and `request_timeouts` are the call's tally, not constants (#432)."""
    context = a_context()
    context.tally.count_match()
    context.tally.count_match()
    context.tally.saw_timeout({"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0})
    context.tally.saw_timeout({"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0})

    row = build(context=context)

    assert row.seam_matched == 2
    assert row.request_timeouts == [{"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}]


def test_the_true_zero_and_false_reach_the_insert():
    """`values_of` drops `None` only; a 0, a `False` and a `[]` are values."""
    compiled = str(
        statements.insert_call(build()).compile(dialect=postgresql.dialect())
    )

    assert "seam_matched" in compiled
    assert "outer_deadline_declared" in compiled
    assert "request_timeouts" in compiled
    assert "outer_deadline_seconds" not in compiled


def test_a_call_with_no_response_at_all_records_nulls_not_zeroes():
    row = build(status=CallStatus.TRANSPORT_PROBLEM, raw=None, error=TimeoutError())

    assert row.cost is None
    assert row.prompt_tokens is None
    assert row.error_type == "builtins.TimeoutError"


# --------------------------------------------------------------------------
# Writing it
# --------------------------------------------------------------------------


def test_the_run_is_written_before_the_first_call(monkeypatch, fake_run):
    """
    `llm_call.run_id` is a foreign key — the one enforced reference in the
    schema — so a call whose run has not landed is rejected outright.
    """
    written = []

    class FakeLog:
        async def record_run(self, run):
            written.append(("run", run.run_id))
            return True

        async def record_call(self, row):
            written.append(("call", row.call_id))
            return True

    monkeypatch.setattr(recorder, "AsyncCallLog", FakeLog)
    asyncio.run(recorder.record_call(build()))
    asyncio.run(recorder.record_call(build()))

    assert written == [("run", RUN_ID), ("call", CALL_ID), ("call", CALL_ID)]


def test_the_sync_recorder_writes_the_run_before_the_first_call_too(monkeypatch, fake_run):
    """
    `record_call_sync`'s twin of the test above (#449, G13-rs): removing its
    run open left every test green while the async side failed two.
    """
    written = []

    class FakeLog:
        def record_run(self, run):
            written.append(("run", run.run_id))
            return True

        def record_call(self, row):
            written.append(("call", row.call_id))
            return True

    monkeypatch.setattr(recorder, "SyncCallLog", FakeLog)
    recorder.record_call_sync(build())
    recorder.record_call_sync(build())

    assert written == [("run", RUN_ID), ("call", CALL_ID), ("call", CALL_ID)]


def test_a_run_that_failed_to_write_is_retried_on_the_next_call(monkeypatch, fake_run):
    """
    Otherwise every call in the run fails its foreign key, one after another,
    for a reason that happened once.
    """
    attempts = []

    class FakeLog:
        async def record_run(self, run):
            attempts.append("run")
            return False

        async def record_call(self, row):
            return False

    monkeypatch.setattr(recorder, "AsyncCallLog", FakeLog)
    asyncio.run(recorder.record_call(build()))
    asyncio.run(recorder.record_call(build()))

    assert attempts == ["run", "run"]


# --------------------------------------------------------------------------
# The wrapper — both flavours
# --------------------------------------------------------------------------
#
# Every test below runs once against `llm_call` and once against
# `llm_call_sync` (#434). `llm_call_sync`'s docstring claims each of
# `llm_call`'s properties for itself, and the only way to keep claims of that
# shape true is to make the two answer one set of tests: written
# as two suites, the sync one had drifted to a subset of the async one's
# properties within its first commit (#454 review round 1 — the case and the
# no-payload guard were pinned on one side only). A property added here is
# added to both, and a property one wrapper lacks is a red test, not a gap.


@pytest.fixture(params=["async", "sync"])
def wrapper(request, monkeypatch, fake_run):
    """
    Force the gate open and replace the flavour's writer with a list.

    Both halves matter. Forcing the gate is what exercises the recording path at
    all — `is_enabled` is `False` under pytest by construction — and replacing
    the writer is what makes that safe. The other flavour's writer is made to
    explode, so a wrapper that wrote through the wrong one is a failure rather
    than a row that went nowhere.
    """
    rows = []
    flavour = request.param

    def wrong_writer(row):
        raise AssertionError(f"the {flavour} wrapper wrote through the other flavour's writer")

    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)
    monkeypatch.setattr(
        engine_module, "registered",
        lambda: SimpleNamespace(project="a-project", db_url=lambda: "postgresql://h/d"),
    )
    monkeypatch.setattr(call_module, "_now", lambda: WHEN)
    if flavour == "async":
        async def capture(row):
            rows.append(row)
            return True

        monkeypatch.setattr(recorder, "record_call", capture)
        monkeypatch.setattr(recorder, "record_call_sync", wrong_writer)
    else:
        def capture(row):
            rows.append(row)
            return True

        monkeypatch.setattr(recorder, "record_call_sync", capture)
        monkeypatch.setattr(recorder, "record_call", wrong_writer)

    def slow_writer(seconds):
        """The flavour's writer, taking `seconds` before it lands the row."""
        if flavour == "async":
            async def slow(row):
                await asyncio.sleep(seconds)
                rows.append(row)
                return True

            monkeypatch.setattr(recorder, "record_call", slow)
        else:
            def slow(row):
                time.sleep(seconds)
                rows.append(row)
                return True

            monkeypatch.setattr(recorder, "record_call_sync", slow)

    return SimpleNamespace(
        call=_CALLERS[flavour], rows=rows, flavour=flavour, slow_writer=slow_writer,
    )


class _FakeRunnable:
    """
    A built runnable, as `build_structured_llm` would have returned one.

    Both methods, because the two wrappers each call one of them; both read the
    call in flight *during* the call, which is the only window the socket has.
    """

    def __init__(self, payload=None, raises=None):
        self.payload = payload
        self.raises = raises
        self.seen_context = "not invoked"

    def _answer(self):
        self.seen_context = current_call()
        if self.raises is not None:
            raise self.raises
        return self.payload

    async def ainvoke(self, prompt):
        return self._answer()

    def invoke(self, prompt):
        return self._answer()


def _call_async(runnable, prompt="the prompt", stage="A2", **kwargs):
    return asyncio.run(
        llm_call(runnable, prompt, model_params=MODEL_PARAMS, stage=stage, **kwargs)
    )


def _call_sync(runnable, prompt="the prompt", stage="A2", **kwargs):
    return llm_call_sync(runnable, prompt, model_params=MODEL_PARAMS, stage=stage, **kwargs)


_CALLERS = {"async": _call_async, "sync": _call_sync}


class _Parsed:
    """Stands in for a stage's schema instance."""


def test_a_successful_call_writes_one_row_and_returns_the_call_s_own_value(wrapper):
    """
    Identity, not equality: wrapping must change nothing about the answer, and
    an equal copy would be a change an `==` cannot see.
    """
    parsed = _Parsed()

    result = wrapper.call(_FakeRunnable(a_payload(parsed=parsed)))

    assert result.value is parsed
    assert [row.status for row in wrapper.rows] == ["OK"]
    assert wrapper.rows[0].stage == "A2"


def test_a_successful_call_carries_what_its_raw_message_reported(wrapper):
    """
    The success path is where the money is. A wrapper that dropped `raw` on an
    OK call would write a null cost, generation id and token counts — and null
    means *the provider did not report it*, which here it did.
    """
    wrapper.call(_FakeRunnable(a_payload(parsed=_Parsed())))

    row = wrapper.rows[0]
    assert row.cost == 3.235e-05
    assert row.generation_id == "gen-1787636121-eAEcEp3BID10rZPfqZgv"
    assert row.prompt_tokens == 287
    assert row.raw_output is None
    assert row.error_type is None
    assert row.error_message is None


def test_the_row_carries_the_arguments_the_call_was_made_with(wrapper):
    """
    Every field the row takes from the wrapper's own arguments rather than from
    the response: the prompt (as its digest), the caller's metadata, and the
    wall-clock start.
    """
    wrapper.call(_FakeRunnable(a_payload(parsed=_Parsed())), prompt="hello",
                 metadata={"panelist": "deepseek"})

    row = wrapper.rows[0]
    assert row.prompt_sha256 == (
        "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    )
    assert row.call_metadata == {"panelist": "deepseek"}
    assert row.started_at == WHEN


def test_the_call_id_is_visible_to_the_socket_during_the_invocation(wrapper):
    """
    The socket sees an HTTP request and nothing else. This contextvar is the
    only thing that lets an attempt row name the call that made it.
    """
    runnable = _FakeRunnable(a_payload(parsed=_Parsed()))

    wrapper.call(runnable)

    assert runnable.seen_context.call_id == wrapper.rows[0].call_id
    assert runnable.seen_context.run_id == RUN_ID
    assert current_call() is None


def test_the_call_in_flight_is_cleared_after_a_call_that_raised(wrapper):
    """
    A failed call must not leave itself in flight, or the next request the
    socket sees is attributed to it.
    """
    runnable = _FakeRunnable(raises=ConnectionError("reset by peer"))

    with pytest.raises(ConnectionError):
        wrapper.call(runnable)

    assert runnable.seen_context.call_id == wrapper.rows[0].call_id
    assert current_call() is None


def test_the_case_comes_from_the_caller_not_from_the_stage(wrapper):
    """
    The five stage functions take a question and an answer, not a case id.
    Threading one through five signatures to reach a log would put the log into
    the judge's API.
    """
    with case_context("art15_case1"):
        wrapper.call(_FakeRunnable(a_payload(parsed=_Parsed())))

    assert wrapper.rows[0].case_id == "art15_case1"


def test_with_no_case_set_the_case_is_null(wrapper):
    """The product path's state: nothing sets a case, and that is not a gap."""
    wrapper.call(_FakeRunnable(a_payload(parsed=_Parsed())))

    assert wrapper.rows[0].case_id is None


def test_an_unparseable_response_is_logged_and_then_still_raised(wrapper):
    """
    Logged **and then** raised: the row is bookkeeping and the exception is the
    judge's business, and nothing above this may be able to tell the log is here.
    """
    payload = a_payload(parsed=None, raw=a_message(content="I cannot answer that."),
                        parsing_error="not valid JSON")

    with pytest.raises(LlmResponseError) as caught:
        wrapper.call(_FakeRunnable(payload))

    assert [row.status for row in wrapper.rows] == ["STRUCTURE_PROBLEM"]
    assert wrapper.rows[0].raw_output == "I cannot answer that."
    assert wrapper.rows[0].cost == 3.235e-05
    assert wrapper.rows[0].error_type == "ai_common.call_log.call.LlmResponseError"
    assert wrapper.rows[0].error_message == str(caught.value)


@pytest.mark.parametrize(
    ("raised", "error_type", "message"),
    [
        (httpx.ReadTimeout("read timed out"), "httpx.ReadTimeout", "read timed out"),
        (TimeoutError("no response in 120s"), "builtins.TimeoutError", "no response in 120s"),
        # What the wrapper sees when an outer deadline fires, and also what it
        # sees when nothing about a deadline is involved.
        (asyncio.CancelledError("stopped"), "asyncio.exceptions.CancelledError", "stopped"),
        (ConnectionError("reset by peer"), "builtins.ConnectionError", "reset by peer"),
    ],
    ids=["library-timeout", "builtin-timeout", "cancellation", "reset"],
)
def test_a_call_that_raised_is_logged_and_its_own_exception_re_raised(
    wrapper, raised, error_type, message,
):
    """
    The very object the runnable raised, after its row is written.

    **One status for all four** (#383). The wrapper used to choose between a
    timeout and a transport failure by exception type, and no timeout the
    stack raises passed its test. The row names the class in full instead, and
    :func:`ai_common.call_log.error_types.failure_kind` draws the distinction in a read.
    """
    with pytest.raises(BaseException) as caught:
        wrapper.call(_FakeRunnable(raises=raised))

    assert caught.value is raised
    assert [row.status for row in wrapper.rows] == ["TRANSPORT_PROBLEM"]
    assert wrapper.rows[0].error_type == error_type
    assert wrapper.rows[0].error_message == message


@pytest.mark.parametrize("wrapper", ["async"], indirect=True)
def test_an_outer_deadline_that_fires_is_recorded_as_the_cancellation_it_was(wrapper):
    """
    The case #383 was filed on, with a real deadline rather than a raised
    fake: the caller of ``wait_for`` sees ``TimeoutError`` and the wrapper
    inside it sees ``CancelledError``, so that is what the row names. Async
    only, because ``wait_for`` has nothing to cancel on the sync path.
    """
    class Hangs:
        async def ainvoke(self, prompt):
            await asyncio.sleep(10)

    async def run():
        await asyncio.wait_for(
            llm_call(Hangs(), "the prompt", model_params=MODEL_PARAMS, stage="A2"),
            timeout=0.01,
        )

    with pytest.raises(TimeoutError):
        asyncio.run(run())

    assert [row.status for row in wrapper.rows] == ["TRANSPORT_PROBLEM"]
    assert wrapper.rows[0].error_type == "asyncio.exceptions.CancelledError"


def test_a_call_that_returned_nothing_at_all_is_still_recorded(wrapper):
    """
    The one failure with no message to read a price off — and the one that must
    not be described as free. A guard that read `raw` off the payload before
    checking there was one would raise `AttributeError` before any write: a
    billed call with no row, and an exception the caller was not promised.
    """
    with pytest.raises(LlmResponseError):
        wrapper.call(_FakeRunnable(payload=None))

    assert [row.status for row in wrapper.rows] == ["STRUCTURE_PROBLEM"]
    assert wrapper.rows[0].cost is None


def test_the_timer_measures_the_invocation_and_not_the_write(wrapper):
    """
    Bertan's correction of 2025-08-25. The write costs ~90 ms against a call
    that takes seconds; a per-call latency that included it would be a
    latency-plus-bookkeeping number, and the eval reports it as the model's.
    """
    slow_write_seconds = 0.05
    wrapper.slow_writer(slow_write_seconds)

    wrapper.call(_FakeRunnable(a_payload(parsed=_Parsed())))

    assert wrapper.rows[0].call_seconds < slow_write_seconds


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_nothing_is_recorded_and_no_git_is_run_when_the_log_is_off(monkeypatch, flavour):
    """
    The default state of a fresh clone. Building a run row shells out to git, so
    a disabled log must not reach `RUN.row()` at all — not merely decline to
    write what it built. The answer and the exception are the call's own either
    way.
    """
    def explode():
        raise AssertionError("the run row was built with the log disabled")

    def no_write(row):
        raise AssertionError("a row was written with the log disabled")

    monkeypatch.setattr(context_module, "_build_run_row", explode)
    monkeypatch.setattr(recorder, "record_call", no_write)
    monkeypatch.setattr(recorder, "record_call_sync", no_write)
    call = _CALLERS[flavour]
    parsed = _Parsed()
    raised = ConnectionError("reset by peer")

    assert call(_FakeRunnable(a_payload(parsed=parsed))).value is parsed
    with pytest.raises(ConnectionError) as caught:
        call(_FakeRunnable(raises=raised))
    assert caught.value is raised
    assert current_call() is None


# --------------------------------------------------------------------------
# A failure that cannot be rendered (#563): the caller's exception comes out
# --------------------------------------------------------------------------


# `redact`'s words for a message it cannot render, which the wrappers restate
# because they cannot import the storage layer to get them. One literal, and
# both sides are held to it.
UNRENDERABLE = "<message withheld: it could not be rendered as text>"


class _Broke(Exception):
    """
    What a broken ``__str__`` or ``__repr__`` raises here. A class of this
    file's own, straight under ``Exception``, so a guard narrowed to any
    builtin lets it out.
    """


class _Interrupt(BaseException):
    """
    An interrupt: under ``BaseException`` and not ``Exception``. Not
    ``KeyboardInterrupt``, which pytest lets through when it renders a failing
    test's values: a fixture raising that one ends the session where the code
    under test never rendered it.
    """


class _Unprintable(RuntimeError):
    """A provider's exception whose message cannot be rendered."""

    # So that `error_type` is a literal, whatever name pytest imports this
    # file under.
    __module__ = "a_provider"

    def __init__(self, broke=_Broke):
        super().__init__()
        self.renders = 0
        self._broke = broke

    def __str__(self):
        self.renders += 1
        raise self._broke("str broke")


class _UnprintableResponseError(LlmResponseError):
    """The same, as the failure `require_payload` raises."""

    __module__ = "a_provider"

    def __init__(self):
        super().__init__(
            "unused", call=CallRecord(generation_id=None, cost=None, reasoning_tokens=None),
        )
        self.renders = 0

    def __str__(self):
        self.renders += 1
        raise _Broke("str broke")


def _unprintable_from_the_model(monkeypatch):
    """The first handler's failure: the invocation raises."""
    raised = _Unprintable()
    return _FakeRunnable(raises=raised), raised


def _unprintable_from_the_unwrapper(monkeypatch):
    """
    The second handler's. `require_payload` builds its own message as a string,
    so it is replaced to raise one that cannot be rendered.
    """
    raised = _UnprintableResponseError()

    def broken(payload):
        raise raised

    monkeypatch.setattr(call_module, "require_payload", broken)
    return _FakeRunnable(a_payload(parsed=_Parsed())), raised


UNPRINTABLE_FAILURES = {
    "transport": (
        _unprintable_from_the_model, "TRANSPORT_PROBLEM", "a_provider._Unprintable",
    ),
    "structure": (
        _unprintable_from_the_unwrapper, "STRUCTURE_PROBLEM",
        "a_provider._UnprintableResponseError",
    ),
}


@pytest.mark.parametrize("handler", list(UNPRINTABLE_FAILURES))
def test_a_failure_that_cannot_be_rendered_comes_out_itself_and_has_its_row(
    wrapper, monkeypatch, handler
):
    """
    A bare ``str(exc)`` raised out of the wrapper's handler before the
    handler's ``raise`` was reached, so the caller got the renderer's
    ``ValueError`` and the call had no row. The row's text is the placeholder:
    null is what an ``OK`` row holds, and an empty string is what an exception
    with no message stores.
    """
    inject, status, error_type = UNPRINTABLE_FAILURES[handler]
    runnable, raised = inject(monkeypatch)

    with pytest.raises(BaseException) as caught:
        wrapper.call(runnable)

    assert caught.value is raised
    assert [row.status for row in wrapper.rows] == [status]
    assert wrapper.rows[0].error_type == error_type
    assert wrapper.rows[0].error_message == UNRENDERABLE


@pytest.mark.parametrize("handler", list(UNPRINTABLE_FAILURES))
@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_with_the_log_off_a_failures_message_is_never_rendered(
    monkeypatch, flavour, handler
):
    """
    There is no row to write the text into, so ``__str__`` is not run at all: it
    is the exception's own code, in a failure path.
    """
    inject, _, _ = UNPRINTABLE_FAILURES[handler]
    runnable, raised = inject(monkeypatch)

    with pytest.raises(BaseException) as caught:
        _CALLERS[flavour](runnable)

    assert caught.value is raised
    assert raised.renders == 0


class _Falsy(RuntimeError):
    """A provider's exception that is false in a truth test."""

    __module__ = "a_provider"

    def __bool__(self):
        return False


def test_a_falsy_exception_still_has_its_text_and_its_class_in_the_row(wrapper):
    """
    Whether there was a failure is asked with ``is not None``. A truth test
    would run the exception's own ``__bool__``, and here would write the row as
    though nothing had been raised.
    """
    raised = _Falsy("it broke")

    with pytest.raises(_Falsy) as caught:
        wrapper.call(_FakeRunnable(raises=raised))

    assert caught.value is raised
    assert wrapper.rows[0].error_type == "a_provider._Falsy"
    assert wrapper.rows[0].error_message == "it broke"


def test_the_redactor_words_an_unrenderable_message_the_same_way():
    """The other side of the restated literal."""
    assert engine_module.redact(_Unprintable()) == UNRENDERABLE


class _UnreprableError(ValueError):
    """A parsing error that cannot be rendered into the message quoting it."""

    def __init__(self, broke=_Broke):
        super().__init__()
        self._broke = broke

    def __repr__(self):
        raise self._broke("repr broke")


def _a_payload_with_an_unreprable_parsing_error(broke=_Broke):
    return a_payload(
        raw=a_message(content="I cannot answer that."),
        parsing_error=_UnreprableError(broke),
    )


def _assert_the_call_is_accounted_for(error):
    """
    The `LlmResponseError` that should have been built: its record read off the
    raw message, and its message with the placeholder where the parsing error
    stood, then the excerpt and the audit note.
    """
    assert type(error) is LlmResponseError
    assert error.cost == 3.235e-05
    assert error.generation_id == "gen-1787636121-eAEcEp3BID10rZPfqZgv"
    assert error.reasoning_tokens == 153
    assert str(error) == (
        "the model's output would not coerce into its schema "
        "(<message withheld: it could not be rendered as text>). "
        "It returned: I cannot answer that.. "
        "[generation gen-1787636121-eAEcEp3BID10rZPfqZgv; cost $0.000032]"
    )


def test_a_parsing_error_that_cannot_be_rendered_costs_its_text_and_not_the_record():
    """
    ``!r`` raised before the ``LlmResponseError`` was built, so the cost and the
    generation id it was to carry were lost with it.
    """
    with pytest.raises(LlmResponseError) as caught:
        call_module.require_payload(_a_payload_with_an_unreprable_parsing_error())

    _assert_the_call_is_accounted_for(caught.value)


def test_a_wrapper_raises_and_logs_an_unrenderable_parsing_error_as_any_other(wrapper):
    with pytest.raises(LlmResponseError) as caught:
        wrapper.call(_FakeRunnable(_a_payload_with_an_unreprable_parsing_error()))

    _assert_the_call_is_accounted_for(caught.value)
    assert [row.status for row in wrapper.rows] == ["STRUCTURE_PROBLEM"]
    assert wrapper.rows[0].error_type == "ai_common.call_log.call.LlmResponseError"
    assert wrapper.rows[0].error_message == str(caught.value)
    assert wrapper.rows[0].cost == 3.235e-05


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_wrapper_with_the_log_off_raises_an_unrenderable_parsing_error_as_any_other(
    flavour,
):
    """The message is the exception's own, so it is built with the log off too."""
    with pytest.raises(LlmResponseError) as caught:
        _CALLERS[flavour](_FakeRunnable(_a_payload_with_an_unreprable_parsing_error()))

    _assert_the_call_is_accounted_for(caught.value)


def test_an_interrupt_from_a_parsing_errors_rendering_propagates():
    with pytest.raises(_Interrupt):
        call_module.require_payload(
            _a_payload_with_an_unreprable_parsing_error(broke=_Interrupt)
        )


def test_an_interrupt_from_the_rendering_is_not_taken_for_a_failure_to_render(wrapper):
    """
    The guard catches ``Exception``: an interrupt while a failure is being logged
    propagates, as ``llm_call`` says a Ctrl-C does (#393).
    """
    raised = _Unprintable(broke=_Interrupt)

    with pytest.raises(_Interrupt) as caught:
        wrapper.call(_FakeRunnable(raises=raised))

    assert caught.value.__context__ is raised
    assert wrapper.rows == []


# --------------------------------------------------------------------------
# A storage layer that cannot be reached (#491): the call runs unlogged
# --------------------------------------------------------------------------


def _module_gone(module, package=None):
    """
    A storage fault: ``module`` cannot import. ``None`` in ``sys.modules``
    makes the import raise though this process has long since loaded it.
    ``from package import name`` reads the package's attribute first and never
    gets as far as ``sys.modules``, so for a module imported that way the
    attribute goes too.
    """
    def fault(monkeypatch):
        if package is not None:
            monkeypatch.delattr(package, module.rpartition(".")[2])
        monkeypatch.setitem(sys.modules, module, None)
    return fault


def _gate_raises(monkeypatch):
    """A storage fault that is not an import: the gate raises from the settings it reads."""
    def unreadable():
        raise RuntimeError("settings defect")

    monkeypatch.setattr(engine_module, "registered", lambda: SimpleNamespace(project="a-project", db_url=unreadable))


# Every step of the wrappers' set-up that can fail, in the order it runs, with
# the one warning it logs. One row per statement inside the `try`, so moving
# any of them out of the guard is a red test.
STORAGE_FAULTS = {
    "engine": (
        _module_gone("ai_common.call_log.engine", db_package),
        "Call log: setting up a model call's row failed (ModuleNotFoundError: "
        "<message withheld: the redactor could not be loaded>; "
        "the import named ai_common.call_log.engine).",
    ),
    "recorder": (
        _module_gone("ai_common.call_log.capture.recorder", capture_package),
        "Call log: setting up a model call's row failed (ModuleNotFoundError: "
        "import of ai_common.call_log.capture.recorder halted; None in sys.modules).",
    ),
    "context": (
        _module_gone("ai_common.call_log.capture.context"),
        "Call log: setting up a model call's row failed (ModuleNotFoundError: "
        "import of ai_common.call_log.capture.context halted; None in sys.modules).",
    ),
    "models": (
        _module_gone("ai_common.call_log.models"),
        "Call log: setting up a model call's row failed (ModuleNotFoundError: "
        "import of ai_common.call_log.models halted; None in sys.modules).",
    ),
    "gate": (
        _gate_raises,
        "Call log: setting up a model call's row failed (RuntimeError: "
        "<message withheld: DB_URL unreadable, so it cannot be redacted>).",
    ),
}


@pytest.fixture(params=list(STORAGE_FAULTS))
def broken(request, wrapper, monkeypatch, caplog):
    """
    ``wrapper`` with one step of its storage set-up broken, on a log that is
    otherwise **on**: with the gate shut, "nothing was written" would hold
    whatever the wrapper did.
    """
    inject, warning = STORAGE_FAULTS[request.param]
    inject(monkeypatch)
    caplog.set_level(logging.DEBUG)

    def said():
        return [(r.levelname, r.getMessage()) for r in caplog.records
                if r.name.startswith("ai_common.")]

    return SimpleNamespace(call=wrapper.call, rows=wrapper.rows, warning=warning, said=said)


def test_a_broken_storage_layer_costs_the_row_and_not_the_call(broken):
    """
    A logging failure never fails a judged call and is never silent (#491).
    Before, the wrapper raised this failure in place of calling the model.
    Unlogged means no call context either, as with the log off.
    """
    parsed = _Parsed()
    runnable = _FakeRunnable(a_payload(parsed=parsed))

    result = broken.call(runnable)

    assert result.value is parsed
    assert result.cost == 3.235e-05
    assert runnable.seen_context is None
    assert broken.rows == []
    assert broken.said() == [("WARNING", broken.warning)]


def test_a_call_that_raises_on_a_broken_storage_layer_raises_its_own_exception(broken):
    """
    The trap in the guard: a handler that names ``CallStatus`` before asking
    whether the log is on raises ``UnboundLocalError`` here, in place of the
    model's own failure. ``__context__`` is empty, so the traceback does not
    present the log's failure as the call's cause.
    """
    raised = ConnectionError("reset by peer")

    with pytest.raises(BaseException) as caught:
        broken.call(_FakeRunnable(raises=raised))

    assert caught.value is raised
    assert raised.__context__ is None
    assert broken.rows == []
    assert broken.said() == [("WARNING", broken.warning)]


@pytest.mark.parametrize(
    ("payload", "message", "cost"),
    [
        (
            None,
            "the model returned no output at all. [no generation id was reported, "
            "so this call cannot be matched against the provider's console; "
            "cost not reported]",
            None,
        ),
        (
            a_payload(raw=a_message(content="I cannot answer that."),
                      parsing_error="not valid JSON"),
            "the model's output would not coerce into its schema ('not valid JSON'). "
            "It returned: I cannot answer that.. "
            "[generation gen-1787636121-eAEcEp3BID10rZPfqZgv; cost $0.000032]",
            3.235e-05,
        ),
    ],
    ids=["nothing", "prose"],
)
def test_an_unparseable_response_on_a_broken_storage_layer_raises_as_with_the_log_off(
    broken, payload, message, cost
):
    """The second handler, which names a status of its own and has the same trap."""
    with pytest.raises(LlmResponseError) as caught:
        broken.call(_FakeRunnable(payload))

    assert str(caught.value) == message
    assert caught.value.cost == cost
    assert broken.rows == []
    assert broken.said() == [("WARNING", broken.warning)]


def test_every_call_that_loses_its_row_says_so(wrapper, monkeypatch, caplog):
    """
    One warning per call and not per process: the ledger may be the module that
    failed to import, so nothing counts these, and a warning that fell silent
    after the first would leave the size of the loss unstated.
    """
    _gate_raises(monkeypatch)

    with caplog.at_level(logging.WARNING, logger="ai_common.call_log.run"):
        wrapper.call(_FakeRunnable(a_payload(parsed=_Parsed())))
        wrapper.call(_FakeRunnable(a_payload(parsed=_Parsed())))

    assert [r.getMessage() for r in caplog.records] == [STORAGE_FAULTS["gate"][1]] * 2


class _StorageDefect(Exception):
    """
    Derived from ``Exception`` and nothing narrower, so a guard that lists the
    failures it expects lets this through whatever the list holds.
    """


class _ModuleThatRaises(ModuleType):
    """
    A module that raises when ``wanted`` is imported from it. Only then: pytest
    reads other attributes off loaded modules, and an interrupt raised at one of
    those ends the session instead of failing a test.
    """

    def __init__(self, name, wanted, exc):
        super().__init__(name)
        self._wanted, self._exc = wanted, exc

    def __getattr__(self, attribute):
        if attribute == self._wanted:
            raise self._exc
        raise AttributeError(attribute)


# What each import statement of the set-up reads first, and from which module.
IMPORTED = {
    "engine": ("ai_common.call_log", "engine"),
    "recorder": ("ai_common.call_log.capture", "recorder"),
    "context": ("ai_common.call_log.capture.context", "call_context"),
    "models": ("ai_common.call_log.models", "CallStatus"),
}


def _step_raises(monkeypatch, step, exc):
    """
    Make one step of the wrappers' set-up raise ``exc``: an import, or the gate.
    The gate is replaced whole, not broken through ``get_settings`` as
    ``_gate_raises`` does: the redactor reads the settings too, so an interrupt
    planted there is raised a second time by the warning, and a guard that
    swallowed the first would pass.
    """
    if step == "gate":
        def raising():
            raise exc

        monkeypatch.setattr(engine_module, "is_enabled", raising)
    else:
        module, wanted = IMPORTED[step]
        monkeypatch.setitem(sys.modules, module, _ModuleThatRaises(module, wanted, exc))


@pytest.mark.parametrize("step", ["engine", "recorder", "context", "models", "gate"])
def test_a_set_up_failure_of_any_class_costs_the_row_and_not_the_call(
    wrapper, monkeypatch, caplog, step
):
    """
    ``STORAGE_FAULTS`` raises two classes, and a guard narrowed to those two
    passed every test over it (#491's review, round 1). It let through the
    likeliest gate failure, a setting that does not validate, which is a
    ``ValueError``. Every step, because a guard split in two can be right about
    the gate and narrow about the imports.
    """
    _step_raises(monkeypatch, step, _StorageDefect("a defect"))
    parsed = _Parsed()

    with caplog.at_level(logging.WARNING, logger="ai_common.call_log.run"):
        result = wrapper.call(_FakeRunnable(a_payload(parsed=parsed)))

    assert result.value is parsed
    assert wrapper.rows == []
    assert [r.getMessage() for r in caplog.records] == [
        "Call log: setting up a model call's row failed (_StorageDefect: a defect)."
    ]


@pytest.mark.parametrize("step", ["engine", "recorder", "context", "models", "gate"])
def test_an_interrupt_during_the_set_up_is_not_taken_for_a_storage_failure(
    wrapper, monkeypatch, step
):
    """
    The guard is for ``Exception``: a Ctrl-C while the storage layer loads, or
    while the gate is asked, stops the run.
    """
    _step_raises(monkeypatch, step, KeyboardInterrupt())
    runnable = _FakeRunnable(a_payload(parsed=_Parsed()))

    with pytest.raises(KeyboardInterrupt):
        wrapper.call(runnable)

    assert runnable.seen_context == "not invoked"


@pytest.mark.parametrize("module", ["sqlalchemy", "ai_common.call_log.repos.ledger"])
def test_the_measured_breakages_reach_neither_the_import_nor_the_call(module):
    """
    The two modes #491 was measured in, in a fresh interpreter, where the
    storage layer has never been loaded and so fails the way a broken install
    does. Importing the module succeeds, because nothing it imports at module
    level reaches the storage layer; then each wrapper returns the model's
    answer and re-raises the model's exception, warning once per call.
    """
    probe = f"""
import sys
sys.modules[{module!r}] = None
import ai_common.call_log.call as call
print("imported")
import asyncio

class Model:
    def invoke(self, prompt):
        if prompt == "raise":
            raise ConnectionError("reset by peer")
        return {{"raw": None, "parsed": "the answer", "parsing_error": None}}
    async def ainvoke(self, prompt):
        return self.invoke(prompt)

def run(prompt, flavour):
    if flavour == "sync":
        return call.llm_call_sync(Model(), prompt, model_params={{}})
    return asyncio.run(call.llm_call(Model(), prompt, model_params={{}}))

for flavour in ("async", "sync"):
    print(run("answer", flavour).value)
    try:
        run("raise", flavour)
    except Exception as exc:
        print(repr(exc))
"""
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parents[1],
        # No database to reach, whatever this machine's `.env` holds.
        env={**os.environ, "DB_URL": ""},
        capture_output=True, text=True,
    )

    assert result.stdout.splitlines() == [
        "imported",
        "the answer", "ConnectionError('reset by peer')",
        "the answer", "ConnectionError('reset by peer')",
    ], result.stderr
    said = result.stderr.splitlines()
    assert len(said) == 4, result.stderr
    assert all(
        line.startswith(
            "Call log: setting up a model call's row failed (ModuleNotFoundError: "
        )
        and module in line
        for line in said
    ), result.stderr


# --------------------------------------------------------------------------
# A write cut short (#393): counted once, and the interrupt propagates
# --------------------------------------------------------------------------


# What interrupts each path. A cancellation can only reach the async one; a
# Ctrl-C reaches either. The name is the literal the ledger must file it under.
INTERRUPTS = [
    pytest.param("async", asyncio.CancelledError, "CancelledError", id="async-cancelled"),
    pytest.param("async", KeyboardInterrupt, "KeyboardInterrupt", id="async-ctrl-c"),
    pytest.param("sync", KeyboardInterrupt, "KeyboardInterrupt", id="sync-ctrl-c"),
]


def _outcome(call):
    """
    ``(result, raised)`` of ``call``, one of them ``None``. Caught inside the
    loop, because ``asyncio.run`` replaces a cancellation or a Ctrl-C with an
    exception of its own making, and these tests ask for **the same object**.
    """
    async def main():
        try:
            result = call()
            if inspect.isawaitable(result):
                result = await result
        except BaseException as exc:  # noqa: BLE001 — the test's own question
            return None, exc
        return result, None

    return asyncio.run(main())


def _fake_repository(monkeypatch, flavour, *, run=True, call=True):
    """
    Replace the flavour's repository with one whose two writes answer ``run``
    and ``call``, raising an answer that is an exception. Returns what was
    asked of it, in order.
    """
    asked = []

    def answer(name, outcome):
        asked.append(name)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    class FakeAsyncLog:
        async def record_run(self, row):
            return answer("run", run)

        async def record_call(self, row):
            return answer("call", call)

    class FakeSyncLog:
        def record_run(self, row):
            return answer("run", run)

        def record_call(self, row):
            return answer("call", call)

    if flavour == "async":
        monkeypatch.setattr(recorder, "AsyncCallLog", FakeAsyncLog)
    else:
        monkeypatch.setattr(recorder, "SyncCallLog", FakeSyncLog)
    return asked


_RECORDERS = {"async": recorder.record_call, "sync": recorder.record_call_sync}


def _a_real_repository_that_raises(monkeypatch, flavour, exc):
    """The real repository, over a connection whose ``execute`` raises ``exc``."""
    class Connection:
        def execution_options(self, **options):
            return self

        def execute(self, statement):
            raise exc

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

    class AsyncConnection:
        async def execution_options(self, **options):
            return self

        async def execute(self, statement):
            raise exc

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc_info):
            return False

    connection = {"async": AsyncConnection, "sync": Connection}[flavour]
    monkeypatch.setattr(
        engine_module, f"get_{flavour}_engine", lambda: SimpleNamespace(connect=connection)
    )


def _writes_said_lost(caplog):
    """The ledger's warnings, up to the target: which row each one names."""
    return [
        r.getMessage().partition(" at ")[0]
        for r in caplog.records if r.name == "ai_common.call_log.repos.ledger"
    ]


@pytest.fixture
def gate_open(monkeypatch):
    """The log enabled, on a URL nothing here connects to."""
    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)
    monkeypatch.setattr(
        engine_module, "registered",
        lambda: SimpleNamespace(project="a-project", db_url=lambda: "postgresql://h/d"),
    )


@pytest.mark.parametrize(("flavour", "interrupt", "name"), INTERRUPTS)
def test_an_interrupted_call_write_is_counted_and_the_interrupt_propagates(
    monkeypatch, fake_run, caplog, flavour, interrupt, name,
):
    """
    The repository absorbs an ``Exception`` and nothing wider, so this passed
    it uncounted, and with no other write the report said none was attempted.
    """
    raised = interrupt()
    asked = _fake_repository(monkeypatch, flavour, call=raised)

    with caplog.at_level(logging.WARNING):
        _, caught = _outcome(lambda: _RECORDERS[flavour](build()))

    assert caught is raised
    assert asked == ["run", "call"]
    assert _writes_said_lost(caplog) == ["Call log write failed (call)"]
    assert LEDGER.failed == 1
    assert LEDGER.failures == {name: 1}
    assert LEDGER.report() == f"Call log: 0 of 1 writes landed; 1 failed (1× {name})."


@pytest.mark.parametrize(("flavour", "interrupt", "name"), INTERRUPTS)
def test_an_interrupted_run_open_is_counted_once_and_the_call_is_not_tried(
    monkeypatch, fake_run, caplog, flavour, interrupt, name,
):
    """Named a call, the row that was being written: the run is opened again later."""
    raised = interrupt()
    asked = _fake_repository(monkeypatch, flavour, run=raised)

    with caplog.at_level(logging.WARNING):
        _, caught = _outcome(lambda: _RECORDERS[flavour](build()))

    assert caught is raised
    assert asked == ["run"]
    assert _writes_said_lost(caplog) == ["Call log write failed (call)"]
    assert context_module.RUN.written is False
    assert LEDGER.report() == f"Call log: 0 of 1 writes landed; 1 failed (1× {name})."


@pytest.mark.parametrize(("flavour", "interrupt", "name"), INTERRUPTS)
def test_an_interrupt_while_a_failed_call_is_logged_carries_the_original(
    monkeypatch, fake_run, gate_open, flavour, interrupt, name,
):
    """
    The case #393 was filed on: a cancelled call is being logged when a second
    interrupt lands. The caller gets the second, with the first as its context
    and shown in its traceback, which a ``raise … from`` would replace or hide.
    """
    first, second = interrupt("first"), interrupt("second")
    _fake_repository(monkeypatch, flavour, call=second)
    runnable = _FakeRunnable(raises=first)
    call = {"async": llm_call, "sync": llm_call_sync}[flavour]

    _, caught = _outcome(
        lambda: call(runnable, "the prompt", model_params=MODEL_PARAMS, stage="A2")
    )

    assert caught is second
    assert caught.__context__ is first
    assert caught.__suppress_context__ is False
    assert LEDGER.failures == {name: 1}


def test_a_deadline_that_fires_during_the_write_is_still_a_timeout(
    monkeypatch, fake_run, gate_open,
):
    """
    ``asyncio.timeout`` turns its own cancellation back into ``TimeoutError``
    only if what arrives is a cancellation. The task's count of cancellations is
    read as well, because the ``TimeoutError`` alone cannot show an extra
    ``uncancel()``: that one loses a second cancellation pending beside the
    deadline's, and a lone deadline still times out. That it is the same object
    is the identity tests' to pin.
    """
    class SlowLog:
        async def record_run(self, row):
            return True

        async def record_call(self, row):
            await asyncio.sleep(10)

    monkeypatch.setattr(recorder, "AsyncCallLog", SlowLog)

    pending = []

    async def run():
        async with asyncio.timeout(0.05):
            try:
                await llm_call(
                    _FakeRunnable(a_payload(parsed=_Parsed())), "the prompt",
                    model_params=MODEL_PARAMS, stage="A2",
                )
            except asyncio.CancelledError:
                pending.append(asyncio.current_task().cancelling())
                raise

    with pytest.raises(TimeoutError):
        asyncio.run(run())

    assert pending == [1]
    assert LEDGER.failures == {"CancelledError": 1}


@pytest.mark.parametrize(("flavour", "interrupt", "name"), INTERRUPTS)
def test_a_count_that_fails_does_not_replace_the_interrupt(
    monkeypatch, fake_run, caplog, flavour, interrupt, name,
):
    """
    A cancellation that arrives above as an ``OSError`` is one nobody honours.
    The loss is logged by type, and the message that could quote a secret is not.
    """
    raised = interrupt()
    _fake_repository(monkeypatch, flavour, call=raised)
    # Built here, because the log quotes the source line that raises.
    fault = OSError("a secret")

    def broken(self, exc, **kwargs):
        raise fault

    monkeypatch.setattr(WriteLedger, "record_failed", broken)

    with caplog.at_level(logging.ERROR):
        _, caught = _outcome(lambda: _RECORDERS[flavour](build()))

    assert caught is raised
    (record,) = caplog.records
    assert record.getMessage().startswith(
        f"Call log: a call was lost ({name}) and could not be counted (OSError), at:\n"
    )
    assert "a secret" not in caplog.text


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_ordinary_write_failure_is_counted_once_and_not_raised(
    monkeypatch, fake_run, gate_open, flavour,
):
    """
    The real repository, over a connection whose ``execute`` raises: it counts
    an ``Exception`` itself, so a recorder that counted it too would say 2.
    """
    _a_real_repository_that_raises(monkeypatch, flavour, OSError("reset by peer"))
    context_module.RUN.written = True

    result, caught = _outcome(lambda: _RECORDERS[flavour](build()))

    assert (result, caught) == (False, None)
    assert LEDGER.failures == {"OSError": 1}
    assert LEDGER.failed == 1


@pytest.mark.parametrize("run_written", [False, True], ids=["run-row", "call-row"])
@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_ctrl_c_while_a_failed_row_is_being_counted_is_counted_on_top_of_it(
    monkeypatch, fake_run, gate_open, flavour, run_written,
):
    """
    A known miscount, pinned as it is and not as it should be (#550): one
    write, and two in the report. The repository has counted the failure when
    the Ctrl-C lands in the warning that says so, and the recorder cannot see
    that. A fix changes this test's literal.
    """
    _a_real_repository_that_raises(monkeypatch, flavour, OSError("reset by peer"))
    context_module.RUN.written = run_written
    raised, said = KeyboardInterrupt(), []

    def interrupted_once(message, *args, **kwargs):
        said.append(message)
        if len(said) == 1:
            raise raised

    monkeypatch.setattr(ledger_module.logger, "warning", interrupted_once)

    _, caught = _outcome(lambda: _RECORDERS[flavour](build()))

    assert caught is raised
    assert LEDGER.report() == (
        "Call log: 0 of 2 writes landed; 2 failed (1× KeyboardInterrupt, 1× OSError)."
    )


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_a_ctrl_c_while_the_row_is_being_built_is_counted_nowhere(
    monkeypatch, fake_run, gate_open, flavour,
):
    """
    The other known miscount, also pinned as it is: the call was made, and has
    neither a row nor a count. The write had not begun, so the recorder's net
    was not yet entered. The failure being logged is still the context.
    """
    first, raised = OSError("reset by peer"), KeyboardInterrupt()
    asked = _fake_repository(monkeypatch, flavour)

    def interrupted(**kwargs):
        raise raised

    monkeypatch.setattr(recorder, "build_call_row", interrupted)
    call = {"async": llm_call, "sync": llm_call_sync}[flavour]

    _, caught = _outcome(
        lambda: call(_FakeRunnable(raises=first), "the prompt", model_params=MODEL_PARAMS)
    )

    assert caught is raised
    assert caught.__context__ is first
    assert asked == []
    assert LEDGER.attempted == 0


@pytest.mark.parametrize("flavour", ["async", "sync"])
def test_an_exception_that_escapes_the_repository_is_neither_counted_nor_absorbed_here(
    monkeypatch, fake_run, flavour,
):
    """
    Only an interrupt is this net's. The repository counts every ``Exception``
    it takes, so one arriving here is a defect, and goes on as it always did.
    """
    defect = RuntimeError("repository defect")
    _fake_repository(monkeypatch, flavour, call=defect)

    _, caught = _outcome(lambda: _RECORDERS[flavour](build()))

    assert caught is defect
    assert LEDGER.attempted == 0
