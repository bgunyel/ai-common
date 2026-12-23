"""
Unit tests for the repository layer. Nothing here connects to anything.

The layer is split so that this is possible: ``statements.py`` builds Core
constructs and never executes them, so **what the log is about to write can be
compiled to a string and read**, which is the only way to check the two
properties that are otherwise invisible until much later —

- **that every UPDATE carries ``updated_at``.** It is applied by SQLAlchemy when
  the *statement* is built, so it is a property of how the statement was
  constructed rather than of the schema. A repository that reached for
  ``text()`` would still pass its own round-trip test while silently leaving the
  column at its insert value; the compiled SQL is where the difference shows.
- **that a cost is bound as a ``Decimal``** and a duration is not.

What is checked live rather than here, on 2026-08-26, because no compiled string
can show it: that ``AUTOCOMMIT`` actually commits (rows read back from a second
connection), that ``updated_at`` actually moves (+2.4s on a real UPDATE while
``created_at`` held), that a cost round-trips exactly, and that
``pending_enrichment`` uses the partial index — ``Index Scan using
ix_llm_attempt_pending_enrichment``, confirmed by ``EXPLAIN``.

Expected values are **literals**. The compiled SQL is asserted against written-out
strings and never against a string built the way the code builds it.
"""
import asyncio
import inspect
import logging
import threading
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest
from sqlalchemy import literal, select
from sqlalchemy.dialects import postgresql

from ai_common.call_log import engine as engine_module
from ai_common.call_log.models import EnrichmentOutcome, LlmAttempt, LlmCall, LlmRun
from ai_common.call_log.repos import LEDGER, AsyncCallLog, SyncCallLog, WriteLedger, reset_ledger
from ai_common.call_log.repos import call_log as call_log_module
from ai_common.call_log.repos import ledger as ledger_module
from ai_common.call_log.repos import statements

# Same sentinel password as test_db_engine, for the same reason: it appears in
# no other test, so finding it in a log record means redaction did not happen.
FAKE_URL = "postgresql://postgres.abcdefghijkl:hunter2@aws-0-eu-central-2.pooler.supabase.com:5432/postgres"
FAKE_PASSWORD = "hunter2"

RUN_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
CALL_ID = uuid.UUID("22222222-2222-4222-8222-222222222222")
ATTEMPT_ID = uuid.UUID("33333333-3333-4333-8333-333333333333")
WHEN = datetime(2026, 8, 26, 12, 0, tzinfo=timezone.utc)


def sql(statement) -> str:
    """The statement as Postgres will receive it, parameters left as binds."""
    return str(statement.compile(dialect=postgresql.dialect()))


def a_run(**overrides) -> LlmRun:
    fields = dict(
        run_id=RUN_ID, project="a-project", entry_point="probe_a2_stability.py",
        commit_sha="c6cf492",
        git_dirty_paths=["docs/todo.md"], started_at=WHEN, hostname="workstation",
    )
    return LlmRun(**{**fields, **overrides})


def a_call(**overrides) -> LlmCall:
    fields = dict(
        call_id=CALL_ID, run_id=RUN_ID, model="deepseek-v4-flash-0731",
        llm_server="openrouter", status="OK", call_seconds=12.5, started_at=WHEN,
        prompt_sha256="d" * 64,
    )
    return LlmCall(**{**fields, **overrides})


def an_attempt(**overrides) -> LlmAttempt:
    # Every NOT NULL column without a default, so the insert tests compile a
    # row the schema would accept: `run_id` and `metadata_header` were missing
    # until #432, which made a complete attempt indistinguishable from one the
    # database refuses.
    fields = dict(
        attempt_id=ATTEMPT_ID, call_id=CALL_ID, run_id=RUN_ID, seq=1,
        llm_server="openrouter", started_at=WHEN, request_seconds=11.9,
        metadata_header="injected",
    )
    return LlmAttempt(**{**fields, **overrides})


@pytest.fixture(autouse=True)
def _clean_ledger():
    reset_ledger()
    yield
    reset_ledger()


def resolve(result):
    """
    The result of a repository call, whichever flavour produced it.

    ``AsyncCallLog``'s methods are coroutines and ``SyncCallLog``'s are not, so
    every test below runs against both by awaiting only what needs awaiting.
    That parametrisation is not tidiness: the two classes are written out
    separately on purpose, and a test that exercised one of them would leave the
    other — **the judge path, which is the async one** — covered by nothing.
    Mutation found exactly that: a mutant that made the async ``_write`` re-raise
    instead of counting survived the whole suite.
    """
    if inspect.isawaitable(result):
        return asyncio.run(result)
    return result


@pytest.fixture(params=[SyncCallLog, AsyncCallLog], ids=["sync", "async"])
def enabled_log(request, monkeypatch):
    """
    A repository with the gate forced open and both engines replaced.

    Forcing the gate is the point of the fixture and is safe: the engines it
    would reach are replaced in the same breath, so nothing can leave the
    process. Trap 5 is tested separately, on the unforced gate.
    """
    monkeypatch.setattr(
        engine_module, "registered", lambda: SimpleNamespace(project="a-project", db_url=lambda: FAKE_URL)
    )
    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)
    return request.param()


class _FakeConnection:
    """Records what the repository asks of a connection, and answers nothing."""

    def __init__(self, calls: list):
        self.calls = calls

    def execution_options(self, **options):
        self.calls.append(options)
        return self

    def execute(self, statement):
        self.calls.append("execute")
        return SimpleNamespace(all=list, scalar=lambda: None)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class _FakeAsyncConnection(_FakeConnection):
    """
    The same, with the awaitables the async API actually returns.

    ``AsyncConnection.execution_options`` is a coroutine function while the
    synchronous one is not, which is the kind of asymmetry that makes one
    flavour work and the other fail at runtime only.
    """

    async def execution_options(self, **options):
        return _FakeConnection.execution_options(self, **options)

    async def execute(self, statement):
        return _FakeConnection.execute(self, statement)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


@pytest.fixture
def recorded_connection(enabled_log, monkeypatch):
    """Replace whichever engine this flavour reaches with one that records."""
    calls: list = []
    is_async = isinstance(enabled_log, AsyncCallLog)
    connection = (_FakeAsyncConnection if is_async else _FakeConnection)(calls)
    engine = SimpleNamespace(connect=lambda: connection)
    monkeypatch.setattr(
        engine_module,
        "get_async_engine" if is_async else "get_sync_engine",
        lambda: engine,
    )
    return calls


# --------------------------------------------------------------------------
# Money
# --------------------------------------------------------------------------


def test_a_float_price_becomes_an_exact_decimal():
    """
    `Decimal(0.1)` is 0.1000000000000000055511151231257827…; `Decimal(str(0.1))`
    is 0.1. The whole reason the column is NUMERIC is that these are summed.
    """
    assert statements.to_money(0.1) == Decimal("0.1")
    assert str(statements.to_money(0.1)) == "0.1"


def test_a_price_of_none_stays_none_and_does_not_become_zero():
    """Null means the provider did not report a price. Zero means it was free."""
    assert statements.to_money(None) is None


def test_a_decimal_price_is_left_alone():
    assert statements.to_money(Decimal("0.00123")) == Decimal("0.00123")


def test_a_cost_is_bound_as_a_decimal_and_a_duration_is_not():
    """
    `Float` subclasses `Numeric` in SQLAlchemy, so the obvious isinstance check
    converts `call_seconds` as well — handing psycopg a Decimal for a double
    precision column, and implying a precision a stopwatch does not have.
    """
    values = statements.values_of(a_call(cost=0.00123))

    assert values[LlmCall.__table__.c.cost] == Decimal("0.00123")
    assert isinstance(values[LlmCall.__table__.c.cost], Decimal)
    assert values[LlmCall.__table__.c.call_seconds] == 12.5
    assert isinstance(values[LlmCall.__table__.c.call_seconds], float)


# --------------------------------------------------------------------------
# Turning a model instance into values
# --------------------------------------------------------------------------


def test_the_metadata_column_is_read_from_its_python_attribute():
    """
    `llm_call.metadata` is mapped as `call_metadata`, but `Column.key` is still
    `metadata` — only the mapper knows about the rename. Iterating the table's
    columns and calling `getattr(row, column.key)` therefore reads SQLAlchemy's
    own `MetaData` object off the class and binds it as a value.
    """
    values = statements.values_of(a_call(call_metadata={"panelist": 3}))

    assert values[LlmCall.__table__.c.metadata] == {"panelist": 3}


def test_unset_columns_are_omitted_so_the_server_defaults_apply():
    """
    `created_at` and `updated_at` are filled by the database. Binding NULL for
    them would override the default with an error, and binding a Python clock
    would stamp rows from several machines against several clocks — the one
    ordering a call log exists to support.
    """
    values = statements.values_of(a_call())

    assert LlmCall.__table__.c.created_at not in values
    assert LlmCall.__table__.c.updated_at not in values
    assert LlmCall.__table__.c.stage not in values


# --------------------------------------------------------------------------
# The statements
# --------------------------------------------------------------------------


def test_a_run_insert_does_nothing_when_the_run_is_already_open():
    """
    Lazily created by the first call or attempt row that needs it; every later
    open conflicts.
    """
    compiled = sql(statements.insert_run(a_run()))

    assert "INSERT INTO llm_log.llm_run" in compiled
    assert "ON CONFLICT (run_id) DO NOTHING" in compiled


def test_finishing_a_run_carries_updated_at():
    compiled = sql(statements.finish_run(RUN_ID, WHEN, seam_matched=3, seam_unmatched=1))

    assert "UPDATE llm_log.llm_run SET" in compiled
    assert "updated_at=now()" in compiled


def test_finishing_a_run_writes_the_seam_counters_beside_finished_at():
    """
    ``llm_run.seam_*`` are written at ``finish_run`` and nowhere else (#15, #433),
    so they are null exactly where ``finished_at`` is: on a run that did not
    finish normally. **The whole SET list and the bound values**, so a counter
    that went unwritten, or was written under the other's name, is red.
    """
    statement = statements.finish_run(RUN_ID, WHEN, seam_matched=3, seam_unmatched=1)
    compiled = statement.compile(dialect=postgresql.dialect())
    set_clause = str(compiled).split(" SET ", 1)[1].split(" WHERE ", 1)[0]

    assert set_clause == (
        "finished_at=%(finished_at)s::TIMESTAMP WITH TIME ZONE, "
        "seam_matched=%(seam_matched)s::INTEGER, "
        "seam_unmatched=%(seam_unmatched)s::INTEGER, "
        "updated_at=now()"
    )
    assert {k: compiled.params[k] for k in ("finished_at", "seam_matched", "seam_unmatched")} == {
        "finished_at": WHEN, "seam_matched": 3, "seam_unmatched": 1,
    }


def test_a_run_whose_counters_were_never_taken_writes_them_as_null():
    """
    ``None`` is the seam saying the socket patch never went on (#450 review
    round 2, G4). It binds as null, never as 0: a 0 is a count, and nobody took
    one.
    """
    compiled = statements.finish_run(
        RUN_ID, WHEN, seam_matched=None, seam_unmatched=None
    ).compile(dialect=postgresql.dialect())

    assert {k: compiled.params[k] for k in ("finished_at", "seam_matched", "seam_unmatched")} == {
        "finished_at": WHEN, "seam_matched": None, "seam_unmatched": None,
    }
    assert "seam_matched=%(seam_matched)s::INTEGER" in str(compiled)


def test_enriching_an_attempt_carries_updated_at():
    compiled = sql(statements.enrich_attempt(ATTEMPT_ID, outcome=EnrichmentOutcome.ABSENT))

    assert "UPDATE llm_log.llm_attempt SET" in compiled
    assert "updated_at=now()" in compiled


def test_enrichment_always_writes_the_stamp_even_when_it_found_nothing():
    """
    Trap 4. *Not yet swept* and *swept, nothing there* must stay
    distinguishable, or every sweep re-fetches the same permanently-missing
    generations forever. The stamp is not a parameter at all since #436: it is
    the database's clock, so no caller can build a stamping write without it.
    """
    compiled = sql(statements.enrich_attempt(ATTEMPT_ID, outcome=EnrichmentOutcome.ABSENT))

    assert "enriched_at=now()" in compiled
    assert "routing_chain=" in compiled


def test_enrichment_sets_exactly_the_phase_2_findings_the_stamp_and_the_count():
    """
    `native_finish_reason` and `generation_time` are phase 1 since #24. The
    socket is to write them off the response body. The stamping UPDATE binds
    every finding it names, and absent ones bind as NULL. So any column outside
    phase 2 left in it would be erased by the sweep on every row it stamps.

    **The whole SET list, not the two names that were moved.** Asserting that
    those two are absent would let any other phase-1 column in, such as
    `endpoints`, `served_provider` or `system_fingerprint`. Review round 1 of
    #428 called this class *narrower than its prose*. `served_provider_alt` in
    particular: the chain's own provider reading is archived inside
    `routing_chain` and `generation_record`, and never written over it (#436).
    """
    compiled = sql(statements.enrich_attempt(ATTEMPT_ID, outcome=EnrichmentOutcome.ABSENT))
    set_clause = compiled.split(" SET ", 1)[1].split(" WHERE ", 1)[0]

    assert {item.split("=", 1)[0] for item in set_clause.split(", ")} == {
        "routing_chain", "latency", "generation_record", "enriched_at",
        "enrichment_outcome", "enrich_attempts", "last_enrich_attempt_at", "updated_at",
    }


def test_a_stamp_reads_the_database_clock_and_counts_the_look():
    """
    The 60 s floor compares `last_enrich_attempt_at` against the database's
    `now()`, so a stamp in the sweep host's clock would compare two machines'
    clocks: a host two minutes behind re-fetches on every pass (#436, comment
    from #437's review). Both stamps are `now()` in the SQL, never a bind.
    """
    compiled = sql(statements.enrich_attempt(ATTEMPT_ID, outcome=EnrichmentOutcome.FOUND,
                                             generation_record={"data": {}}))

    assert "enriched_at=now()" in compiled
    assert "last_enrich_attempt_at=now()" in compiled
    assert "enrich_attempts=(llm_log.llm_attempt.enrich_attempts + " in compiled


def test_a_stamp_writes_the_outcome_value_not_its_name():
    """
    Decision 12: the column is text and holds `.value`. The two coincide for
    this enum today, so the literal is the string, not the member.
    """
    compiled = statements.enrich_attempt(
        ATTEMPT_ID, outcome=EnrichmentOutcome.UNREACHABLE
    ).compile(dialect=postgresql.dialect())

    assert compiled.params["enrichment_outcome"] == "UNREACHABLE"


def test_an_unreachable_stamp_never_overwrites_an_earlier_stamp():
    """
    Two overlapping sweeps select the same pending rows. The guard in the WHERE
    makes a second ``UNREACHABLE`` a no-op whatever the row holds, so it can
    never replace an answer another sweep committed first (#436, #463).
    """
    compiled = sql(statements.enrich_attempt(ATTEMPT_ID, outcome=EnrichmentOutcome.UNREACHABLE))

    assert compiled.endswith(
        "WHERE llm_log.llm_attempt.attempt_id = %(attempt_id_1)s::UUID "
        "AND llm_log.llm_attempt.enriched_at IS NULL"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"outcome": EnrichmentOutcome.FOUND, "generation_record": {"data": {}}},
        {"outcome": EnrichmentOutcome.ABSENT},
    ],
    ids=["found", "absent"],
)
def test_an_answer_stamp_overwrites_only_an_unreachable_one(kwargs):
    """
    #463: the first committed stamp won whatever it said, so a one-off
    ``UNREACHABLE`` from one sweep beat the record an overlapping sweep fetched
    for the same row, and the record was lost for good. An answer — a record,
    or the endpoint's own 404 — replaces a non-answer; it still replaces no
    other answer, and nothing replaces it. **The trade:** the same statement
    sets ``enriched_at=now()``, so a re-stamp rewrites the time to the
    answer's transaction start, not its commit, and it can move backwards.
    """
    statement = statements.enrich_attempt(ATTEMPT_ID, **kwargs)
    compiled = statement.compile(dialect=postgresql.dialect())

    assert "enriched_at=now()" in str(compiled).split(" SET ", 1)[1].split(" WHERE ", 1)[0]
    assert str(compiled).endswith(
        "WHERE llm_log.llm_attempt.attempt_id = %(attempt_id_1)s::UUID "
        "AND (llm_log.llm_attempt.enriched_at IS NULL "
        "OR llm_log.llm_attempt.enrichment_outcome = %(enrichment_outcome_1)s::VARCHAR)"
    )
    assert compiled.params["enrichment_outcome_1"] == "UNREACHABLE"


def test_a_found_record_is_bound_whole_with_its_chain_and_latency():
    chain = [{"provider_name": "Baidu", "status": 200}]
    record = {"data": {"latency": 718, "provider_responses": chain}}
    compiled = statements.enrich_attempt(
        ATTEMPT_ID, outcome=EnrichmentOutcome.FOUND,
        routing_chain=chain, latency=718, generation_record=record,
    ).compile(dialect=postgresql.dialect())

    assert compiled.params["routing_chain"] == [{"provider_name": "Baidu", "status": 200}]
    assert compiled.params["latency"] == 718
    assert compiled.params["generation_record"] == {
        "data": {"latency": 718, "provider_responses": [{"provider_name": "Baidu", "status": 200}]}
    }


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"outcome": "FOUND", "generation_record": {"data": {}}}, TypeError),
        ({"outcome": None}, TypeError),
        ({"outcome": EnrichmentOutcome.FOUND}, ValueError),
        ({"outcome": EnrichmentOutcome.ABSENT, "latency": 1.0}, ValueError),
        ({"outcome": EnrichmentOutcome.UNREACHABLE, "routing_chain": []}, ValueError),
        ({"outcome": EnrichmentOutcome.ABSENT, "generation_record": {"data": {}}}, ValueError),
    ],
    ids=["a-string", "none", "found-without-record", "absent-with-latency",
         "unreachable-with-chain", "absent-with-record"],
)
def test_a_stamp_that_would_misstate_what_was_found_is_refused(kwargs, error):
    """
    `FOUND` is a record in hand, and `ABSENT` and `UNREACHABLE` are its
    absence: a terminal stamp carrying findings, or a `FOUND` carrying none,
    would read as a fact the endpoint never stated. Refused at the builder,
    which the repository calls inside its `try`, so a caller's bug is a counted
    miss and never a crash.
    """
    with pytest.raises(error):
        statements.enrich_attempt(ATTEMPT_ID, **kwargs)


def test_a_deferral_counts_the_look_and_stamps_nothing():
    """
    #23: a 404 younger than the give-up bound writes no stamp — a second
    statement builder, not a relaxed `enrich_attempt`, because that builder's
    required stamp is trap 4's guarantee. Its whole SET list, read as a literal.
    """
    compiled = sql(statements.defer_enrichment(ATTEMPT_ID))

    assert compiled == (
        "UPDATE llm_log.llm_attempt SET "
        "enrich_attempts=(llm_log.llm_attempt.enrich_attempts + %(enrich_attempts_1)s::INTEGER), "
        "last_enrich_attempt_at=now(), updated_at=now() "
        "WHERE llm_log.llm_attempt.attempt_id = %(attempt_id_1)s::UUID "
        "AND llm_log.llm_attempt.enriched_at IS NULL"
    )


def test_a_deferral_adds_one_look():
    compiled = statements.defer_enrichment(ATTEMPT_ID).compile(dialect=postgresql.dialect())

    assert compiled.params == {"enrich_attempts_1": 1, "attempt_id_1": ATTEMPT_ID}


@pytest.mark.parametrize(
    "write, expected",
    [
        (statements.EnrichmentWrite(ATTEMPT_ID, None), "UPDATE llm_log.llm_attempt SET enrich_attempts="),
        (statements.EnrichmentWrite(ATTEMPT_ID, EnrichmentOutcome.ABSENT), "enriched_at=now()"),
    ],
    ids=["defer", "stamp"],
)
def test_a_write_with_no_outcome_defers_and_one_with_an_outcome_stamps(write, expected):
    assert expected in sql(statements.enrichment_write(write))


# psycopg is the dialect the sync path binds through. Its JSONB processor is
# where JSON `null` and SQL NULL part ways, so the generic dialect cannot show
# this.
PSYCOPG = postgresql.psycopg.dialect()


@pytest.mark.parametrize("column", ["routing_chain", "generation_record"])
def test_an_absent_finding_is_bound_as_sql_null_not_json_null(column):
    """
    Trap 4 depends on it. *Swept, nothing there* is `enriched_at` set with
    `routing_chain IS NULL`. Under bare `JSONB()` an absent finding was
    processed to `Jsonb(None)`, the JSON value `null`, and `IS NULL` is false
    for it (#428, review round 1, G1). A compiled-SQL literal reads the same
    either way, so this reads the processed bind value. `generation_record` is
    the second JSONB finding since #436.
    """
    compiled = statements.enrich_attempt(
        ATTEMPT_ID, outcome=EnrichmentOutcome.ABSENT
    ).compile(dialect=PSYCOPG)
    type_ = compiled.binds[column].type.dialect_impl(PSYCOPG)

    assert compiled.params[column] is None
    assert type_.bind_processor(PSYCOPG)(None) is None


def test_the_call_insert_writes_the_metadata_column_by_its_database_name():
    compiled = sql(statements.insert_call(a_call(call_metadata={"panelist": 3})))

    assert "INSERT INTO llm_log.llm_call" in compiled
    assert "metadata" in compiled
    assert "call_metadata" not in compiled


def test_the_pending_set_implies_the_partial_index_predicate():
    """
    The query's WHERE **implies** `ix_llm_attempt_pending_enrichment`'s rather
    than matching it: the 60 s rate floor is in the query and deliberately not
    in the index, since `now() - interval` is not immutable. A partial index is
    used whenever the query's WHERE implies the index's, and the table only
    grows — nothing is ever deleted.

    The floor's constant is asserted inline, which is why the statement spells
    it with `text()` rather than a `timedelta`: a bind parameter would hide it,
    and a 60 s → 60 h mutation would stay green (#24 §6d).
    """
    compiled = sql(statements.pending_enrichment("openrouter", project="a-project", limit=10))

    assert "llm_log.llm_attempt.enriched_at IS NULL" in compiled
    assert "llm_log.llm_attempt.generation_id IS NOT NULL" in compiled
    assert "llm_log.llm_attempt.llm_server = " in compiled
    assert "llm_log.llm_attempt.last_enrich_attempt_at IS NULL" in compiled
    assert "now() - interval '60 seconds'" in compiled
    assert (
        "(llm_log.llm_attempt.last_enrich_attempt_at IS NULL OR "
        "llm_log.llm_attempt.last_enrich_attempt_at < now() - interval '60 seconds')"
    ) in compiled
    assert "LIMIT" in compiled


def test_the_newest_pending_row_is_one_generation_id_by_age_with_no_floor():
    """
    The sweep's control of last resort (#436's review round 4, C1): the
    newest attempt still pending, so that it lies past any block of failing
    rows old enough to come first. No floor, because it is fetched and never
    written. The whole statement, as a literal.

    Since #467 its rule and its id are the working set's, so the control can
    be drawn from any row the working set can hold: a header-only row with
    no response, or with a 200 (#520), is pending, and it is asked by its
    header id.
    """
    assert sql(statements.newest_pending("openrouter", project="a-project")) == (
        "SELECT coalesce(llm_log.llm_attempt.generation_id, llm_log.llm_attempt.generation_id_header) "
        "AS generation_id \nFROM llm_log.llm_attempt \n"
        "WHERE llm_log.llm_attempt.enriched_at IS NULL "
        "AND llm_log.llm_attempt.run_id IN (SELECT llm_log.llm_run.run_id \nFROM llm_log.llm_run \n"
        "WHERE llm_log.llm_run.project = %(project_1)s::VARCHAR) "
        "AND (llm_log.llm_attempt.generation_id IS NOT NULL "
        "OR llm_log.llm_attempt.generation_id IS NULL AND llm_log.llm_attempt.generation_id_header IS NOT NULL "
        "AND (llm_log.llm_attempt.http_status IS NULL OR llm_log.llm_attempt.http_status = 200)) "
        "AND llm_log.llm_attempt.llm_server = %(llm_server_1)s::VARCHAR "
        "ORDER BY llm_log.llm_attempt.started_at DESC \n LIMIT %(param_1)s::INTEGER"
    )


def test_the_pending_set_takes_a_header_only_row_with_no_response_or_a_200():
    """
    #467 and #520. *Body first, header as fallback* is the read-side rule the
    model states for the two id columns, and the sweep is the read side it
    exists for. A header-only row is pending when it got no response
    (``http_status IS NULL``, a raised body read) or a 200 whose body carried
    no usable id. The whole ``WHERE`` up to the floor, as a literal.

    **The 200 is inline, not a bind parameter**: a partial index is used only
    where the planner can prove the query's ``WHERE`` implies the index's
    predicate, and ``literal`` pins here that it is spelled so it can.

    The status term is 200 exactly. Every other status stays out: **a 400**
    for the reason on record, that #23's paired control measured the endpoint
    to hold nothing for its generation. A streamed 200 cannot be told from a
    body with no id (#449), so it is taken with it. A 400 whose body read
    raised has a null status and is taken in.
    """
    compiled = sql(statements.pending_enrichment("openrouter", project="a-project", limit=10))

    assert (
        "WHERE llm_log.llm_attempt.enriched_at IS NULL "
        "AND llm_log.llm_attempt.run_id IN (SELECT llm_log.llm_run.run_id \nFROM llm_log.llm_run \n"
        "WHERE llm_log.llm_run.project = %(project_1)s::VARCHAR) "
        "AND (llm_log.llm_attempt.generation_id IS NOT NULL "
        "OR llm_log.llm_attempt.generation_id IS NULL AND llm_log.llm_attempt.generation_id_header IS NOT NULL "
        "AND (llm_log.llm_attempt.http_status IS NULL OR llm_log.llm_attempt.http_status = 200)) "
        "AND llm_log.llm_attempt.llm_server = %(llm_server_1)s::VARCHAR AND "
        "(llm_log.llm_attempt.last_enrich_attempt_at IS NULL OR "
    ) in compiled


def test_the_pending_set_is_ordered_least_recently_looked_at_first():
    """
    #436's review round 2, C1: ordered oldest first alone, a row with a lasting
    condition of its own came first in every pass and could end every pass, for
    good. Least recently looked at first puts every row a pass writes behind
    every row looked at before it. ``NULLS FIRST`` is spelled because Postgres
    sorts nulls last ascending, which would put every never-looked row behind
    every looked one; ``started_at`` breaks ties, oldest first.
    """
    compiled = sql(statements.pending_enrichment("openrouter", project="a-project", limit=10))

    assert (
        "ORDER BY llm_log.llm_attempt.last_enrich_attempt_at ASC NULLS FIRST, "
        "llm_log.llm_attempt.started_at \n LIMIT"
    ) in compiled


def test_the_pending_set_carries_the_give_up_verdict_with_the_bound_inline():
    """
    The give-up bound is the attempt's **age** (#23), judged by the database's
    clock against `started_at`, and selected beside each row so the sweep
    decides from a column and never from its own clock. Spelled inline for
    the floor's reason: a 24 h → 24 s mutation must turn this red.

    The id is the body's, or the header's when the body carried none (#467),
    under the label the sweep has always read. The argument order is the
    rule: a row carrying both is fetched by its body id.
    """
    compiled = sql(statements.pending_enrichment("openrouter", project="a-project", limit=10))

    assert compiled.startswith(
        "SELECT llm_log.llm_attempt.attempt_id, "
        "coalesce(llm_log.llm_attempt.generation_id, llm_log.llm_attempt.generation_id_header) "
        "AS generation_id, "
        "llm_log.llm_attempt.started_at < now() - interval '24 hours' AS past_bound \n"
        "FROM llm_log.llm_attempt"
    )


def test_a_call_without_an_id_is_refused_rather_than_defaulted():
    """
    The column would generate one and the caller would never learn it — fatal
    here, because `call_id` travels in a contextvar to the socket, which writes
    attempt rows against it before the call row exists.
    """
    with pytest.raises(ValueError, match="call_id"):
        statements.insert_call(a_call(call_id=None))

    with pytest.raises(ValueError, match="run_id"):
        statements.insert_call(a_call(run_id=None))

    with pytest.raises(ValueError, match="attempt_id"):
        statements.insert_attempt(an_attempt(attempt_id=None))


def test_an_attempt_without_a_run_id_is_refused_before_the_database_sees_it():
    """
    `llm_attempt.run_id` is NOT NULL with no default and `values_of` drops a
    `None`, so without this refusal a writer that forgot it compiles and is
    refused only by the database — and the attempt, perhaps billed, is lost.
    """
    with pytest.raises(ValueError, match="run_id"):
        statements.insert_attempt(an_attempt(run_id=None))


def test_a_complete_attempt_names_every_column_the_schema_requires():
    """Read as the insert's column list, not as substrings: `seq` is in `request_seconds`."""
    compiled = sql(statements.insert_attempt(an_attempt()))
    columns = compiled.split("INSERT INTO llm_log.llm_attempt (", 1)[1].split(")", 1)[0].split(", ")

    assert columns == [
        "attempt_id", "call_id", "run_id", "seq", "llm_server", "started_at",
        "metadata_header", "request_seconds",
    ]


def test_an_attempt_without_a_call_id_is_allowed():
    """
    A null `call_id` means a request made outside any call. That is how trap
    8 reports itself instead of hiding, so it must not be refused.
    """
    compiled = sql(statements.insert_attempt(an_attempt(call_id=None)))

    assert "INSERT INTO llm_log.llm_attempt" in compiled


# --------------------------------------------------------------------------
# The failure policy
# --------------------------------------------------------------------------


def unreachable(monkeypatch, message: str = "connection refused"):
    """Make both engines fail to build, whichever one this flavour reaches."""
    def explode():
        raise OSError(message)

    monkeypatch.setattr(engine_module, "get_sync_engine", explode)
    monkeypatch.setattr(engine_module, "get_async_engine", explode)


@pytest.mark.parametrize("flavour", [SyncCallLog, AsyncCallLog], ids=["sync", "async"])
def test_a_write_under_pytest_is_not_attempted_at_all(flavour):
    """
    Trap 5 at the repository, on the unforced gate — the layer that would do the
    writing, rather than the gate function on its own.
    """
    assert resolve(flavour().record_call(a_call())) is False
    assert LEDGER.attempted == 0


def test_an_unreachable_database_costs_a_row_and_not_the_run(enabled_log, monkeypatch):
    """Design §Failure policy rule 1: catch, do not raise into a judged call."""
    unreachable(monkeypatch)

    assert resolve(enabled_log.record_call(a_call())) is False
    assert LEDGER.failed == 1
    assert LEDGER.written == 0


def test_a_failed_write_is_counted_and_reported(enabled_log, monkeypatch, caplog):
    """Rule 2: never silent. The count is what an entry point reports."""
    unreachable(monkeypatch)
    with caplog.at_level(logging.WARNING):
        resolve(enabled_log.record_call(a_call()))

    assert "Call log write failed" in caplog.text
    assert "1 of 1 writes landed" not in LEDGER.report()
    assert "1 failed" in LEDGER.report()


def test_every_write_method_absorbs_a_failure(enabled_log, monkeypatch):
    """
    All of them, not just ``record_call``. Each method is one line, and one line
    is exactly what gets written without the ``try`` around it.
    """
    unreachable(monkeypatch)

    assert resolve(enabled_log.record_run(a_run())) is False
    assert resolve(enabled_log.finish_run(
        RUN_ID, WHEN, seam_matched=0, seam_unmatched=0
    )) is False
    assert resolve(enabled_log.record_call(a_call())) is False
    assert resolve(enabled_log.record_attempt(an_attempt())) is False
    assert resolve(enabled_log.pending_enrichment("openrouter", limit=10)) == []
    assert resolve(enabled_log.newest_pending("openrouter")) is None
    assert resolve(enabled_log.enrich_attempts(
        [statements.EnrichmentWrite(ATTEMPT_ID, None)]
    )) == statements.EnrichmentLanded(0)
    # Five writes, one each: a sweep pass whose transaction fails is tried once
    # more before it is given up, and only the retry's failure is counted — the
    # first is logged, since whether anything was lost is the retry's to say.
    # The two working-set reads are reads (#440), and never counted as writes.
    assert (LEDGER.attempted, LEDGER.failed) == (5, 5)
    assert (LEDGER.reads_attempted, LEDGER.reads_failed) == (2, 2)


def test_the_password_never_reaches_a_log_record(enabled_log, monkeypatch, caplog):
    """
    Trap 6. A driver's connection error may quote the DSN it failed on, and the
    failure is unrecoverable once written: it is in the log file whether or not
    it is in the code.
    """
    unreachable(monkeypatch, f"could not connect using {FAKE_URL}")
    with caplog.at_level(logging.WARNING):
        resolve(enabled_log.record_call(a_call()))

    assert FAKE_PASSWORD not in caplog.text
    assert "aws-0-eu-central-2.pooler.supabase.com:5432/postgres" in caplog.text


def test_a_caller_bug_is_a_missed_row_rather_than_a_crash(enabled_log):
    """
    A missing id raises out of the statement builder. The executor catches it
    like any other failure, so a bug in the wrapper costs the row it was
    writing rather than the judged run around it.

    This is the test that found the builders being called *outside* the ``try``,
    which made a caller's bug the one exception the failure policy let through.
    """
    assert resolve(enabled_log.record_call(a_call(call_id=None))) is False
    assert LEDGER.failures == {"ValueError": 1}


def test_a_single_row_write_asks_for_autocommit(enabled_log, recorded_connection):
    """
    141 ms against 48 ms, measured — SQLAlchemy otherwise wraps one statement in
    an implicit transaction and spends three round trips delivering it.

    **This pins the request, not the effect.** That AUTOCOMMIT actually commits
    was checked against the live instance on 2026-08-26, by reading the rows
    back from a second connection; no compiled statement can show it, and a
    mutant that deleted this option survived every other test in this file.
    """
    assert resolve(enabled_log.record_call(a_call())) is True

    assert {"isolation_level": "AUTOCOMMIT"} in recorded_connection
    assert "execute" in recorded_connection


class _FakeSavepoint:
    """
    ``conn.begin_nested()``: a savepoint, released if its block exits cleanly
    and rolled back to otherwise, the exception going on — SQLAlchemy's
    contract, recorded rather than performed.
    """

    def __init__(self, calls: list):
        self.calls = calls

    def __enter__(self):
        self.calls.append("savepoint")
        return self

    def __exit__(self, exc_type, *rest):
        self.calls.append("release" if exc_type is None else "rollback to savepoint")
        return False

    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, *exc_info):
        return self.__exit__(*exc_info)


class _FakeTransaction:
    """
    ``engine.begin()``: one transaction around every statement, committed only
    if the block exits cleanly, rolled back otherwise — SQLAlchemy's contract,
    recorded rather than performed. ``fail_at`` holds the executes, counted
    from 1 across every transaction the test opens, that raise.
    ``commit_fails_at`` holds the transactions, counted from 1 by ``begin``,
    whose commit raises **after it applied** — an acknowledgement lost on the
    wire (#465), recorded as ``"commit"`` then ``"commit raised"``. What either
    raises is an ``OSError``, or the exception ``raises`` names for that
    ``("execute", n)`` or ``("commit", n)`` (#526).
    """

    def __init__(
        self, calls: list, fail_at: set[int],
        commit_fails_at: set[int] | frozenset[int] = frozenset(), raises=None,
    ):
        self.raises = raises or {}
        self.calls = calls
        self.fail_at = fail_at
        self.commit_fails_at = commit_fails_at
        self.executed = 0
        self.begun = 0

    def begin_nested(self):
        return _FakeSavepoint(self.calls)

    def execute(self, statement):
        self.executed += 1
        if self.executed in self.fail_at:
            self.calls.append("execute raised")
            raise self.raises.get(
                ("execute", self.executed), OSError("server closed the connection unexpectedly")
            )
        self.calls.append(str(statement.compile(dialect=postgresql.dialect())).split(" WHERE ")[0])
        return SimpleNamespace(all=list)

    def __enter__(self):
        self.begun += 1
        self.calls.append("begin")
        return self

    def __exit__(self, exc_type, *rest):
        self.calls.append("commit" if exc_type is None else "rollback")
        if exc_type is None and self.begun in self.commit_fails_at:
            self.calls.append("commit raised")
            raise self.raises.get(
                ("commit", self.begun), OSError("server closed the connection unexpectedly")
            )
        return False


class _FakeAsyncTransaction(_FakeTransaction):
    async def execute(self, statement):
        return _FakeTransaction.execute(self, statement)

    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, *exc_info):
        return self.__exit__(*exc_info)


def transaction(enabled_log, monkeypatch, *, fail_at=(), commit_fails_at=(), raises=None) -> list:
    calls: list = []
    is_async = isinstance(enabled_log, AsyncCallLog)
    tx = (_FakeAsyncTransaction if is_async else _FakeTransaction)(
        calls, set(fail_at), set(commit_fails_at), raises
    )
    engine = SimpleNamespace(begin=lambda: tx)
    monkeypatch.setattr(
        engine_module, "get_async_engine" if is_async else "get_sync_engine", lambda: engine
    )
    return calls


PASS = [
    statements.EnrichmentWrite(
        ATTEMPT_ID, EnrichmentOutcome.FOUND, routing_chain=[], latency=718.0,
        generation_record={"data": {}},
    ),
    statements.EnrichmentWrite(uuid.UUID("44444444-4444-4444-8444-444444444444"), None),
    statements.EnrichmentWrite(
        uuid.UUID("55555555-5555-4555-8555-555555555555"), EnrichmentOutcome.ABSENT
    ),
]
STAMP = (
    "UPDATE llm_log.llm_attempt SET routing_chain=%(routing_chain)s::JSONB, latency=%(latency)s, "
    "generation_record=%(generation_record)s::JSONB, enriched_at=now(), "
    "enrichment_outcome=%(enrichment_outcome)s::VARCHAR, "
    "enrich_attempts=(llm_log.llm_attempt.enrich_attempts + %(enrich_attempts_1)s::INTEGER), "
    "last_enrich_attempt_at=now(), updated_at=now()"
)
DEFER = (
    "UPDATE llm_log.llm_attempt SET "
    "enrich_attempts=(llm_log.llm_attempt.enrich_attempts + %(enrich_attempts_1)s::INTEGER), "
    "last_enrich_attempt_at=now(), updated_at=now()"
)


def test_a_sweep_pass_is_one_transaction_committed_whole(enabled_log, monkeypatch):
    """
    #23: one transaction per pass, the one place the repositories leave
    ``AUTOCOMMIT``. Each write is the statement its outcome calls for — a
    stamp, a deferral, a stamp — in the pass's order, inside one ``begin``.
    """
    calls = transaction(enabled_log, monkeypatch)

    assert resolve(enabled_log.enrich_attempts(PASS)) == statements.EnrichmentLanded(3)

    assert calls == ["begin", STAMP, DEFER, STAMP, "commit"]
    assert LEDGER.written == 3


@pytest.mark.parametrize(
    ("fail_at", "first_transaction"),
    [
        ({2}, ["begin", STAMP, "execute raised", "rollback"]),
        ({3}, ["begin", STAMP, DEFER, "execute raised", "rollback"]),
    ],
    ids=["a-middle-write", "the-last-write"],
)
def test_a_mid_pass_failure_rolls_back_the_whole_pass_and_tries_it_once_more(
    enabled_log, monkeypatch, fail_at, first_transaction
):
    """
    A pass that half-lands leaves rows stamped whose siblings' findings were
    lost, and trap 4 makes a stamp permanent. So a failure at a write rolls
    back the writes before it. The pass is then tried once more, each write in
    a savepoint, and here the failure does not recur: the whole pass commits,
    nothing set aside. **Nothing was lost, so the ledger counts no failure**
    (#436's review round 3, C9): the first transaction's failure is a warning.
    Counted, a pass the retry committed whole read *failed* in the exit report
    and failed the standalone command.

    **The last write's execute is a failure before the commit** (#465's
    review round 1, G2), so it is retried like any other. #465 retries nothing
    once every write has executed, and the one write whose failure sits
    beside that line is the last: a flag set between its build and its
    execute stayed green until this case, while it would call a ``\\u0000``
    row that sorts last a commit failure and lose its pass on every run.
    """
    calls = transaction(enabled_log, monkeypatch, fail_at=fail_at)

    assert resolve(enabled_log.enrich_attempts(PASS)) == statements.EnrichmentLanded(3)

    assert calls == [
        *first_transaction,
        "begin",
        "savepoint", STAMP, "release",
        "savepoint", DEFER, "release",
        "savepoint", STAMP, "release",
        "commit",
    ]
    assert (LEDGER.attempted, LEDGER.written, LEDGER.failed) == (3, 3, 0)


def test_a_pass_whose_commit_fails_is_not_tried_again_and_is_one_failure(
    enabled_log, monkeypatch
):
    """
    #465: a commit can fail at the client after the server applied it — the
    acknowledgement lost on the wire. Retried, the pass ran every write again:
    a stamp matches nothing (``statements._unstamped``), but a deferral
    increments ``enrich_attempts`` a second time, so a row looked at once read
    2, a record that cannot be rebuilt (#23). So a failure **after every write
    executed** is not retried: one ``begin``, the deferral run once, and the
    pass reported lost — ``EnrichmentLanded(0)``, which the sweep reads as
    *stop*.

    **The trade, taken on purpose.** The commit here applied, so the pass did
    land, and the ledger still says one failure and nothing written. Nobody can
    confirm a commit whose acknowledgement never arrived, and nothing in the
    call log may read clean on an outcome it does not know; had the commit
    truly failed, nothing was stamped, and its rows are left pending for a
    later sweep, unless an overlapping one stamped them first (#463).

    **The other half of the trade** (#511). A ``COMMIT`` the server itself
    refused gets the same answer: *may have landed*, one failure, no retry,
    the pass stopped and its rows pending, even where the refusal proves that
    nothing applied and a retry would have been safe. No test drives it apart,
    because nothing tells it apart: routing on SQLSTATE was not taken. The
    case is practically unreachable here (default isolation level, no deferred
    constraints; read from the code, not measured), nothing under ``src/``
    classifies an exception by SQLSTATE, and an error that carries one can
    still leave the outcome unknown (class 08, or ``57P01`` in answer to the
    ``COMMIT``; reasoned, **not measured**).
    """
    calls = transaction(enabled_log, monkeypatch, commit_fails_at={1})

    assert resolve(enabled_log.enrich_attempts(PASS)) == statements.EnrichmentLanded(0)

    assert calls == ["begin", STAMP, DEFER, STAMP, "commit", "commit raised"]
    assert calls.count(DEFER) == 1
    assert calls.count("begin") == 1
    assert (LEDGER.attempted, LEDGER.written, LEDGER.failed) == (1, 0, 1)
    assert LEDGER.failures == {"OSError": 1}


def test_a_commit_that_failed_is_said_to_be_unconfirmed_and_not_tried_again(
    enabled_log, monkeypatch, caplog
):
    """
    #465: the retry's warning promises a second transaction, and a failed
    commit gets none, so that line is not said. Its own line is, because the
    ledger's cannot tell a reader the pass may have landed; both by the
    exception's type only (#436's review round 4, C10). The ledger's line is
    pinned whole, its target included: ``enabled_log`` fixes ``DB_URL`` to
    ``FAKE_URL``, so the target is a literal too, and a line that quoted the
    URL's password between a pinned prefix and suffix would pass (#465's
    review round 1, G1).
    """
    transaction(enabled_log, monkeypatch, commit_fails_at={1})

    with caplog.at_level(logging.WARNING):
        resolve(enabled_log.enrich_attempts(PASS))

    said = [r.getMessage() for r in caplog.records if r.name == "ai_common.call_log.repos.call_log"]
    assert said == [
        "Enrichment sweep: a pass's commit failed (OSError); it may have landed, "
        "and it is counted as failed and not tried again."
    ]
    counted = [r.getMessage() for r in caplog.records if r.name == "ai_common.call_log.repos.ledger"]
    assert counted == [
        "Call log write failed (enrichment sweep) at "
        "aws-0-eu-central-2.pooler.supabase.com:5432/postgres"
        " — OSError: message withheld: it may quote a bound value. "
        "Further failures of this kind are counted, not logged."
    ]


@pytest.mark.parametrize(
    ("failing", "writes", "written", "unconfirmed"),
    [
        ({"commit_fails_at": {1}}, PASS, 0, True),
        ({"fail_at": {1, 2, 3}}, PASS, 0, False),
        ({"fail_at": {2}, "commit_fails_at": {2}}, PASS, 0, False),
        ({}, PASS, 3, False),
        ({"fail_at": {2}}, PASS, 3, False),
        ({}, [], 0, False),
    ],
    ids=[
        "a-failed-commit", "a-refused-deferral", "a-failed-retry-commit",
        "committed", "committed-on-the-retry", "nothing-to-write",
    ],
)
def test_only_a_failed_first_commit_marks_the_pass_unconfirmed(
    enabled_log, monkeypatch, failing, writes, written, unconfirmed
):
    """
    #511: a failed first commit and a lost retry both report nothing written,
    and until then nothing in the answer told them apart, so the sweep's
    ``Stopped:`` line could not either. Every other answer is here too, because
    the mark must be absent from each: it is left out of
    ``EnrichmentLanded``'s equality, so it is read by name, and
    ``== EnrichmentLanded(3)`` passes with it either way.
    """
    transaction(enabled_log, monkeypatch, **failing)

    landed = resolve(enabled_log.enrich_attempts(writes))

    assert (landed.written, landed.unconfirmed) == (written, unconfirmed)


def test_a_pass_on_a_log_that_is_off_is_not_marked_unconfirmed(enabled_log, monkeypatch):
    calls = transaction(enabled_log, monkeypatch)
    monkeypatch.setattr(engine_module, "_under_pytest", lambda: True)

    landed = resolve(enabled_log.enrich_attempts(PASS))

    assert (landed.written, landed.unconfirmed, calls) == (0, False, [])


def test_a_retry_whose_commit_fails_is_one_failure_and_is_not_said_to_be_unconfirmed(
    enabled_log, monkeypatch, caplog
):
    """
    #511: the retry's own commit loses its acknowledgement. It is counted once,
    as a lost pass, with no third try, and gets neither the line nor the mark
    that say *it may have landed*. The count was driven already
    (``test_the_same_failures_that_are_not_interrupts_still_return``); the
    line was not, and rev-agent-465 measured a retry that said it surviving
    the suite, at PR #510's ``636d9d1``. It may have landed all the same:
    ``_commit_failed`` records that.
    """
    calls = transaction(enabled_log, monkeypatch, fail_at={2}, commit_fails_at={2})

    with caplog.at_level(logging.WARNING):
        landed = resolve(enabled_log.enrich_attempts(PASS))

    assert calls == [
        "begin", STAMP, "execute raised", "rollback",
        "begin",
        "savepoint", STAMP, "release",
        "savepoint", DEFER, "release",
        "savepoint", STAMP, "release",
        "commit", "commit raised",
    ]
    assert landed == statements.EnrichmentLanded(0)
    assert landed.unconfirmed is False
    assert (LEDGER.attempted, LEDGER.written, LEDGER.failed) == (1, 0, 1)
    assert sweep_lines(caplog) == [
        "Enrichment sweep: a pass's transaction failed (OSError); trying it once "
        "more, a savepoint per write."
    ]


def test_a_first_transaction_that_failed_is_said(enabled_log, monkeypatch, caplog):
    """
    Not counted, and not silent either — and by its type only (#436's review
    round 4, C10): a driver's message may quote a bound value even after
    ``redact``, in its main line; a sweep write's binds the whole generation
    record, and this line is logged every pass.
    """
    transaction(enabled_log, monkeypatch, fail_at={2})

    with caplog.at_level(logging.WARNING, logger="ai_common.call_log.repos.call_log"):
        resolve(enabled_log.enrich_attempts(PASS))

    assert caplog.messages == [
        "Enrichment sweep: a pass's transaction failed (OSError); trying it once "
        "more, a savepoint per write."
    ]


def test_a_row_whose_write_the_database_refuses_is_set_aside_as_a_deferral(
    enabled_log, monkeypatch
):
    """
    #436's review round 2, F4: one row the database cannot take — a record
    holding ``\\u0000`` is the known shape — used to roll back every pass it
    was in, for good, since it stayed pending and oldest. Now its write is
    rolled back to its savepoint and replaced by a deferral, which binds only
    the row's id, and the rest of the pass commits in the same transaction.
    """
    calls = transaction(enabled_log, monkeypatch, fail_at={1, 2})

    assert resolve(enabled_log.enrich_attempts(PASS)) == statements.EnrichmentLanded(
        3, frozenset({ATTEMPT_ID})
    )

    assert calls == [
        "begin", "execute raised", "rollback",
        "begin",
        "savepoint", "execute raised", "rollback to savepoint",
        "savepoint", DEFER, "release",
        "savepoint", DEFER, "release",
        "savepoint", STAMP, "release",
        "commit",
    ]
    # The set-aside row is two statements, its refused stamp and the deferral
    # that replaced it, so ``written + failed == attempted`` holds: the
    # refusal is counted once, after the pass committed.
    assert (LEDGER.attempted, LEDGER.written, LEDGER.failed) == (4, 3, 1)
    assert LEDGER.failures == {"OSError": 1}


@pytest.mark.parametrize(
    "fail_at",
    [{1, 2, 3}, {2, 4}],
    ids=["the-deferral-in-place-of-a-stamp", "a-deferral-of-the-pass"],
)
def test_a_refused_deferral_is_the_database_and_loses_the_pass(
    enabled_log, monkeypatch, fail_at
):
    """
    A deferral binds nothing but the row's id, so when the database refuses
    one the fault is not the row's — a dropped connection, a database down —
    and nothing is set aside: the second transaction rolls back too and the
    pass reports 0, which the sweep reads as *stop, run it again*.
    """
    calls = transaction(enabled_log, monkeypatch, fail_at=fail_at)

    assert resolve(enabled_log.enrich_attempts(PASS)) == statements.EnrichmentLanded(0)

    assert calls[-1] == "rollback"
    assert "commit" not in calls
    # One failure, the lost pass: a set-aside refusal is counted only once its
    # pass commits, and the first transaction's failure is not counted at all.
    assert (LEDGER.written, LEDGER.failed) == (0, 1)


def test_a_malformed_write_costs_its_row_and_not_the_pass(enabled_log, monkeypatch):
    """
    The builders raise on a misstated outcome, inside the transaction, so it is
    counted; on the second try it is rolled back to its savepoint and set aside
    like any refused write — the row deferred, the rest committed.
    """
    calls = transaction(enabled_log, monkeypatch)
    bad = statements.EnrichmentWrite(ATTEMPT_ID, EnrichmentOutcome.FOUND)

    assert resolve(enabled_log.enrich_attempts([PASS[1], bad])) == statements.EnrichmentLanded(
        2, frozenset({ATTEMPT_ID})
    )

    assert calls == [
        "begin", DEFER, "rollback",
        "begin",
        "savepoint", DEFER, "release",
        "savepoint", "rollback to savepoint",
        "savepoint", DEFER, "release",
        "commit",
    ]
    assert LEDGER.failures == {"ValueError": 1}


# --------------------------------------------------------------------------
# The ledger
# --------------------------------------------------------------------------


def test_a_snapshot_counts_nothing_further_and_since_is_the_difference():
    """
    The seam's split of the run's writes from the exit sweep's (#436's review
    round 5, C9): a snapshot is a copy, and ``since`` what came after it,
    failure kinds included and only those that grew.
    """
    LEDGER.record_written()
    LEDGER.record_failed(OSError("x"), what="t", where="t")
    before = LEDGER.snapshot()
    for _ in range(4):
        LEDGER.record_written()
    LEDGER.record_failed(ValueError("y"), what="t", where="t")

    assert (before.attempted, before.written, before.failed, before.failures) == (
        2, 1, 1, {"OSError": 1}
    )
    after = LEDGER.since(before)
    assert (after.attempted, after.written, after.failed, after.failures) == (
        5, 4, 1, {"ValueError": 1}
    )
    assert after.report("Call log, the exit sweep") == (
        "Call log, the exit sweep: 4 of 5 writes landed; 1 failed (1× ValueError)."
    )


def test_repeated_failures_of_one_kind_are_logged_once(caplog):
    """
    An unreachable database fails every write in the run. 150 identical warnings
    would bury the findings the run exists to produce; the total is the number
    that matters, and it is in the report.
    """
    ledger = WriteLedger()
    with caplog.at_level(logging.WARNING):
        for _ in range(5):
            ledger.record_failed(OSError("refused"), what="call", where="host:5432/db")

    assert caplog.text.count("Call log write failed") == 1
    assert "5× OSError" in ledger.report()


def test_a_withheld_message_says_the_type_and_not_the_parameters(caplog):
    """
    #436's review round 6, C10: a sweep write binds a whole generation record,
    and the driver's message may quote a bound value even after ``redact``,
    in its main line, which it keeps. The kind is still counted and said; the
    message is not, and the reason it gives is that one.
    """
    ledger = WriteLedger()
    leak = ValueError("[parameters: {'generation_record': {'workspace_id': 'ws-1'}}]")
    with caplog.at_level(logging.WARNING):
        ledger.record_failed(leak, what="enrichment sweep", where="host:5432/db",
                             withhold_message=True)

    assert caplog.messages == [
        "Call log write failed (enrichment sweep) at host:5432/db — ValueError: message "
        "withheld: it may quote a bound value. Further failures of this kind are "
        "counted, not logged."
    ]
    assert ledger.failures == {"ValueError": 1}


def test_a_failure_whose_message_cannot_be_rendered_is_still_said_and_never_raises(caplog):
    """
    #493: the warning redacts the message itself, unguarded, so an exception
    whose ``__str__`` raises came out of the repository's failure path, against
    "Nothing in the call log raises". The guard is ``redact``'s, not this one's.
    """

    class Unprintable(RuntimeError):
        def __str__(self):
            raise ValueError("str broke")

    with caplog.at_level(logging.WARNING):
        ledger_module._say_failed(
            "write", Unprintable(), "Unprintable", True, "llm_call", "host:5432/db",
            withhold_message=False,
        )

    assert caplog.messages == [
        "Call log write failed (llm_call) at host:5432/db — Unprintable: "
        "<message withheld: it could not be rendered as text>. Further failures "
        "of this kind are counted, not logged."
    ]


@pytest.mark.parametrize("fail_at", [{1, 2}, {1, 2, 3}], ids=["set-aside", "pass-lost"])
def test_a_sweep_writes_failure_never_logs_its_parameters(
    enabled_log, monkeypatch, caplog, fail_at
):
    """Both ledger sites of a sweep pass: a set-aside refusal, and a lost retry."""
    transaction(enabled_log, monkeypatch, fail_at=fail_at)

    with caplog.at_level(logging.DEBUG):
        resolve(enabled_log.enrich_attempts(PASS))

    assert "server closed the connection" not in caplog.text
    assert "message withheld: it may quote a bound value" in caplog.text


def test_a_second_kind_of_failure_is_logged_too(caplog):
    ledger = WriteLedger()
    with caplog.at_level(logging.WARNING):
        ledger.record_failed(OSError("refused"), what="call", where="host:5432/db")
        ledger.record_failed(ValueError("bad id"), what="call", where="host:5432/db")

    assert caplog.text.count("Call log write failed") == 2


def test_a_run_that_wrote_nothing_does_not_report_success():
    """"0 of 0 writes landed" reads as success to someone skimming."""
    assert WriteLedger().report() == "Call log: nothing was written (no writes were attempted)."


def test_the_report_counts_what_landed():
    ledger = WriteLedger()
    for _ in range(3):
        ledger.record_written()

    assert ledger.report() == "Call log: 3 of 3 writes landed."


def test_resetting_the_ledger_keeps_the_same_object():
    """
    Rebinding the module global would leave every `from ledger import LEDGER`
    counting into the old object while the report read the new one — a run
    reporting zero writes having made hundreds.
    """
    before = LEDGER
    LEDGER.record_written()
    reset_ledger()

    assert LEDGER is before
    assert LEDGER.written == 0


# --------------------------------------------------------------------------
# The ledger's reads (#440): counted apart from the writes
# --------------------------------------------------------------------------


def test_a_read_that_ran_is_counted_as_a_read_and_never_as_a_write():
    ledger = WriteLedger()
    ledger.record_read()

    assert (ledger.reads_attempted, ledger.reads_ran, ledger.reads_failed) == (1, 1, 0)
    assert (ledger.attempted, ledger.written, ledger.failed, ledger.failures) == (0, 0, 0, {})


def test_a_failed_read_is_counted_as_a_read_and_never_as_a_write():
    """
    #440: a failed read was booked through ``record_failed``, so a process that
    only read reported "0 of 1 writes landed; 1 failed" — a write lost that was
    never attempted.
    """
    ledger = WriteLedger()
    ledger.record_read_failed(OSError("refused"), what="identity floor", where="host:5432/db")

    assert (ledger.reads_attempted, ledger.reads_ran, ledger.reads_failed) == (1, 0, 1)
    assert ledger.read_failures == {"OSError": 1}
    assert (ledger.attempted, ledger.written, ledger.failed, ledger.failures) == (0, 0, 0, {})


def test_a_failed_write_never_moves_the_read_counts():
    ledger = WriteLedger()
    ledger.record_failed(OSError("refused"), what="call", where="host:5432/db")

    assert (ledger.reads_attempted, ledger.reads_ran, ledger.reads_failed) == (0, 0, 0)
    assert ledger.read_failures == {}


def test_every_failed_read_is_a_warning_that_says_read(caplog):
    """
    #546: not once per kind, as writes are. One type covers unlike causes, so
    each failure says its own message.
    """
    ledger = WriteLedger()
    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.repos.ledger"):
        for _ in range(3):
            ledger.record_read_failed(
                OSError("refused"), what="identity floor", where="host:5432/db"
            )

    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.WARNING,
         "Call log read failed (identity floor) at host:5432/db — OSError: refused."),
    ] * 3


def test_a_read_failure_kind_is_said_even_after_a_write_failed_of_that_kind(caplog):
    """A write's first-of-kind rule says nothing of a read, which is warned of regardless."""
    ledger = WriteLedger()
    with caplog.at_level(logging.WARNING):
        ledger.record_failed(OSError("refused"), what="call", where="host:5432/db")
        ledger.record_read_failed(OSError("refused"), what="identity floor", where="host:5432/db")

    assert caplog.messages == [
        "Call log write failed (call) at host:5432/db — OSError: refused. "
        "Further failures of this kind are counted, not logged.",
        "Call log read failed (identity floor) at host:5432/db — OSError: refused.",
    ]


def test_a_later_write_failure_of_a_kind_is_a_debug_line_with_the_type_only(caplog):
    """
    The writes' rule is unchanged by #546: after the first, the type and
    nothing else, below warning.
    """
    ledger = WriteLedger()
    ledger.record_failed(OSError("refused"), what="call", where="host:5432/db")
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.repos.ledger"):
        ledger.record_failed(OSError("unreachable"), what="attempt", where="host:5432/db")

    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.DEBUG, "Call log write failed (attempt): OSError")
    ]


def test_a_failed_read_does_not_use_up_a_writes_first_warning_of_that_kind(caplog):
    ledger = WriteLedger()
    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.repos.ledger"):
        ledger.record_read_failed(OSError("refused"), what="identity floor", where="host:5432/db")
        ledger.record_failed(OSError("unreachable"), what="call", where="host:5432/db")

    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.WARNING,
         "Call log read failed (identity floor) at host:5432/db — OSError: refused."),
        (logging.WARNING,
         "Call log write failed (call) at host:5432/db — OSError: unreachable. "
         "Further failures of this kind are counted, not logged."),
    ]


def test_a_later_read_failures_message_is_redacted(monkeypatch, caplog):
    """
    Until #546 a later failure's message was never logged, so ``redact`` was
    not on this path. ``DB_URL`` is ``FAKE_URL``, whose password the second
    message quotes, with a detail line after its main one.
    """
    monkeypatch.setattr(
        engine_module, "registered", lambda: SimpleNamespace(project="a-project", db_url=lambda: FAKE_URL)
    )
    ledger = WriteLedger()
    leak = ValueError(
        "password authentication failed for hunter2\n"
        "DETAIL:  Key (workspace_id)=(ws-1) already exists."
    )
    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.repos.ledger"):
        ledger.record_read_failed(ValueError("bad row"), what="identity floor", where="host:5432/db")
        ledger.record_read_failed(leak, what="identity floor", where="host:5432/db")

    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.WARNING,
         "Call log read failed (identity floor) at host:5432/db — ValueError: bad row."),
        (logging.WARNING,
         "Call log read failed (identity floor) at host:5432/db — ValueError: password "
         "authentication failed for ***\n[text after the main line withheld (#464)]."),
    ]


def test_the_report_of_reads_only_says_no_write_was_attempted():
    ledger = WriteLedger()
    for _ in range(6):
        ledger.record_read()
    ledger.record_read_failed(OSError("refused"), what="t", where="t")

    assert ledger.report() == (
        "Call log: no writes were attempted; 6 of 7 reads ran; 1 failed (1× OSError)."
    )


def test_the_report_of_reads_only_with_no_failure():
    ledger = WriteLedger()
    for _ in range(2):
        ledger.record_read()

    assert ledger.report() == "Call log: no writes were attempted; 2 of 2 reads ran."


def test_the_report_lists_each_kinds_failures_under_that_kind():
    ledger = WriteLedger()
    for _ in range(3):
        ledger.record_written()
    ledger.record_failed(ValueError("bad id"), what="t", where="t")
    for _ in range(4):
        ledger.record_read()
    for _ in range(2):
        ledger.record_read_failed(OSError("refused"), what="t", where="t")

    assert ledger.report() == (
        "Call log: 3 of 4 writes landed; 1 failed (1× ValueError); "
        "4 of 6 reads ran; 2 failed (2× OSError)."
    )


def test_the_report_of_writes_and_reads_that_all_succeeded():
    ledger = WriteLedger()
    ledger.record_written()
    ledger.record_read()

    assert ledger.report() == "Call log: 1 of 1 writes landed; 1 of 1 reads ran."


def test_the_report_of_writes_only_is_unchanged_with_a_failure():
    ledger = WriteLedger()
    ledger.record_written()
    ledger.record_failed(OSError("refused"), what="t", where="t")

    assert ledger.report() == "Call log: 1 of 2 writes landed; 1 failed (1× OSError)."


def test_resetting_the_ledger_zeroes_the_reads_in_the_same_object():
    before = LEDGER
    LEDGER.record_read()
    LEDGER.record_read_failed(OSError("x"), what="t", where="t")
    reset_ledger()

    assert LEDGER is before
    assert (LEDGER.reads_attempted, LEDGER.reads_ran, LEDGER.reads_failed) == (0, 0, 0)
    assert LEDGER.read_failures == {}
    assert LEDGER.report() == "Call log: nothing was written (no writes were attempted)."


def test_a_snapshot_and_since_carry_the_reads():
    """
    Every count is non-zero before the snapshot, so ``since`` gives these
    literals only by subtracting (#478's review round 1, F1): a failure of the
    run's own must not reach the exit sweep's line. ``OSError`` grows from one
    to two, so its count is a difference and not the total; ``TimeoutError``
    does not grow, so it is left out rather than said as ``0×``. A write failed
    before the snapshot too, so the write side is zero only by subtracting.
    """
    LEDGER.record_failed(OSError("x"), what="t", where="t")
    LEDGER.record_read()
    LEDGER.record_read_failed(OSError("x"), what="t", where="t")
    LEDGER.record_read_failed(TimeoutError("x"), what="t", where="t")
    before = LEDGER.snapshot()
    LEDGER.record_read()
    LEDGER.record_read_failed(OSError("x"), what="t", where="t")

    assert (before.reads_attempted, before.reads_ran, before.reads_failed) == (3, 1, 2)
    assert before.read_failures == {"OSError": 1, "TimeoutError": 1}
    after = LEDGER.since(before)
    assert (after.reads_attempted, after.reads_ran, after.reads_failed) == (2, 1, 1)
    assert after.read_failures == {"OSError": 1}
    assert (after.attempted, after.written, after.failed, after.failures) == (0, 0, 0, {})
    assert after.report("Call log, the exit sweep") == (
        "Call log, the exit sweep: no writes were attempted; 1 of 2 reads ran; "
        "1 failed (1× OSError)."
    )


def test_the_working_set_reads_book_as_reads_when_they_run(enabled_log, recorded_connection):
    resolve(enabled_log.pending_enrichment("openrouter", limit=10))
    resolve(enabled_log.newest_pending("openrouter"))

    assert (LEDGER.reads_attempted, LEDGER.reads_ran, LEDGER.reads_failed) == (2, 2, 0)
    assert (LEDGER.attempted, LEDGER.written, LEDGER.failed) == (0, 0, 0)


def test_the_working_set_reads_book_as_reads_when_they_fail(enabled_log, monkeypatch, caplog):
    unreachable(monkeypatch)
    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.repos.ledger"):
        assert resolve(enabled_log.pending_enrichment("openrouter", limit=10)) == []
        assert resolve(enabled_log.newest_pending("openrouter")) is None

    assert (LEDGER.reads_attempted, LEDGER.reads_ran, LEDGER.reads_failed) == (2, 0, 2)
    assert (LEDGER.attempted, LEDGER.written, LEDGER.failed) == (0, 0, 0)
    # Said in full (#478's review round 1, F2's sweep), so that neither read
    # could be given another name. The second read's OSError is the first's
    # kind, and is warned of all the same (#546). At debug, so that a line
    # said there as well would show.
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.WARNING,
         "Call log read failed (pending enrichment) at "
         "aws-0-eu-central-2.pooler.supabase.com:5432/postgres — OSError: connection refused."),
        (logging.WARNING,
         "Call log read failed (newest pending) at "
         "aws-0-eu-central-2.pooler.supabase.com:5432/postgres — OSError: connection refused."),
    ]


@pytest.mark.parametrize("flavour", [SyncCallLog, AsyncCallLog], ids=["sync", "async"])
def test_a_working_set_read_under_pytest_books_nothing(flavour):
    assert resolve(flavour().pending_enrichment("openrouter", limit=10)) == []
    assert resolve(flavour().newest_pending("openrouter")) is None
    assert (LEDGER.reads_attempted, LEDGER.attempted) == (0, 0)


# --------------------------------------------------------------------------
# Interrupts (#526): a BaseException is counted once, and propagates
# --------------------------------------------------------------------------


def an_interrupt(enabled_log) -> BaseException:
    """What interrupts each path: a cancellation the judge's, a Ctrl-C the product's."""
    if isinstance(enabled_log, AsyncCallLog):
        return asyncio.CancelledError()
    return KeyboardInterrupt()


def interrupt_name(enabled_log) -> str:
    """The class name the ledger files :func:`an_interrupt` under, as a literal."""
    return "CancelledError" if isinstance(enabled_log, AsyncCallLog) else "KeyboardInterrupt"


def raised_by(call):
    """
    What ``call`` raises, or ``None``. Caught inside the loop, because
    ``asyncio.run`` turns a cancelled main task and a Ctrl-C into exceptions of
    its own making, and these tests assert that it is **the same object**.
    """
    async def main():
        try:
            result = call()
            if inspect.isawaitable(result):
                await result
        except BaseException as exc:  # noqa: BLE001 — the test's own question
            return exc
        return None

    return asyncio.run(main())


def executing_raises(enabled_log, monkeypatch, exc) -> None:
    """A connection that opens, and whose ``execute`` raises ``exc``."""
    if isinstance(enabled_log, AsyncCallLog):
        class Connection(_FakeAsyncConnection):
            async def execute(self, statement):
                raise exc
    else:
        class Connection(_FakeConnection):
            def execute(self, statement):
                raise exc

    engine = SimpleNamespace(connect=lambda: Connection([]))
    monkeypatch.setattr(engine_module, "get_sync_engine", lambda: engine)
    monkeypatch.setattr(engine_module, "get_async_engine", lambda: engine)


def two_statements() -> list:
    """What a caller's ``build`` returns, told apart by their literals."""
    return [select(literal(1)), select(literal(2))]


READS = {
    "pending enrichment": lambda log: log.pending_enrichment("openrouter", limit=10),
    "newest pending": lambda log: log.newest_pending("openrouter"),
    # What a caller brings, the analysis among them (#587).
    "a caller's read": lambda log: log.read(two_statements, lambda *rows: rows, what="a caller's read"),
}
READ_REPORTS = {
    "CancelledError": "Call log: no writes were attempted; 0 of 1 reads ran; 1 failed (1× CancelledError).",
    "KeyboardInterrupt": "Call log: no writes were attempted; 0 of 1 reads ran; 1 failed (1× KeyboardInterrupt).",
}


@pytest.mark.parametrize("read", READS)
def test_an_interrupted_read_is_one_failed_read_and_propagates(
    enabled_log, monkeypatch, caplog, read
):
    """
    Until #526 it escaped the ``except Exception`` with nothing counted, and
    the report said nothing had been attempted. The warning names the read, so
    that which one was cut short is said and not only that one was.
    """
    interrupt = an_interrupt(enabled_log)
    executing_raises(enabled_log, monkeypatch, interrupt)
    name = interrupt_name(enabled_log)

    with caplog.at_level(logging.WARNING):
        assert raised_by(lambda: READS[read](enabled_log)) is interrupt

    assert LEDGER.read_failures == {name: 1}
    assert LEDGER.failures == {}
    assert LEDGER.report() == READ_REPORTS[name]
    assert [r.getMessage() for r in caplog.records if r.name.startswith("ai_common.")] == [
        f"Call log read failed ({read}) at "
        f"aws-0-eu-central-2.pooler.supabase.com:5432/postgres — {name}: ."
    ]


@pytest.mark.parametrize("read", READS)
def test_two_interrupted_reads_of_one_type_are_each_warned_of_and_counted_once(
    enabled_log, monkeypatch, caplog, read
):
    """
    #546 takes the interrupted read with the rest: #526 counts it as one failed
    read, so the second of a type is as loud as the first.
    """
    interrupt = an_interrupt(enabled_log)
    executing_raises(enabled_log, monkeypatch, interrupt)
    name = interrupt_name(enabled_log)

    with caplog.at_level(logging.DEBUG, logger="ai_common.call_log.repos.ledger"):
        assert raised_by(lambda: READS[read](enabled_log)) is interrupt
        assert raised_by(lambda: READS[read](enabled_log)) is interrupt

    line = (
        f"Call log read failed ({read}) at "
        f"aws-0-eu-central-2.pooler.supabase.com:5432/postgres — {name}: ."
    )
    assert [
        (r.levelno, r.getMessage()) for r in caplog.records if r.name == "ai_common.call_log.repos.ledger"
    ] == [(logging.WARNING, line), (logging.WARNING, line)]
    assert (LEDGER.reads_attempted, LEDGER.reads_ran, LEDGER.reads_failed) == (2, 0, 2)
    assert LEDGER.read_failures == {name: 2}


def test_an_interrupt_during_the_shaping_costs_the_read_too(
    enabled_log, recorded_connection
):
    """The queries ran; the read did not, because it returned nothing."""
    interrupt = an_interrupt(enabled_log)

    def shape(*rows):
        raise interrupt

    assert raised_by(lambda: enabled_log.read(two_statements, shape, what="a read")) is interrupt
    assert "execute" in recorded_connection
    assert (LEDGER.reads_attempted, LEDGER.reads_ran, LEDGER.reads_failed) == (1, 0, 1)


# --- `read`, the one method the log offers for reading it (#587) ----------
# Its promises are the log's, so they are held here and not only through the
# analysis that calls it: the analysis stays when the log moves.


class _Answering(_FakeConnection):
    """Answers the nth ``execute`` with n rows, and records the statements."""

    def __init__(self, calls: list):
        super().__init__(calls)
        self.asked: list = []

    def execute(self, statement):
        self.calls.append("execute")
        self.asked.append(statement)
        n = len(self.asked)
        return SimpleNamespace(all=lambda: [[n, row] for row in range(n)])


class _AsyncAnswering(_Answering, _FakeAsyncConnection):
    async def execute(self, statement):
        return _Answering.execute(self, statement)


@pytest.fixture
def answering_connection(enabled_log, monkeypatch):
    is_async = isinstance(enabled_log, AsyncCallLog)
    connection = (_AsyncAnswering if is_async else _Answering)([])
    monkeypatch.setattr(
        engine_module,
        "get_async_engine" if is_async else "get_sync_engine",
        lambda: SimpleNamespace(connect=lambda: connection),
    )
    return connection


def test_a_read_runs_its_statements_in_order_in_one_snapshot_and_shapes_their_rows(
    enabled_log, answering_connection
):
    """Tuples, whatever row type the driver answers with, one row set per statement."""
    first, second = two_statements()

    shaped = resolve(enabled_log.read(
        lambda: [first, second], lambda one, two: {"one": one, "two": two}, what="a read"
    ))

    assert shaped == {"one": [(1, 0)], "two": [(2, 0), (2, 1)]}
    assert [id(s) for s in answering_connection.asked] == [id(first), id(second)]
    assert answering_connection.calls == [
        {"isolation_level": "REPEATABLE READ"}, "execute", "execute"
    ]
    assert (LEDGER.reads_attempted, LEDGER.reads_ran, LEDGER.reads_failed) == (1, 1, 0)
    assert (LEDGER.attempted, LEDGER.failures) == (0, {})


@pytest.mark.parametrize("broken", ["build", "shape"])
def test_a_read_whose_caller_brings_a_bug_costs_the_read_and_is_named(
    enabled_log, answering_connection, caplog, broken
):
    def bug(*_):
        raise ValueError("the caller's bug")

    build, shape = (bug, tuple) if broken == "build" else (two_statements, bug)

    with caplog.at_level(logging.WARNING):
        assert resolve(enabled_log.read(build, shape, what="the named read")) is None

    assert [r.getMessage() for r in caplog.records] == [
        "Call log read failed (the named read) at "
        "aws-0-eu-central-2.pooler.supabase.com:5432/postgres — ValueError: the caller's bug."
    ]
    assert (LEDGER.reads_attempted, LEDGER.reads_ran, LEDGER.reads_failed) == (1, 0, 1)


@pytest.mark.parametrize("flavour", [SyncCallLog, AsyncCallLog], ids=["sync", "async"])
def test_a_read_on_a_disabled_log_is_none_builds_nothing_and_books_nothing(flavour):
    """The unforced gate. ``None``, so that it cannot pass for an empty answer."""
    built = []

    assert resolve(flavour().read(lambda: built.append(1), tuple, what="a read")) is None

    assert built == []
    assert (LEDGER.reads_attempted, LEDGER.attempted) == (0, 0)


@pytest.mark.parametrize(("options", "on_the_loop"), [({}, True), ({"off_loop": True}, False)])
@pytest.mark.parametrize("enabled_log", [AsyncCallLog], ids=["async"], indirect=True)
def test_the_async_read_shapes_off_the_event_loop_only_when_asked(
    enabled_log, answering_connection, options, on_the_loop
):
    """#443: a shaping that blocks would make concurrent model calls take turns."""
    async def main():
        shaped_in = await enabled_log.read(
            two_statements, lambda *_: threading.get_ident(), what="a read", **options
        )
        return shaped_in == threading.get_ident()

    assert asyncio.run(main()) is on_the_loop


def test_a_deadline_over_a_read_is_still_a_timeout_error_above_it(monkeypatch):
    """
    The cancellation is a real one here, an outer ``asyncio.timeout``'s, and it
    comes back out as ``TimeoutError`` only if the read re-raised it as it
    arrived. The read it cost is counted under what reached it.
    """
    monkeypatch.setattr(
        engine_module, "registered", lambda: SimpleNamespace(project="a-project", db_url=lambda: FAKE_URL)
    )
    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)

    class Stalled(_FakeAsyncConnection):
        async def execute(self, statement):
            await asyncio.sleep(30)

    monkeypatch.setattr(
        engine_module, "get_async_engine", lambda: SimpleNamespace(connect=lambda: Stalled([]))
    )

    async def main():
        async with asyncio.timeout(0.01):
            await AsyncCallLog().newest_pending("openrouter")

    with pytest.raises(TimeoutError):
        asyncio.run(main())
    assert LEDGER.read_failures == {"CancelledError": 1}


def sweep_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "ai_common.call_log.repos.call_log"]


def one_interrupted_write(enabled_log) -> bool:
    """The whole ledger after an interrupted pass: one failed write, nothing written or read."""
    name = interrupt_name(enabled_log)
    return (
        LEDGER.failures == {name: 1}
        and (LEDGER.attempted, LEDGER.written, LEDGER.failed) == (1, 0, 1)
        and (LEDGER.reads_attempted, LEDGER.read_failures) == (0, {})
    )


def test_a_pass_interrupted_at_a_write_is_one_failure_and_is_not_tried_again(
    enabled_log, monkeypatch, caplog
):
    """One ``begin``, and no line promising a retry that will not come."""
    interrupt = an_interrupt(enabled_log)
    calls = transaction(
        enabled_log, monkeypatch, fail_at={1}, raises={("execute", 1): interrupt}
    )

    with caplog.at_level(logging.WARNING):
        assert raised_by(lambda: enabled_log.enrich_attempts(PASS)) is interrupt

    assert calls == ["begin", "execute raised", "rollback"]
    assert one_interrupted_write(enabled_log)
    assert sweep_lines(caplog) == []


def test_a_pass_interrupted_at_its_commit_is_said_to_be_unconfirmed(
    enabled_log, monkeypatch, caplog
):
    """
    #465's case: every write executed, so the server may have applied the
    commit whose wait was cut short. Said, counted once, message withheld.
    """
    interrupt = an_interrupt(enabled_log)
    name = interrupt_name(enabled_log)
    calls = transaction(
        enabled_log, monkeypatch, commit_fails_at={1}, raises={("commit", 1): interrupt}
    )

    with caplog.at_level(logging.WARNING):
        assert raised_by(lambda: enabled_log.enrich_attempts(PASS)) is interrupt

    assert calls == ["begin", STAMP, DEFER, STAMP, "commit", "commit raised"]
    assert one_interrupted_write(enabled_log)
    assert sweep_lines(caplog) == [
        f"Enrichment sweep: a pass's commit failed ({name}); it may have landed, "
        "and it is counted as failed and not tried again."
    ]
    assert [r.getMessage() for r in caplog.records if r.name == "ai_common.call_log.repos.ledger"] == [
        "Call log write failed (enrichment sweep) at "
        "aws-0-eu-central-2.pooler.supabase.com:5432/postgres"
        f" — {name}: message withheld: it may quote a bound value. "
        "Further failures of this kind are counted, not logged."
    ]


@pytest.mark.parametrize(
    ("fail_at", "commit_fails_at", "where", "last"),
    [
        ({1, 2}, (), ("execute", 2), ["savepoint", "execute raised", "rollback to savepoint", "rollback"]),
        ({1, 2, 3}, (), ("execute", 3), ["savepoint", "execute raised", "rollback to savepoint", "rollback"]),
        ({1, 2}, {2}, ("commit", 2), ["release", "commit", "commit raised"]),
    ],
    ids=["a-write", "the-deferral-of-a-refused-write", "the-commit-after-a-refused-write"],
)
def test_a_retry_that_is_interrupted_is_one_failure(
    enabled_log, monkeypatch, caplog, fail_at, commit_fails_at, where, last
):
    """
    The first try fails with an ``OSError``, which is said and not counted, as
    ever; the retry's interrupt is what is counted, once. In a savepoint it is
    not a refused row, so no deferral follows it, and a row refused before it
    is not counted either, since its pass did not commit.
    """
    interrupt = an_interrupt(enabled_log)
    calls = transaction(
        enabled_log, monkeypatch, fail_at=fail_at, commit_fails_at=commit_fails_at,
        raises={where: interrupt},
    )

    with caplog.at_level(logging.WARNING):
        assert raised_by(lambda: enabled_log.enrich_attempts(PASS)) is interrupt

    assert calls[-len(last):] == last
    assert calls.count("begin") == 2
    assert one_interrupted_write(enabled_log)
    assert sweep_lines(caplog) == [
        "Enrichment sweep: a pass's transaction failed (OSError); trying it once "
        "more, a savepoint per write."
    ]


def interrupted_while_saying(monkeypatch, logger, fragment: str, interrupt) -> None:
    """A Ctrl-C that lands in one log write: ``logger``'s warning whose text holds ``fragment``."""
    real = logger.warning

    def warning(message, *args, **kwargs):
        if fragment in message:
            raise interrupt
        real(message, *args, **kwargs)

    monkeypatch.setattr(logger, "warning", warning)


def test_a_ctrl_c_while_the_retry_is_announced_is_one_failure(enabled_log, monkeypatch):
    """
    Between the two transactions, in a log write. It was outside both nets, so
    the pass was counted nowhere (PR #551, round 1). A ``KeyboardInterrupt`` in
    both flavours: no ``await`` is there for a cancellation to arrive at.
    """
    interrupt = KeyboardInterrupt()
    calls = transaction(enabled_log, monkeypatch, fail_at={1})
    interrupted_while_saying(
        monkeypatch, call_log_module.logger, "trying it once more", interrupt
    )

    assert raised_by(lambda: enabled_log.enrich_attempts(PASS)) is interrupt

    assert calls == ["begin", "execute raised", "rollback"]
    assert LEDGER.failures == {"KeyboardInterrupt": 1}
    assert (LEDGER.attempted, LEDGER.written) == (1, 0)


def test_a_ctrl_c_while_a_failed_commit_is_said_leaves_the_failure_counted(
    enabled_log, monkeypatch
):
    """The commit failed on its own, and the Ctrl-C lands in the line before its count."""
    interrupt = KeyboardInterrupt()
    transaction(enabled_log, monkeypatch, commit_fails_at={1})
    interrupted_while_saying(
        monkeypatch, call_log_module.logger, "commit failed", interrupt
    )

    assert raised_by(lambda: enabled_log.enrich_attempts(PASS)) is interrupt

    assert LEDGER.failures == {"OSError": 1}
    assert (LEDGER.attempted, LEDGER.written) == (1, 0)


def test_a_ctrl_c_while_a_refused_row_is_said_leaves_the_landed_writes_counted(
    enabled_log, monkeypatch
):
    """The pass committed: three writes, one of them the refused row's deferral."""
    from ai_common.call_log.repos import ledger as ledger_module

    interrupt = KeyboardInterrupt()
    calls = transaction(enabled_log, monkeypatch, fail_at={1, 2})
    interrupted_while_saying(
        monkeypatch, ledger_module.logger, "Call log %s failed", interrupt
    )

    assert raised_by(lambda: enabled_log.enrich_attempts(PASS)) is interrupt

    assert calls[-1] == "commit"
    assert LEDGER.failures == {"OSError": 1}
    assert (LEDGER.attempted, LEDGER.written) == (4, 3)


def test_the_same_failures_that_are_not_interrupts_still_return(enabled_log, monkeypatch):
    """``OSError`` where the interrupts above were: absorbed, and counted once, as before #526."""
    for read, answer in [("pending enrichment", []), ("newest pending", None), ("a caller's read", None)]:
        reset_ledger()
        executing_raises(enabled_log, monkeypatch, OSError("connection reset"))
        assert resolve(READS[read](enabled_log)) == answer
        assert (LEDGER.read_failures, LEDGER.failures) == ({"OSError": 1}, {})

    for failing in [{"fail_at": {1, 2, 3}}, {"commit_fails_at": {1}}, {"fail_at": {1}, "commit_fails_at": {2}}]:
        reset_ledger()
        transaction(enabled_log, monkeypatch, **failing)
        assert resolve(enabled_log.enrich_attempts(PASS)) == statements.EnrichmentLanded(0)
        assert (LEDGER.failures, LEDGER.read_failures) == ({"OSError": 1}, {})


# Raised through a name, never written in the `raise` line: the frames are
# logged, and `format_tb` prints source lines.
LEDGER_FAULT_MESSAGE = "ledger-fault-probe-526"


@pytest.mark.parametrize(
    ("act", "lost"),
    [
        *[(act, "a read") for act in READS],
        ("a write", "an enrichment sweep pass"),
        ("the commit", "an enrichment sweep pass"),
        ("the retry", "an enrichment sweep pass"),
    ],
)
def test_a_count_that_fails_never_replaces_the_interrupt(
    enabled_log, monkeypatch, caplog, act, lost
):
    """The loss is logged instead, by types and frames and never a message (#488's C6)."""
    interrupt = an_interrupt(enabled_log)
    name = interrupt_name(enabled_log)

    def a_broken_count(self, exc, **kwargs):
        raise OSError(LEDGER_FAULT_MESSAGE)

    monkeypatch.setattr(WriteLedger, "record_failed", a_broken_count)
    monkeypatch.setattr(WriteLedger, "record_read_failed", a_broken_count)
    if act in READS:
        executing_raises(enabled_log, monkeypatch, interrupt)
        call = lambda: READS[act](enabled_log)  # noqa: E731
    else:
        transaction(enabled_log, monkeypatch, **{
            "a write": {"fail_at": {1}, "raises": {("execute", 1): interrupt}},
            "the commit": {"commit_fails_at": {1}, "raises": {("commit", 1): interrupt}},
            "the retry": {"fail_at": {1, 2}, "raises": {("execute", 2): interrupt}},
        }[act])
        call = lambda: enabled_log.enrich_attempts(PASS)  # noqa: E731

    with caplog.at_level(logging.DEBUG):
        assert raised_by(call) is interrupt

    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1
    first, _, frames = errors[0].partition("\n")
    assert first == f"Call log: {lost} was lost ({name}) and could not be counted (OSError), at:"
    assert "in a_broken_count" in frames
    assert LEDGER_FAULT_MESSAGE not in caplog.text


def test_an_interrupted_single_row_write_is_left_to_its_caller_to_count(enabled_log, monkeypatch):
    """
    The split, pinned (Bertan, 2026-12-15): the socket, the recorder (#393) and
    the seam each count the write they were waiting for, so counting it here as
    well would count every interrupted one twice.
    """
    interrupt = an_interrupt(enabled_log)
    executing_raises(enabled_log, monkeypatch, interrupt)

    assert raised_by(lambda: enabled_log.record_attempt(an_attempt())) is interrupt
    assert (LEDGER.attempted, LEDGER.failures) == (0, {})
