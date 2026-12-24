"""
Unit tests for the call log's engines and its ``DB_URL`` gate.

**Nothing here connects to anything.** SQLAlchemy builds an engine lazily — no
socket is opened until a connection is checked out — so the connection
parameters can be asserted against a fabricated URL, hermetically, which is the
only way to test them without writing to the record the log exists to be.

Three things are pinned, and they fail in different ways:

- **The gate** (:func:`is_enabled`). Trap 5. The failure is invisible: a suite
  that writes to the production log leaves fixture rows nobody notices until
  they read the table.
- **Redaction** (:func:`safe_target`, ``redact``). Trap 6. The failure is a
  password in a log line, and it is unrecoverable once it has been written
  somewhere.
- **The connection parameters.** The failure is slow rather than loud — a
  missing statement timeout is invisible until the day a query hangs, and a
  wrong pool size is invisible always.

Every expected value below is written as a **literal**, never derived from the
module under test. ``POOL_SIZE`` is asserted as ``5``, not as
``engine.POOL_SIZE``; the statement timeout as ``"10000"``, not as
``str(STATEMENT_TIMEOUT_SECONDS * 1000)``. A test that computes its expectation
the way the code does passes for any value both agree on, including a wrong
one — three such tests were found by mutation in one week of this project.
"""
import asyncio
import socket
import sys
from types import SimpleNamespace

import asyncpg
import psycopg
import pytest
from asyncpg.exceptions import PostgresError
from sqlalchemy.exc import (
    DataError,
    DBAPIError,
    IntegrityError,
    OperationalError,
    PendingRollbackError,
    ProgrammingError,
    StatementError,
)

from ai_common.call_log import engine as engine_module
from ai_common.call_log.engine import (
    engine_url,
    get_async_engine,
    get_sync_engine,
    is_enabled,
    safe_target,
    warm_up_async,
    warm_up_sync,
)

# A URL with the shape of the real one — Supabase's session pooler on 5432,
# a dotted username, a password that is a recognisable sentinel — and pointing
# nowhere. `hunter2` appears in no other test and is what redaction is checked
# against.
FAKE_URL = "postgresql://postgres.abcdefghijkl:hunter2@aws-0-eu-central-2.pooler.supabase.com:5432/postgres"
FAKE_PASSWORD = "hunter2"


@pytest.fixture(autouse=True)
def _reset_engines():
    """
    Clear the module's cached engines around every test.

    The engines are process-wide singletons by design. Without this a test that
    builds one with the fake URL would hand it to every test that follows, and
    the suite would pass or fail depending on its own ordering.
    """
    engine_module._async_engine = None
    engine_module._sync_engine = None
    yield
    engine_module._async_engine = None
    engine_module._sync_engine = None


@pytest.fixture
def db_url(monkeypatch):
    """Point the module at the fake URL, whatever the machine's .env says."""

    def _set(raw: str = FAKE_URL):
        monkeypatch.setattr(
            engine_module,
            "registered",
            lambda: SimpleNamespace(project="a-project", db_url=lambda: raw),
        )

    return _set


@pytest.fixture
def a_project(monkeypatch):
    """The name a connection is stamped with, whatever another module registered."""
    monkeypatch.setattr(
        engine_module, "registered", lambda: SimpleNamespace(project="clause-and-effect")
    )


# --------------------------------------------------------------------------
# The gate — trap 5
# --------------------------------------------------------------------------


def test_the_log_is_disabled_under_pytest_even_with_a_url_configured(db_url):
    """
    The one that matters. A developer's .env carries a real DB_URL, so the
    empty-string default does not make this suite hermetic on their machine;
    the pytest guard does.
    """
    db_url()
    assert is_enabled() is False


def test_the_gate_is_open_when_a_url_is_set_and_this_is_not_a_test_run(
    db_url, monkeypatch
):
    """
    The guard above must not be the *only* reason the gate is shut, or it would
    hide a broken gate: a `return False` at the top of `is_enabled` would pass
    every other test in this file.
    """
    db_url()
    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)
    assert is_enabled() is True


@pytest.mark.parametrize("raw", ["", "   "])
def test_an_absent_url_shuts_the_gate(db_url, monkeypatch, raw):
    db_url(raw)
    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)
    assert is_enabled() is False


def test_the_pytest_guard_reads_the_imported_module_not_an_environment_variable():
    """
    Pinned because the tempting implementation — `"PYTEST_CURRENT_TEST" in
    os.environ` — is set only *during a test*, so it is absent at import time
    and absent in fixtures at session scope.
    """
    assert "pytest" in sys.modules
    assert engine_module._under_pytest() is True


def test_a_write_helper_declines_when_the_log_is_disabled(db_url):
    """
    `warm_up_sync` must *decline*, not attempt and fail.

    The `False` alone does not say which happened: an ungated version would
    build an engine, fail to reach a host that does not exist, catch that, log
    it and return `False` too. So the assertion is that no engine was ever
    built — the one observable that separates the two. Found by mutation: the
    gate could be removed entirely and a return-value-only test still passed.
    """
    db_url()
    assert warm_up_sync() is False
    assert engine_module._sync_engine is None


def test_the_async_warm_up_declines_on_the_same_terms(db_url):
    """Same assertion on the judge path, which is the one that runs 150 times."""
    db_url()
    assert asyncio.run(warm_up_async()) is False
    assert engine_module._async_engine is None


# --------------------------------------------------------------------------
# Redaction — trap 6
# --------------------------------------------------------------------------


def test_safe_target_names_the_host_and_database_and_not_the_credentials(db_url):
    db_url()
    assert safe_target() == "aws-0-eu-central-2.pooler.supabase.com:5432/postgres"


def test_safe_target_leaks_neither_the_password_nor_the_username(db_url):
    db_url()
    target = safe_target()
    assert FAKE_PASSWORD not in target
    assert "postgres.abcdefghijkl" not in target


def test_safe_target_survives_an_unparseable_url(db_url):
    """
    It is called from exception handlers. One that raises would replace the
    error it was reporting with its own.
    """
    db_url("not a url at all")
    assert safe_target() == "<unparseable DB_URL>"


def test_safe_target_survives_an_absent_url(db_url):
    db_url("")
    assert safe_target() == "<no DB_URL>"


class UnforeseenError(Exception):
    """
    Derives from ``Exception`` and from nothing narrower, so a guard driven with
    it goes red when narrowed to a built-in subclass (#493's review).
    """


def _unreadable_settings():
    raise UnforeseenError("settings defect")


def test_safe_target_survives_settings_that_cannot_be_read(monkeypatch):
    """
    #449, review round 1 (G1): the gate raises only when settings cannot be
    read, and the count of that failure asked this for its target, which read
    the same settings and raised, so the count was lost.
    """
    monkeypatch.setattr(
        engine_module, "registered", lambda: SimpleNamespace(db_url=_unreadable_settings)
    )
    assert safe_target() == "<DB_URL unreadable>"


def test_redact_withholds_the_message_when_settings_cannot_be_read(monkeypatch):
    """Nothing to strip it against, so nothing of it is let through."""
    monkeypatch.setattr(
        engine_module, "registered", lambda: SimpleNamespace(db_url=_unreadable_settings)
    )
    assert engine_module.redact(f"auth failed for {FAKE_URL}") == (
        "<message withheld: DB_URL unreadable, so it cannot be redacted>"
    )


class UnprintableError(RuntimeError):
    """An exception whose message cannot be rendered."""

    def __str__(self):
        raise UnforeseenError("str broke")


def test_redact_withholds_a_message_that_cannot_be_rendered(db_url):
    """
    #493: ``str()`` ran outside every guard, so ``redact`` raised out of the
    handlers that call it. The URL is in the exception's args, where a
    placeholder that rendered the args some other way would leak it.
    """
    db_url()
    assert engine_module.redact(UnprintableError(FAKE_URL)) == (
        "<message withheld: it could not be rendered as text>"
    )


def test_redact_survives_a_url_it_cannot_parse(db_url, monkeypatch):
    """
    #493's review: no test drove the guard around ``make_url``. With the URL
    unparsed there is no password to strip, and ``make_url``'s own parse error
    quotes a part of it, so nothing of the message is let through (#566).
    """
    db_url()

    def unparseable(raw):
        raise UnforeseenError(raw)

    monkeypatch.setattr(engine_module, "make_url", unparseable)
    assert engine_module.redact(f"could not connect to {FAKE_URL}") == (
        "<message withheld: DB_URL may not be read as written, so it cannot be "
        "redacted; a literal @ in it must be written %40, and a / or ? in its "
        "username or password %2F or %3F>"
    )


@pytest.mark.parametrize("form", [str, RuntimeError], ids=["text", "exception"])
def testredact_removes_the_password_from_a_driver_error(db_url, form):
    db_url()
    message = f'connection to server failed: password "{FAKE_PASSWORD}" rejected'
    redacted = engine_module.redact(form(message))
    assert FAKE_PASSWORD not in redacted
    assert "***" in redacted


@pytest.mark.parametrize("form", [str, RuntimeError], ids=["text", "exception"])
def testredact_removes_a_whole_dsn_quoted_back_at_us(db_url, form):
    db_url()
    message = f"could not translate host name in {FAKE_URL}"
    redacted = engine_module.redact(form(message))
    assert FAKE_PASSWORD not in redacted
    assert "<DB_URL>" in redacted


def testredact_accepts_an_exception_rather_than_a_string(db_url):
    """It is called as `redact(exc)`, not `redact(str(exc))`."""
    db_url()
    redacted = engine_module.redact(RuntimeError(f"auth failed for {FAKE_URL}"))
    assert FAKE_PASSWORD not in redacted


@pytest.mark.parametrize("form", [str, RuntimeError], ids=["text", "exception"])
def testredact_leaves_an_unrelated_message_alone(db_url, form):
    db_url()
    assert engine_module.redact(form("connection timed out")) == "connection timed out"


# --------------------------------------------------------------------------
# Bound values — #464
#
# The captured fixtures are driver output, captured and pasted, never written
# from memory; one that is not a capture is marked SYNTHETIC beside it. The
# captures are from 2026-12-04
# against a throwaway PostgreSQL 17.4 (Ubuntu 17.4-1.pgdg22.04+2) on
# localhost, through SQLAlchemy 2.1.4 with psycopg 3.3.6 and asyncpg 0.32.0,
# `hide_parameters=False` so the `[parameters: …]` line is in the text unless
# a fixture says otherwise beside it, or was taken from a driver with no
# engine; the probe asserted `data_directory` was its own before it wrote.
# The statements that produced them are named beside each.
# --------------------------------------------------------------------------

# `SELECT raise464(:x)` with `x='MARKER-x'`, after
# `SET log_parameter_max_length_on_error = -1`, where `raise464(x text)` is a
# PL/pgSQL function running `RAISE EXCEPTION 'raised for a reason' USING
# DETAIL = 'detail quotes ' || x, HINT = 'hint quotes ' || x`. The second
# CONTEXT line is Postgres quoting the bound value whole: a server whose
# `log_parameter_max_length_on_error` is -1 does that for any refused
# statement (at its default of 0 the line is there with the value elided, as
# in PSYCOPG_JSONB). That line carries no label.
PSYCOPG_RAISE = (
    "(psycopg.errors.RaiseException) raised for a reason\n"
    "DETAIL:  detail quotes MARKER-x\n"
    "HINT:  hint quotes MARKER-x\n"
    "CONTEXT:  PL/pgSQL function raise464(text) line 3 at RAISE\n"
    "unnamed portal with parameters: $1 = 'MARKER-x'\n"
    "[SQL: SELECT raise464(%(x)s)]\n"
    "[parameters: {'x': 'MARKER-x'}]\n"
    "(Background on this error at: https://sqlalche.me/e/21/f405)"
)

# `UPDATE t464 SET j = CAST(:j AS JSONB)`, `j` a JSON text holding `\u0000`
# and `"workspace_id": "MARKER-ws"` — the enrichment sweep's refusal, the one
# this issue was filed on. Server defaults, so the portal line is `'...'`.
PSYCOPG_JSONB = (
    "(psycopg.errors.UntranslatableCharacter) unsupported Unicode escape sequence\n"
    "DETAIL:  \\u0000 cannot be converted to text.\n"
    'CONTEXT:  JSON data, line 1: {"note": "nul\\u0000...\n'
    "unnamed portal parameter $1 = '...'\n"
    "[SQL: UPDATE t464 SET j = CAST(%(j)s AS JSONB)]\n"
    "[parameters: {'j': '{\"note\": \"nul\\\\u0000\", \"workspace_id\": \"MARKER-ws\"}'}]\n"
    "(Background on this error at: https://sqlalche.me/e/21/9h9h)"
)

# `SELECT exec464(:x)` with `x='MARKER +'`, where `exec464(x text)` runs
# `EXECUTE 'SELECT ' || x`. `LINE 1:` and `QUERY:` quote the *internal*
# query, which a value built — not the statement the `[SQL: …]` line keeps.
PSYCOPG_EXECUTE = (
    "(psycopg.errors.SyntaxError) syntax error at end of input\n"
    "LINE 1: SELECT MARKER +\n"
    "                       ^\n"
    "QUERY:  SELECT MARKER +\n"
    "CONTEXT:  PL/pgSQL function exec464(text) line 3 at EXECUTE\n"
    "[SQL: SELECT exec464(%(x)s)]\n"
    "[parameters: {'x': 'MARKER +'}]\n"
    "(Background on this error at: https://sqlalche.me/e/21/f405)"
)

# The same `jsonb` statement with `hide_parameters=True`, as the engines now
# build: the server's fields are still there, which is why the engine
# setting alone does not close #464.
PSYCOPG_JSONB_HIDDEN = (
    "(psycopg.errors.UntranslatableCharacter) unsupported Unicode escape sequence\n"
    "DETAIL:  \\u0000 cannot be converted to text.\n"
    'CONTEXT:  JSON data, line 1: {"note": "nul\\u0000...\n'
    "unnamed portal parameter $1 = '...'\n"
    "[SQL: UPDATE t464 SET j = CAST(%(j)s AS JSONB)]\n"
    "[SQL parameters hidden due to hide_parameters=True]\n"
    "(Background on this error at: https://sqlalche.me/e/21/9h9h)"
)


def _driver_error(name, rendered, base=Exception):
    """
    A fake of the exception ``name`` whose ``str()`` and ``args[0]`` are
    ``rendered``. Not for asyncpg's own errors, which have attributes this
    lacks: see :func:`_asyncpg_error`.
    """
    module, _, cls_name = name.rpartition(".")
    cls = type(
        cls_name,
        (base,),
        {"__module__": module or "builtins", "__str__": lambda self: rendered},
    )
    return cls(rendered)


def _asyncpg_error(rendered, message="raised for a reason", **fields):
    """
    asyncpg's own exception class, built from the wire fields it arrives with:
    ``M`` the message, ``D`` the detail, ``H`` the hint. The real class, because
    it has a ``detail`` attribute, which SQLAlchemy's ``StatementError`` also
    has and means something else by. The assert holds it to ``rendered``.
    """
    error = PostgresError.new({"S": "ERROR", "C": "P0001", "M": message, **fields})
    assert str(error) == rendered
    assert error.args == (message,)
    return error


def _sqlalchemy_error(captured, error_class, statement=None, params=None, hidden=True):
    """
    The error SQLAlchemy raises to render ``captured``, its driver error a fake.
    The assert holds the fake to the capture: without it a mis-built exception
    would be tested in place of the captured one.
    """
    name, _, rest = captured[1:].partition(") ")
    trailer_starts = (
        f"\n[SQL: {statement}]"
        if statement
        else "\n(Background on this error at: https://"
    )
    driver_text = rest[: rest.rfind(trailer_starts)]
    error = error_class(
        statement, params, _driver_error(name, driver_text), hide_parameters=hidden
    )
    assert str(error) == captured
    return error


def _both_forms(captured, error):
    """``given`` as the captured text, and as the exception that renders it."""
    return pytest.mark.parametrize("given", [captured, error], ids=["text", "exception"])


PSYCOPG_RAISE_ERROR = _sqlalchemy_error(
    PSYCOPG_RAISE,
    ProgrammingError,
    "SELECT raise464(%(x)s)",
    {"x": "MARKER-x"},
    hidden=False,
)
PSYCOPG_JSONB_STATEMENT = "UPDATE t464 SET j = CAST(%(j)s AS JSONB)"
PSYCOPG_JSONB_PARAMS = {"j": '{"note": "nul\\u0000", "workspace_id": "MARKER-ws"}'}
PSYCOPG_JSONB_ERROR = _sqlalchemy_error(
    PSYCOPG_JSONB,
    DataError,
    PSYCOPG_JSONB_STATEMENT,
    PSYCOPG_JSONB_PARAMS,
    hidden=False,
)
PSYCOPG_JSONB_HIDDEN_ERROR = _sqlalchemy_error(
    PSYCOPG_JSONB_HIDDEN, DataError, PSYCOPG_JSONB_STATEMENT, PSYCOPG_JSONB_PARAMS
)
PSYCOPG_EXECUTE_ERROR = _sqlalchemy_error(
    PSYCOPG_EXECUTE,
    ProgrammingError,
    "SELECT exec464(%(x)s)",
    {"x": "MARKER +"},
    hidden=False,
)

@_both_forms(PSYCOPG_RAISE, PSYCOPG_RAISE_ERROR)
def testredact_withholds_every_server_field_of_a_psycopg_error(db_url, given):
    """
    DETAIL, HINT, CONTEXT with its continuation line, and the parameters, go;
    the main line, the statement and the background link stay byte for byte.
    """
    db_url()
    assert engine_module.redact(given) == (
        "(psycopg.errors.RaiseException) raised for a reason\n"
        "[text after the main line withheld (#464)]\n"
        "[SQL: SELECT raise464(%(x)s)]\n"
        "[parameters withheld (#464)]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )


@_both_forms(PSYCOPG_JSONB, PSYCOPG_JSONB_ERROR)
def testredact_withholds_the_json_the_sweep_was_refused_on(db_url, given):
    db_url()
    redacted = engine_module.redact(given)
    assert "MARKER-ws" not in redacted
    assert "nul" not in redacted
    assert redacted == (
        "(psycopg.errors.UntranslatableCharacter) unsupported Unicode escape sequence\n"
        "[text after the main line withheld (#464)]\n"
        "[SQL: UPDATE t464 SET j = CAST(%(j)s AS JSONB)]\n"
        "[parameters withheld (#464)]\n"
        "(Background on this error at: https://sqlalche.me/e/21/9h9h)"
    )


@_both_forms(PSYCOPG_EXECUTE, PSYCOPG_EXECUTE_ERROR)
def testredact_withholds_an_internal_query_and_its_line_pointer(db_url, given):
    db_url()
    assert engine_module.redact(given) == (
        "(psycopg.errors.SyntaxError) syntax error at end of input\n"
        "[text after the main line withheld (#464)]\n"
        "[SQL: SELECT exec464(%(x)s)]\n"
        "[parameters withheld (#464)]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )


@_both_forms(PSYCOPG_JSONB_HIDDEN, PSYCOPG_JSONB_HIDDEN_ERROR)
def testredact_withholds_the_fields_hide_parameters_leaves_behind(db_url, given):
    db_url()
    assert engine_module.redact(given) == (
        "(psycopg.errors.UntranslatableCharacter) unsupported Unicode escape sequence\n"
        "[text after the main line withheld (#464)]\n"
        "[SQL: UPDATE t464 SET j = CAST(%(j)s AS JSONB)]\n"
        "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/9h9h)"
    )


@pytest.mark.parametrize(
    "captured,statement",
    [
        # `SELECT ctx464(:x)`, a function raising with no DETAIL or HINT, so
        # CONTEXT is the first field; its second line quotes the value whole.
        (
            "(psycopg.errors.RaiseException) raised for a reason\n"
            "CONTEXT:  PL/pgSQL function ctx464(text) line 3 at RAISE\n"
            "unnamed portal with parameters: $1 = 'MARKER-x'\n"
            "[SQL: SELECT ctx464(%(x)s)]\n"
            "[SQL parameters hidden due to hide_parameters=True]\n"
            "(Background on this error at: https://sqlalche.me/e/21/f405)",
            "[SQL: SELECT ctx464(%(x)s)]\n",
        ),
        # `SELECT hint464(:x)`, raising with a HINT and no DETAIL.
        (
            "(psycopg.errors.RaiseException) raised for a reason\n"
            "HINT:  hint quotes MARKER-x\n"
            "CONTEXT:  PL/pgSQL function hint464(text) line 3 at RAISE\n"
            "unnamed portal with parameters: $1 = 'MARKER-x'\n"
            "[SQL: SELECT hint464(%(x)s)]\n"
            "[SQL parameters hidden due to hide_parameters=True]\n"
            "(Background on this error at: https://sqlalche.me/e/21/f405)",
            "[SQL: SELECT hint464(%(x)s)]\n",
        ),
    ],
    ids=["context-first", "hint-first"],
)
@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def testredact_withholds_a_field_that_is_the_first_one(
    db_url, captured, statement, as_exception
):
    """
    The cut does not depend on any label (#509): a capture whose first field is
    CONTEXT and one whose first is HINT come out as one with DETAIL in front
    does. Both captures with `hide_parameters=True` and the portal setting of
    PSYCOPG_RAISE.
    """
    db_url()
    given = captured
    if as_exception:
        given = _sqlalchemy_error(
            captured, ProgrammingError, statement[len("[SQL: ") : -2], {"x": "MARKER-x"}
        )
    assert engine_module.redact(given) == (
        "(psycopg.errors.RaiseException) raised for a reason\n"
        "[text after the main line withheld (#464)]\n"
        + statement
        + "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )


@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def testredact_is_not_stopped_early_by_a_value_that_spells_the_statement_line(
    db_url, as_exception
):
    """
    `SELECT ctx464(:x)` with `x = 'x\\n[SQL: MARKER-x'`, captured with the
    portal setting of PSYCOPG_RAISE and `hide_parameters=True`. Postgres
    quotes the value raw, newline and all, so the server's text holds a line
    that reads like SQLAlchemy's statement line. The cut runs to the *last*
    one, which SQLAlchemy appended after everything the server said.
    """
    db_url()
    given = (
        "(psycopg.errors.RaiseException) raised for a reason\n"
        "CONTEXT:  PL/pgSQL function ctx464(text) line 3 at RAISE\n"
        "unnamed portal with parameters: $1 = 'x\n"
        "[SQL: MARKER-x'\n"
        "[SQL: SELECT ctx464(%(x)s)]\n"
        "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )
    if as_exception:
        given = _sqlalchemy_error(
            given, ProgrammingError, "SELECT ctx464(%(x)s)", {"x": "x\n[SQL: MARKER-x"}
        )
    assert engine_module.redact(given) == (
        "(psycopg.errors.RaiseException) raised for a reason\n"
        "[text after the main line withheld (#464)]\n"
        "[SQL: SELECT ctx464(%(x)s)]\n"
        "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )


@_both_forms(PSYCOPG_JSONB_HIDDEN, PSYCOPG_JSONB_HIDDEN_ERROR)
def testredact_withholds_bound_values_with_no_url_configured(db_url, given):
    """
    The DSN strip needs a URL; this one does not. A message that cannot quote
    the DSN can still quote a bound value.
    """
    db_url("")
    assert engine_module.redact(given) == (
        "(psycopg.errors.UntranslatableCharacter) unsupported Unicode escape sequence\n"
        "[text after the main line withheld (#464)]\n"
        "[SQL: UPDATE t464 SET j = CAST(%(j)s AS JSONB)]\n"
        "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/9h9h)"
    )


# The `raise464` statement of PSYCOPG_RAISE, portal setting included, through
# asyncpg. **SQLAlchemy's wrapping of it carries no DETAIL, HINT or CONTEXT
# at all**: asyncpg's own `str()` has DETAIL and HINT, but SQLAlchemy 2.1.4's
# adapter builds its message from `exc.args[0]`, the main line alone. The
# unwrapped text is pinned separately below. So through the engine it is the
# parameters that leak, and
# `hide_parameters` that closes it; the main-line cut has nothing to do here,
# which the expected output below pins rather than assumes.
ASYNCPG_RAISE = (
    "(sqlalchemy.dialects.postgresql.asyncpg.Error) raised for a reason\n"
    "[SQL: SELECT raise464($1)]\n"
    "[parameters: ('MARKER-x',)]\n"
    "(Background on this error at: https://sqlalche.me/e/21/dbapi)"
)

# PSYCOPG_JSONB's statement through asyncpg: the same refusal, no CONTEXT.
ASYNCPG_JSONB = (
    "(sqlalchemy.dialects.postgresql.asyncpg.Error) unsupported Unicode escape sequence\n"
    "[SQL: UPDATE t464 SET j = CAST($1 AS JSONB)]\n"
    "[parameters: ('{\"note\": \"nul\\\\u0000\", \"workspace_id\": \"MARKER-ws\"}',)]\n"
    "(Background on this error at: https://sqlalche.me/e/21/dbapi)"
)


ASYNCPG_RAISE_ERROR = _sqlalchemy_error(
    ASYNCPG_RAISE,
    DBAPIError,
    "SELECT raise464($1)",
    ("MARKER-x",),
    hidden=False,
)
ASYNCPG_JSONB_ERROR = _sqlalchemy_error(
    ASYNCPG_JSONB,
    DBAPIError,
    "UPDATE t464 SET j = CAST($1 AS JSONB)",
    ('{"note": "nul\\u0000", "workspace_id": "MARKER-ws"}',),
    hidden=False,
)


@_both_forms(ASYNCPG_RAISE, ASYNCPG_RAISE_ERROR)
def testredact_withholds_the_parameters_of_an_asyncpg_error(db_url, given):
    db_url()
    assert engine_module.redact(given) == (
        "(sqlalchemy.dialects.postgresql.asyncpg.Error) raised for a reason\n"
        "[SQL: SELECT raise464($1)]\n"
        "[parameters withheld (#464)]\n"
        "(Background on this error at: https://sqlalche.me/e/21/dbapi)"
    )


@_both_forms(ASYNCPG_JSONB, ASYNCPG_JSONB_ERROR)
def testredact_withholds_the_json_the_sweep_was_refused_on_through_asyncpg(db_url, given):
    db_url()
    redacted = engine_module.redact(given)
    assert "MARKER-ws" not in redacted
    assert redacted == (
        "(sqlalchemy.dialects.postgresql.asyncpg.Error) unsupported Unicode escape sequence\n"
        "[SQL: UPDATE t464 SET j = CAST($1 AS JSONB)]\n"
        "[parameters withheld (#464)]\n"
        "(Background on this error at: https://sqlalche.me/e/21/dbapi)"
    )


@pytest.mark.parametrize(
    "captured",
    [
        # psycopg: `INSERT INTO t464 (i) VALUES (CAST(CAST(:v AS text) AS
        # integer))`, `v='MARKER-abc'`, `hide_parameters=True`.
        "(psycopg.errors.InvalidTextRepresentation) invalid input syntax for "
        'type integer: "MARKER-abc"\n'
        "[SQL: INSERT INTO t464 (i) VALUES (CAST(CAST(%(v)s AS text) AS integer))]\n"
        "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/9h9h)",
        # asyncpg, the same statement: the server's main line again.
        "(sqlalchemy.dialects.postgresql.asyncpg.Error) invalid input syntax "
        'for type integer: "MARKER-abc"\n'
        "[SQL: INSERT INTO t464 (i) VALUES (CAST(CAST($1 AS text) AS integer))]\n"
        "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/dbapi)",
        # asyncpg, `CAST(:v AS integer)`: asyncpg refuses to encode the str
        # client-side and quotes it in a main line of its own making.
        "(sqlalchemy.dialects.postgresql.asyncpg.Error) invalid input for "
        "query argument $1: 'MARKER-abc' ('str' object cannot be interpreted "
        "as an integer)\n"
        "[SQL: INSERT INTO t464 (i) VALUES (CAST($1 AS integer))]\n"
        "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/dbapi)",
    ],
    ids=["psycopg-server", "asyncpg-server", "asyncpg-client-encode"],
)
@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def test_accepted_residual_a_value_quoted_in_the_main_error_line_survives(
    db_url, captured, as_exception
):
    """
    **The accepted trade, pinned so it stays a decision and not a gap** (#464).
    The main line is the error; stripping it removes what a failure report
    exists to say. A value the server or the driver quotes *there* survives
    redaction, and this test goes red if a change starts removing it —
    which would be a different decision, to be taken on purpose.
    """
    db_url()
    given = captured
    if as_exception:
        statement = captured.partition("\n[SQL: ")[2].partition("]\n")[0]
        error_class = DataError if captured.startswith("(psycopg") else DBAPIError
        given = _sqlalchemy_error(captured, error_class, statement, {"v": "MARKER-abc"})
    assert engine_module.redact(given) == captured
    assert "MARKER-abc" in engine_module.redact(given)


# Errors SQLAlchemy did not wrap: each driver's own `str(exc)`, as a caller
# that catches below SQLAlchemy would log it. Captured with the driver alone,
# no engine, on the same server with `log_parameter_max_length_on_error = -1`.
@pytest.mark.parametrize(
    "captured,as_error",
    [
        # psycopg, `SELECT raise464(%s)` with `'MARKER-x'`.
        ("raised for a reason\n"
        "DETAIL:  detail quotes MARKER-x\n"
        "HINT:  hint quotes MARKER-x\n"
        "CONTEXT:  PL/pgSQL function raise464(text) line 3 at RAISE\n"
        "unnamed portal with parameters: $1 = 'MARKER-x'",
        lambda text: _driver_error("psycopg.errors.RaiseException", text)),
        # asyncpg, `SELECT raise464($1)` with `'MARKER-x'`. Its own `str()`
        # carries DETAIL and HINT, though not CONTEXT (that is `exc.context`);
        # SQLAlchemy's wrapper drops both because it takes `exc.args[0]`.
        ("raised for a reason\n"
        "DETAIL:  detail quotes MARKER-x\n"
        "HINT:  hint quotes MARKER-x",
        lambda text: _asyncpg_error(
            text, D="detail quotes MARKER-x", H="hint quotes MARKER-x"
        )),
        # psycopg, `SELECT ctx464(%s)` with `'x\n[SQL: MARKER-x'`: the value
        # spells a statement line, and no SQLAlchemy line follows it, so it
        # is not taken for one.
        ("raised for a reason\n"
        "CONTEXT:  PL/pgSQL function ctx464(text) line 3 at RAISE\n"
        "unnamed portal with parameters: $1 = 'x\n"
        "[SQL: MARKER-x'",
        lambda text: _driver_error("psycopg.errors.RaiseException", text)),
        # psycopg, `SELECT ctx464(%s)` with `'x\n[parameters: y\n[SQL:
        # MARKER-p1'` (#464's review round 1): a parameters line that comes
        # *before* the statement line is not SQLAlchemy's, whose parameters
        # follow its statement, so it does not vouch for one.
        ("raised for a reason\n"
        "CONTEXT:  PL/pgSQL function ctx464(text) line 3 at RAISE\n"
        "unnamed portal with parameters: $1 = 'x\n"
        "[parameters: y\n"
        "[SQL: MARKER-p1'",
        lambda text: _driver_error("psycopg.errors.RaiseException", text)),
    ],
    ids=[
        "psycopg", "asyncpg", "psycopg-value-spells-a-statement",
        "psycopg-value-spells-parameters-then-a-statement",
    ],
)
@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def testredact_withholds_the_fields_of_a_driver_error_sqlalchemy_did_not_wrap(
    db_url, captured, as_error, as_exception
):
    """With no trailer of SQLAlchemy's to stop at, everything after the main line goes."""
    db_url()
    given = captured
    if as_exception:
        given = as_error(captured)
    assert engine_module.redact(given) == (
        "raised for a reason\n"
        "[text after the main line withheld (#464)]"
    )


@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def testredact_keeps_the_trailer_of_a_statement_that_binds_nothing(db_url, as_exception):
    """
    A statement with no parameters gets no parameters line, so the background
    link alone marks the trailer as SQLAlchemy's. Captured from
    `SELECT ctx464('x' || chr(10) || '[SQL: MARKER-x')`, `hide_parameters=True`.
    """
    db_url()
    given = (
        "(psycopg.errors.RaiseException) raised for a reason\n"
        "CONTEXT:  PL/pgSQL function ctx464(text) line 3 at RAISE\n"
        "[SQL: SELECT ctx464('x' || chr(10) || '[SQL: MARKER-x')]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )
    if as_exception:
        statement = "SELECT ctx464('x' || chr(10) || '[SQL: MARKER-x')"
        given = _sqlalchemy_error(given, ProgrammingError, statement)
    assert engine_module.redact(given) == (
        "(psycopg.errors.RaiseException) raised for a reason\n"
        "[text after the main line withheld (#464)]\n"
        "[SQL: SELECT ctx464('x' || chr(10) || '[SQL: MARKER-x')]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )


def _bind_refused(captured, hidden):
    """The ``StatementError`` a ``TypeDecorator`` that refuses a value raises."""
    error = StatementError(
        "(builtins.ValueError) refused",
        "SELECT %(v)s::VARCHAR AS anon_1",
        [{"v": "MARKER-v"}],
        ValueError("refused"),
        hide_parameters=hidden,
    )
    assert str(error) == captured
    return error


@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def testredact_withholds_the_parameters_of_an_error_with_no_background_link(
    db_url, as_exception
):
    """
    A ``StatementError`` has no error code, so SQLAlchemy writes no background
    link and the parameters line ends the text. Captured from `SELECT
    :v` through a `TypeDecorator` whose `process_bind_param` raises
    `ValueError("refused")`, `v='MARKER-v'`, `hide_parameters=False` — the
    second line of defence, for a parameters line the engine setting missed.
    """
    db_url()
    given = (
        "(builtins.ValueError) refused\n"
        "[SQL: SELECT %(v)s::VARCHAR AS anon_1]\n"
        "[parameters: [{'v': 'MARKER-v'}]]"
    )
    if as_exception:
        given = _bind_refused(given, hidden=False)
    assert engine_module.redact(given) == (
        "(builtins.ValueError) refused\n"
        "[SQL: SELECT %(v)s::VARCHAR AS anon_1]\n"
        "[parameters withheld (#464)]"
    )


@pytest.mark.parametrize(
    "as_exception,expected",
    [
        (
            False,
            "(builtins.ValueError) refused\n"
            "[text after the main line withheld (#464)]",
        ),
        (
            True,
            "(builtins.ValueError) refused\n"
            "[SQL: SELECT %(v)s::VARCHAR AS anon_1]\n"
            "[SQL parameters hidden due to hide_parameters=True]",
        ),
    ],
    ids=["text-loses-the-statement", "exception-keeps-it"],
)
def testredact_keeps_the_statement_of_a_statement_error_only_when_given_the_exception(
    db_url, as_exception, expected
):
    """
    The same statement with `hide_parameters=True`, as the engines build.
    **The accepted trade, for text only** (#509): a ``StatementError`` has no
    background link, and the hidden-parameters line is not read as
    SQLAlchemy's, so in a string the whole of it is body and the statement goes
    with everything after the main line. Reading that line would add a forgery
    spelling. What restores the statement is #508's reading of the exception,
    which says where the trailer starts.
    """
    db_url()
    captured = (
        "(builtins.ValueError) refused\n"
        "[SQL: SELECT %(v)s::VARCHAR AS anon_1]\n"
        "[SQL parameters hidden due to hide_parameters=True]"
    )
    given = _bind_refused(captured, hidden=True) if as_exception else captured
    assert engine_module.redact(given) == expected


# `psycopg.connect('host=127.0.0.1 port=1 dbname=x user=x connect_timeout=2')`
# with nothing listening, no engine: psycopg's own `str()`, whose second line
# is a libpq hint with no label. Captured 2026-12-15 in #509's triage and again
# 2026-12-23, psycopg 3.3.10 (binary, libpq 180007), SQLAlchemy 2.1.10.
CONNECTION_REFUSED = (
    'connection failed: connection to server at "127.0.0.1", port 1 failed: '
    "Connection refused\n"
    "\tIs the server running on that host and accepting TCP/IP connections?"
)
# The same refusal through an engine, which is what the warm-ups hand to
# `redact`. Captured 2026-12-23 from `create_engine(
# 'postgresql+psycopg://x@127.0.0.1:1/x', hide_parameters=True,
# connect_args={'connect_timeout': 2}).connect()`.
CONNECTION_REFUSED_WRAPPED = (
    "(psycopg.OperationalError) connection failed: connection to server at "
    '"127.0.0.1", port 1 failed: Connection refused\n'
    "\tIs the server running on that host and accepting TCP/IP connections?\n"
    "(Background on this error at: https://sqlalche.me/e/21/e3q8)"
)


@pytest.mark.parametrize(
    "captured,as_error,expected",
    [
        (
            CONNECTION_REFUSED,
            lambda text: _driver_error("psycopg.OperationalError", text),
            'connection failed: connection to server at "127.0.0.1", port 1 failed: '
            "Connection refused\n"
            "[text after the main line withheld (#464)]",
        ),
        (
            CONNECTION_REFUSED_WRAPPED,
            lambda text: _sqlalchemy_error(text, OperationalError),
            "(psycopg.OperationalError) connection failed: connection to server at "
            '"127.0.0.1", port 1 failed: Connection refused\n'
            "[text after the main line withheld (#464)]\n"
            "(Background on this error at: https://sqlalche.me/e/21/e3q8)",
        ),
    ],
    ids=["driver", "wrapped"],
)
@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def test_accepted_trade_a_refused_connections_hint_is_withheld(
    db_url, captured, as_error, expected, as_exception
):
    """
    **The accepted trade, pinned so it stays a decision** (#509). Text that is
    not the server's loses everything after its first line too: the cut does
    not ask what a line says, so the hint that names no value goes with the
    fields that do.
    """
    db_url()
    given = as_error(captured) if as_exception else captured
    assert engine_module.redact(given) == expected


# `psycopg.connect('host=127.0.0.1,127.0.0.2 port=1,2 dbname=x user=x
# connect_timeout=2')` with nothing listening, no engine. Captured 2026-12-23,
# psycopg 3.3.10 (binary, libpq 180007). The first line is the **last**
# attempt's error; every attempt is listed after it, that one included.
SEVERAL_ADDRESSES_REFUSED = (
    'connection failed: connection to server at "127.0.0.2", port 2 failed: '
    "Connection refused\n"
    "\tIs the server running on that host and accepting TCP/IP connections?\n"
    "Multiple connection attempts failed. All failures were:\n"
    "- host: '127.0.0.1', port: '1', hostaddr: '127.0.0.1': connection failed: "
    'connection to server at "127.0.0.1", port 1 failed: Connection refused\n'
    "\tIs the server running on that host and accepting TCP/IP connections?\n"
    "- host: '127.0.0.2', port: '2', hostaddr: '127.0.0.2': connection failed: "
    'connection to server at "127.0.0.2", port 2 failed: Connection refused\n'
    "\tIs the server running on that host and accepting TCP/IP connections?"
)
# The same through an engine, SQLAlchemy 2.1.10, captured the same day:
# `create_engine('postgresql+psycopg://x@/x?host=127.0.0.1:1&host=127.0.0.2:2',
# hide_parameters=True, connect_args={'connect_timeout': 2}).connect()`.
SEVERAL_ADDRESSES_REFUSED_WRAPPED = (
    f"(psycopg.OperationalError) {SEVERAL_ADDRESSES_REFUSED}\n"
    "(Background on this error at: https://sqlalche.me/e/21/e3q8)"
)


@pytest.mark.parametrize(
    "captured,as_error,expected",
    [
        (
            SEVERAL_ADDRESSES_REFUSED,
            lambda text: _driver_error("psycopg.OperationalError", text),
            'connection failed: connection to server at "127.0.0.2", port 2 failed: '
            "Connection refused\n"
            "[text after the main line withheld (#464)]",
        ),
        (
            SEVERAL_ADDRESSES_REFUSED_WRAPPED,
            lambda text: _sqlalchemy_error(text, OperationalError),
            "(psycopg.OperationalError) connection failed: connection to server at "
            '"127.0.0.2", port 2 failed: Connection refused\n'
            "[text after the main line withheld (#464)]\n"
            "(Background on this error at: https://sqlalche.me/e/21/e3q8)",
        ),
    ],
    ids=["driver", "wrapped"],
)
@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def test_accepted_trade_only_the_last_of_several_connection_attempts_is_kept(
    db_url, captured, as_error, expected, as_exception
):
    """
    **The accepted trade, and more than a hint** (#509, review). Where psycopg
    made more than one attempt, every earlier one stands after the main line
    and is cut. An earlier address that failed for another reason than the
    last leaves no trace of that reason in the log.
    """
    db_url()
    given = as_error(captured) if as_exception else captured
    assert engine_module.redact(given) == expected


@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def test_accepted_trade_a_value_with_a_newline_in_the_main_line_loses_its_tail(
    db_url, as_exception
):
    """
    **SYNTHETIC — not captured** (#509). The main line is the first line, so a
    value it quotes is kept only up to the value's first newline. That narrows
    the residual ``test_accepted_residual_…`` pins.
    """
    db_url()
    captured = (
        "(psycopg.errors.InvalidTextRepresentation) invalid input syntax for "
        'type integer: "MARKER-head\n'
        'MARKER-tail"\n'
        "[SQL: INSERT INTO t464 (i) VALUES (CAST(CAST(%(v)s AS text) AS integer))]\n"
        "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/9h9h)"
    )
    given = captured
    if as_exception:
        given = _sqlalchemy_error(
            captured,
            DataError,
            "INSERT INTO t464 (i) VALUES (CAST(CAST(%(v)s AS text) AS integer))",
            {"v": "MARKER-head\nMARKER-tail"},
        )
    assert engine_module.redact(given) == (
        "(psycopg.errors.InvalidTextRepresentation) invalid input syntax for "
        'type integer: "MARKER-head\n'
        "[text after the main line withheld (#464)]\n"
        "[SQL: INSERT INTO t464 (i) VALUES (CAST(CAST(%(v)s AS text) AS integer))]\n"
        "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/9h9h)"
    )


# Captured in #464's review round 1, on the same day, server and versions as
# the fixtures above, on a fresh throwaway cluster whose `data_directory` the
# probe asserted before it wrote.

@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def testredact_withholds_a_line_pointer_past_the_first_line(db_url, as_exception):
    """
    The cut does not depend on any label (#509), the `LINE n:` pointer's
    number included: libpq names the line the error is on. Captured from
    `SELECT built464(:x)`, `x='MARKER +'`, `hide_parameters=True`, where
    `built464(x text)` runs `EXECUTE 'SELECT 1,' || chr(10) || x`: the
    internal query is refused on its second line, which is the value.
    """
    db_url()
    given = (
        "(psycopg.errors.SyntaxError) syntax error at end of input\n"
        "LINE 2: MARKER +\n"
        "                ^\n"
        "QUERY:  SELECT 1,\n"
        "MARKER +\n"
        "CONTEXT:  PL/pgSQL function built464(text) line 2 at EXECUTE\n"
        "[SQL: SELECT built464(%(x)s)]\n"
        "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )
    if as_exception:
        given = _sqlalchemy_error(
            given, ProgrammingError, "SELECT built464(%(x)s)", {"x": "MARKER +"}
        )
    redacted = engine_module.redact(given)
    assert "MARKER" not in redacted
    assert redacted == (
        "(psycopg.errors.SyntaxError) syntax error at end of input\n"
        "[text after the main line withheld (#464)]\n"
        "[SQL: SELECT built464(%(x)s)]\n"
        "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )


@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def testredact_withholds_a_query_field_that_is_the_first_one(db_url, as_exception):
    """
    **SYNTHETIC — not captured.** No statement tried made libpq write
    `QUERY:` as the first field: in every capture a `LINE n:` pointer into the
    same internal query stood in front of it, and that cut took `QUERY:` too.
    This is PSYCOPG_EXECUTE with its pointer and caret lines deleted, the
    shape a `QUERY:` with no position to point at would take. It pins that the
    cut does not depend on any label (#509).
    """
    db_url()
    given = (
        "(psycopg.errors.SyntaxError) syntax error at end of input\n"
        "QUERY:  SELECT MARKER +\n"
        "CONTEXT:  PL/pgSQL function exec464(text) line 3 at EXECUTE\n"
        "[SQL: SELECT exec464(%(x)s)]\n"
        "[parameters: {'x': 'MARKER +'}]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )
    if as_exception:
        given = _sqlalchemy_error(
            given, ProgrammingError, "SELECT exec464(%(x)s)", {"x": "MARKER +"}, hidden=False
        )
    redacted = engine_module.redact(given)
    assert "MARKER" not in redacted
    assert redacted == (
        "(psycopg.errors.SyntaxError) syntax error at end of input\n"
        "[text after the main line withheld (#464)]\n"
        "[SQL: SELECT exec464(%(x)s)]\n"
        "[parameters withheld (#464)]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )


@pytest.mark.parametrize(
    "captured,expected",
    [
        # psycopg: `INSERT INTO child464 VALUES (:c)`, `c='MARKER-commit'`,
        # into a `DEFERRABLE INITIALLY DEFERRED` foreign key, then COMMIT,
        # `hide_parameters=True`. The refusal comes at COMMIT, which has no
        # statement, so SQLAlchemy writes no `[SQL:` line and the background
        # link alone is its trailer.
        (
            '(psycopg.errors.ForeignKeyViolation) insert or update on table "child464" '
            'violates foreign key constraint "child464_c_fkey"\n'
            'DETAIL:  Key (c)=(MARKER-commit) is not present in table "parent464".\n'
            "(Background on this error at: https://sqlalche.me/e/21/gkpj)",
            '(psycopg.errors.ForeignKeyViolation) insert or update on table "child464" '
            'violates foreign key constraint "child464_c_fkey"\n'
            "[text after the main line withheld (#464)]\n"
            "(Background on this error at: https://sqlalche.me/e/21/gkpj)",
        ),
        # asyncpg, the same: the main line alone, kept byte for byte.
        (
            "(sqlalchemy.dialects.postgresql.asyncpg.ForeignKeyViolationError) insert "
            'or update on table "child464" violates foreign key constraint '
            '"child464_c_fkey"\n'
            "(Background on this error at: https://sqlalche.me/e/21/gkpj)",
            "(sqlalchemy.dialects.postgresql.asyncpg.ForeignKeyViolationError) insert "
            'or update on table "child464" violates foreign key constraint '
            '"child464_c_fkey"\n'
            "(Background on this error at: https://sqlalche.me/e/21/gkpj)",
        ),
    ],
    ids=["psycopg", "asyncpg"],
)
@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def testredact_keeps_the_link_of_an_error_with_no_statement(
    db_url, captured, expected, as_exception
):
    """
    An error at connect, COMMIT or rollback has no statement: what follows the
    main line is cut up to the background link, and the link stays. The cut
    does not depend on the `DETAIL:` label (#509).
    """
    db_url()
    given = _sqlalchemy_error(captured, IntegrityError) if as_exception else captured
    assert engine_module.redact(given) == expected


@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def testredact_does_not_take_a_link_a_value_spells_for_sqlalchemys(db_url, as_exception):
    """
    psycopg's own `str()` of `SELECT raise464(%s)` with
    `'x\\n(Background on this error at: MARKER-c1)'` and the portal setting of
    PSYCOPG_RAISE, no engine. The value spells SQLAlchemy's link three times,
    and none ends the text, so none is taken for it: a link counts only as
    the last line.
    """
    db_url()
    given = (
        "raised for a reason\n"
        "DETAIL:  detail quotes x\n"
        "(Background on this error at: MARKER-c1)\n"
        "HINT:  hint quotes x\n"
        "(Background on this error at: MARKER-c1)\n"
        "CONTEXT:  PL/pgSQL function raise464(text) line 3 at RAISE\n"
        "unnamed portal with parameters: $1 = 'x\n"
        "(Background on this error at: MARKER-c1)'"
    )
    if as_exception:
        given = _driver_error("psycopg.errors.RaiseException", given)
    assert engine_module.redact(given) == (
        "raised for a reason\n[text after the main line withheld (#464)]"
    )


@pytest.mark.parametrize(
    "captured,expected",
    [
        # (i) psycopg through the engine: `INSERT INTO child464 VALUES (:c)`,
        # `c='x\n[SQL: MARKER-f1'`, into the deferred foreign key, then
        # COMMIT, `hide_parameters=True`. With no statement there is no real
        # `[SQL:` line, so the one DETAIL spells is the last, and a background
        # link closes the text.
        (
            '(psycopg.errors.ForeignKeyViolation) insert or update on table "child464" '
            'violates foreign key constraint "child464_c_fkey"\n'
            "DETAIL:  Key (c)=(x\n"
            '[SQL: MARKER-f1) is not present in table "parent464".\n'
            "(Background on this error at: https://sqlalche.me/e/21/gkpj)",
            '(psycopg.errors.ForeignKeyViolation) insert or update on table "child464" '
            'violates foreign key constraint "child464_c_fkey"\n'
            "[text after the main line withheld (#464)]\n"
            '[SQL: MARKER-f1) is not present in table "parent464".\n'
            "(Background on this error at: https://sqlalche.me/e/21/gkpj)",
        ),
        # (ii) asyncpg's own `str()` of `SELECT hint464($1)` with
        # `'x\n(Background on this error at: MARKER-f2)'`, no engine: asyncpg
        # writes HINT last and no CONTEXT, so the value ends the text.
        (
            "raised for a reason\n"
            "HINT:  hint quotes x\n"
            "(Background on this error at: MARKER-f2)",
            "raised for a reason\n"
            "[text after the main line withheld (#464)]\n"
            "(Background on this error at: MARKER-f2)",
        ),
        # (iii) psycopg's own `str()` of `SELECT ctx464(%s)` with
        # `'x\n[SQL: MARKER-f3]\n[parameters: y'` and the portal setting of
        # PSYCOPG_RAISE, no engine: a statement line with a parameters line
        # after it.
        (
            "raised for a reason\n"
            "CONTEXT:  PL/pgSQL function ctx464(text) line 3 at RAISE\n"
            "unnamed portal with parameters: $1 = 'x\n"
            "[SQL: MARKER-f3]\n"
            "[parameters: y'",
            "raised for a reason\n"
            "[text after the main line withheld (#464)]\n"
            "[SQL: MARKER-f3]\n"
            "[parameters withheld (#464)]",
        ),
    ],
    ids=["no-statement-spells-a-statement", "unwrapped-spells-a-link", "unwrapped-spells-a-trailer"],
)
def test_accepted_forgery_a_value_that_spells_sqlalchemys_trailer_survives(
    db_url, captured, expected
):
    """
    **Accepted for text input only, by decision** (#464's review round 1,
    class B; #508). In a string the trailer is found by reading, and a value
    Postgres quotes raw can spell its lines; these are the three spellings the
    reading takes for SQLAlchemy's, each captured, and what the forged line
    carries survives. Given the exception, ``redact`` accepts none of them.
    Kept because no production caller passes a string. Pinned so it stays a
    decision: this goes red if a change closes one, which is then taken on
    purpose.
    """
    db_url()
    assert engine_module.redact(captured) == expected
    assert "MARKER-f" in engine_module.redact(captured)


def test_redact_reads_an_error_with_no_statement_by_its_type_not_its_text(db_url):
    """
    #508, shape (i) of the three the text reading accepts: a deferred foreign
    key refused at COMMIT, whose ``DETAIL:`` spells ``[SQL:``. The exception
    says where the driver's text ends, so the spelled line is inside it.
    """
    db_url()
    given = _sqlalchemy_error(
        '(psycopg.errors.ForeignKeyViolation) insert or update on table "child464" '
        'violates foreign key constraint "child464_c_fkey"\n'
        "DETAIL:  Key (c)=(x\n"
        '[SQL: MARKER-f1) is not present in table "parent464".\n'
        "(Background on this error at: https://sqlalche.me/e/21/gkpj)",
        IntegrityError,
    )
    assert engine_module.redact(given) == (
        '(psycopg.errors.ForeignKeyViolation) insert or update on table "child464" '
        'violates foreign key constraint "child464_c_fkey"\n'
        "[text after the main line withheld (#464)]\n"
        "(Background on this error at: https://sqlalche.me/e/21/gkpj)"
    )


@pytest.mark.parametrize(
    "given",
    [
        # (ii) asyncpg's own exception: `args[0]` is the main line, and its
        # `str()` adds the HINT, whose value ends the text with a spelled link.
        _asyncpg_error(
            "raised for a reason\n"
            "HINT:  hint quotes x\n"
            "(Background on this error at: MARKER-f2)",
            H="hint quotes x\n(Background on this error at: MARKER-f2)",
        ),
        # (iii) psycopg's: a value spelling a statement line and then a
        # parameters line.
        _driver_error(
            "psycopg.errors.RaiseException",
            "raised for a reason\n"
            "CONTEXT:  PL/pgSQL function ctx464(text) line 3 at RAISE\n"
            "unnamed portal with parameters: $1 = 'x\n"
            "[SQL: MARKER-f3]\n"
            "[parameters: y'",
        ),
        # SYNTHETIC: the first of the two on a `BaseException` that is no
        # `Exception`, which `ledger._say_failed` is typed to take.
        _driver_error(
            "drivers.Interrupted",
            "raised for a reason\n"
            "HINT:  hint quotes x\n"
            "(Background on this error at: MARKER-f2)",
            base=BaseException,
        ),
    ],
    ids=[
        "unwrapped-spells-a-link", "unwrapped-spells-a-trailer",
        "not-an-Exception",
    ],
)
def test_redact_finds_no_trailer_in_an_error_sqlalchemy_did_not_wrap(db_url, given):
    """
    #508, shapes (ii) and (iii). Errors SQLAlchemy did not wrap, so it wrote
    nothing into them: whatever reads like its lines is a value's.
    """
    db_url()
    assert engine_module.redact(given) == (
        "raised for a reason\n[text after the main line withheld (#464)]"
    )


@pytest.mark.parametrize(
    "rendered,fields",
    [
        # `detail` is '': read as SQLAlchemy's list of detail lines it puts the
        # end of `args[0]` at its length, and the whole hint follows it.
        (
            "raised for a reason\nHINT:  hint quotes MARKER-d",
            {"D": "", "H": "hint quotes MARKER-d"},
        ),
        # A `detail` of one character puts the search past the first
        # `args[0]`, onto the copy of it the hint makes.
        (
            "raised for a reason\n"
            "DETAIL:  k\n"
            "HINT:  raised for a reason MARKER-d",
            {"D": "k", "H": "raised for a reason MARKER-d"},
        ),
    ],
    ids=["empty-detail", "hint-repeats-the-message"],
)
def test_redact_does_not_read_an_asyncpg_errors_detail_as_sqlalchemys(
    db_url, rendered, fields
):
    """
    **SYNTHETIC — not captured.** What says an error is SQLAlchemy's is its
    type. asyncpg's errors have the two attributes the exception path reads,
    ``args`` and ``detail``, so without the type check one whose ``detail`` is
    a string is read as a ``StatementError``'s, and nothing raises for the
    fallback to catch.
    """
    db_url()
    assert engine_module.redact(_asyncpg_error(rendered, **fields)) == (
        "raised for a reason\n[text after the main line withheld (#464)]"
    )


def test_redact_withholds_the_parameters_an_error_quotes_from_another(db_url):
    """
    **SYNTHETIC — not captured.** The words are
    ``sqlalchemy.orm.Session``'s ``PendingRollbackError`` (2.1.10), and what it
    quotes is ASYNCPG_RAISE. It is not a ``StatementError``, so nothing in it
    is read as a trailer: everything after its first line goes, the quoted
    statement and parameters with it.
    """
    db_url()
    given = PendingRollbackError(
        "This Session's transaction has been rolled back due to a previous "
        "exception during flush. To begin a new transaction with this Session, "
        "first issue Session.rollback(). Original exception was: " + ASYNCPG_RAISE,
        code="7s2a",
    )
    assert engine_module.redact(given) == (
        "This Session's transaction has been rolled back due to a previous "
        "exception during flush. To begin a new transaction with this Session, "
        "first issue Session.rollback(). Original exception was: "
        "(sqlalchemy.dialects.postgresql.asyncpg.Error) raised for a reason\n"
        "[text after the main line withheld (#464)]"
    )


def _raising_attribute(self):
    raise UnforeseenError("attribute defect")


@pytest.mark.parametrize(
    "attribute,expected",
    [
        ("args", "refused\n[text after the main line withheld (#464)]"),
        ("detail", "refused\n[text after the main line withheld (#464)]"),
        (
            "statement",
            "refused\n[text after the main line withheld (#464)]\n[SQL: SELECT 1]\n"
            "(Background on this error at: https://sqlalche.me/e/21/f405)",
        ),
    ],
)
def test_redact_does_not_raise_on_an_error_whose_attribute_access_raises(
    db_url, attribute, expected
):
    """
    **SYNTHETIC — not captured.**
    ``redact`` runs inside exception handlers. ``args`` and ``detail`` are what
    the exception path reads, and where either fails the message is cut as
    though SQLAlchemy wrote none of it: nothing after the first line survives.
    ``statement`` it does not read. ``str()`` is overridden so that the message
    still renders and the failure is the attribute's alone.
    """
    db_url()
    driver_text = "refused\nDETAIL:  detail quotes MARKER-a"
    # The link closes the text, so that the text reading would keep the
    # statement and link: the fallback is told apart from it.
    rendered = (
        driver_text + "\n[SQL: SELECT 1]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )
    broken = type(
        "Broken",
        (StatementError,),
        {
            attribute: property(_raising_attribute, lambda self, value: None),
            "__str__": lambda self: rendered,
        },
    )
    assert engine_module.redact(broken(driver_text, "SELECT 1", None, None)) == expected


# --------------------------------------------------------------------------
# A secret the cut would split (#509, review)
# --------------------------------------------------------------------------


def _url_with(password, after_the_port=""):
    return f"postgresql://usr:{password}@host.example:5432{after_the_port}/db"


# **SYNTHETIC — no driver has been seen to quote a secret holding a newline.**
# Each row: the configured URL, the message, what is left of it.
_SPLIT_SECRETS = [
    # The newline percent-encoded in the URL: the parsed password holds it.
    (_url_with("sec%0Aret"), 'password "sec\nret" rejected', 'password "'),
    (_url_with("sec\nret"), 'password "sec\nret" rejected', 'password "'),
    (
        _url_with("sec\nret"),
        "bad dsn postgresql://usr:sec\nret@host.example:5432/db here",
        "bad dsn ",
    ),
    # The password is whole here: it is the URL the line break splits.
    (
        _url_with("secret", "\n"),
        "bad dsn postgresql://usr:secret@host.example:5432\n/db here",
        "bad dsn ",
    ),
    # Quoted twice: the cut falls in the first quote, and it is that one the
    # cut has to move back over.
    (
        _url_with("sec%0Aret"),
        'password "sec\nret" rejected, retried "sec\nret"',
        'password "',
    ),
    # #565: the newline as itself and the `@` still encoded, a spelling that is
    # neither the URL's nor the decoded one.
    (_url_with("bcd%0Ax%40y"), "refused bcd\nx%40y rejected", "refused "),
]


@pytest.mark.parametrize(
    "raw,message,kept",
    _SPLIT_SECRETS,
    ids=[
        "encoded-password",
        "raw-password",
        "url",
        "url-split-after-the-port",
        "quoted-twice",
        "partly-encoded",
    ],
)
@pytest.mark.parametrize("form", ["text", "plain", "wrapped", "fallback"])
def testredact_moves_the_cut_back_to_the_start_of_a_secret_it_would_split(
    db_url, raw, message, kept, form
):
    """
    The cut falls at a newline, and a secret may hold one. Its first part would
    match neither replacement, so the cut moves back to where the secret starts.
    One row for each place the main line is cut: ``fallback`` is an exception
    whose ``args`` cannot be read.
    """
    db_url(raw)
    expected = f"{kept}\n[text after the main line withheld (#464)]"
    given = message
    if form == "plain":
        given = RuntimeError(message)
    elif form == "wrapped":
        trailer = (
            "\n[SQL: SELECT 1]\n"
            "(Background on this error at: https://sqlalche.me/e/21/f405)"
        )
        given = _sqlalchemy_error(
            f"(psycopg.ProgrammingError) {message}{trailer}",
            ProgrammingError,
            "SELECT 1",
        )
        expected = f"(psycopg.ProgrammingError) {expected}{trailer}"
    elif form == "fallback":
        broken = type(
            "Broken",
            (StatementError,),
            {
                "args": property(_raising_attribute, lambda self, value: None),
                "__str__": lambda self: message,
            },
        )
        given = broken(message, None, None, None)
    assert engine_module.redact(given) == expected


def testredact_moves_the_cut_again_where_the_first_move_splits_another_secret(db_url):
    """
    **SYNTHETIC, and contrived.** The URL ends where the message's line does,
    and the password, ``b\\nx``, starts on the URL's last character. Moving the
    cut back to the password's start splits the URL, which would then keep all
    but that character, the percent-encoded password with it.
    """
    db_url("postgresql://usr:b%0Ax@host.example/db")
    assert engine_module.redact(
        "postgresql://usr:b%0Ax@host.example/db\nx rejected"
    ) == "\n[text after the main line withheld (#464)]"


def testredact_moves_the_cut_back_over_a_spelling_that_overlaps_an_earlier_one(db_url):
    """
    **SYNTHETIC, and contrived.** The password ``ab\\nab`` is spelled twice,
    overlapping: once with its newline encoded, then, from that spelling's last
    two characters, with the newline itself, where the cut falls. A scan that
    resumes after the first match never sees the second, and keeps its start.
    """
    db_url(_url_with("ab%0Aab"))
    assert engine_module.redact("ab%0Aab\nab rejected") == (
        "\n[text after the main line withheld (#464)]"
    )


def testredact_strips_a_password_that_ends_where_the_cut_falls(db_url):
    """It is whole in what is kept, so it is replaced and not cut back to."""
    db_url()
    assert engine_module.redact("rejected hunter2\nDETAIL:  more") == (
        "rejected ***\n[text after the main line withheld (#464)]"
    )


@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def testredact_withholds_bound_values_under_a_password_that_is_part_of_a_marker(
    db_url, as_exception
):
    """
    **SYNTHETIC — not captured.** The other direction: stripped before the cut,
    the password ``meter`` turns ``[parameters: `` into ``[para***s: ``, the
    line is not found and the bound value is logged. Stripped after, it reaches
    only the marker ``redact`` wrote.
    """
    db_url(_url_with("meter"))
    captured = (
        "(psycopg.ProgrammingError) refused meter\n"
        "DETAIL:  detail quotes MARKER-v\n"
        "[SQL: SELECT %(v)s]\n"
        "[parameters: {'v': 'MARKER-v'}]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )
    given = captured
    if as_exception:
        given = _sqlalchemy_error(
            captured,
            ProgrammingError,
            "SELECT %(v)s",
            {"v": "MARKER-v"},
            hidden=False,
        )
    assert engine_module.redact(given) == (
        "(psycopg.ProgrammingError) refused ***\n"
        "[text after the main line withheld (#464)]\n"
        "[SQL: SELECT %(v)s]\n"
        "[para***s withheld (#464)]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )


# A `Session`'s own words (`orm/session.py`, SQLAlchemy 2.1.10), the one
# `add_detail` caller in that version. An autoflush over sqlite rendered them
# as the first line of its `IntegrityError`, in front of `args[0]`.
AUTOFLUSH_DETAIL = (
    "raised as a result of Query-invoked autoflush; consider using a "
    "session.no_autoflush block if this flush is occurring prematurely"
)
# `PSYCOPG_RAISE`'s `args[0]`, written out.
RAISE_DRIVER_TEXT = (
    "(psycopg.errors.RaiseException) raised for a reason\n"
    "DETAIL:  detail quotes MARKER-x\n"
    "HINT:  hint quotes MARKER-x\n"
    "CONTEXT:  PL/pgSQL function raise464(text) line 3 at RAISE\n"
    "unnamed portal with parameters: $1 = 'MARKER-x'"
)


@pytest.mark.parametrize(
    "details,in_front_kept",
    [
        (
            [AUTOFLUSH_DETAIL],
            f"({AUTOFLUSH_DETAIL})\n"
            "(psycopg.errors.RaiseException) raised for a reason",
        ),
        # SYNTHETIC: no `add_detail` caller quotes the error it is added to.
        # A detail line of more than one line is not SQLAlchemy's constant, so
        # the cut starts in it, and the driver's main line is lost with what
        # follows: the accepted cost (#509).
        (
            [AUTOFLUSH_DETAIL, f"while handling {RAISE_DRIVER_TEXT}"],
            f"({AUTOFLUSH_DETAIL})\n"
            "(while handling (psycopg.errors.RaiseException) raised for a reason",
        ),
        # SYNTHETIC: two such lines, and the cut starts in the first.
        (
            [f"while handling {RAISE_DRIVER_TEXT}", f"and {RAISE_DRIVER_TEXT}"],
            "(while handling (psycopg.errors.RaiseException) raised for a reason",
        ),
    ],
    ids=[
        "autoflush",
        "a-detail-line-quotes-the-driver-text",
        "two-detail-lines-quote-it",
    ],
)
def test_redact_starts_the_trailer_after_the_detail_lines_in_front_of_it(
    db_url, details, in_front_kept
):
    """
    **SYNTHETIC — composed** from PSYCOPG_RAISE and a ``detail`` line, which
    SQLAlchemy's own ``add_detail`` renders; no one capture holds both.
    SQLAlchemy writes ``detail`` in front of ``args[0]``, so the trailer does
    not start at the length of ``args[0]``; and ``args[0]`` is looked for only
    past those lines, or a line quoting it would be taken for it.
    """
    db_url()
    given = _sqlalchemy_error(
        PSYCOPG_RAISE,
        ProgrammingError,
        "SELECT raise464(%(x)s)",
        {"x": "MARKER-x"},
        hidden=False,
    )
    assert given.args == (RAISE_DRIVER_TEXT,)
    for detail in details:
        given.add_detail(detail)
    in_front = "".join(f"({detail})\n" for detail in details)
    assert str(given) == in_front + PSYCOPG_RAISE
    assert engine_module.redact(given) == (
        f"{in_front_kept}\n"
        "[text after the main line withheld (#464)]\n"
        "[SQL: SELECT raise464(%(x)s)]\n"
        "[parameters withheld (#464)]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )


_RAISE_WITH_NO_SERVER_FIELD = (
    "(psycopg.errors.RaiseException) raised for a reason\n"
    "[SQL: SELECT raise464(%(x)s)]\n"
    "[parameters: {'x': 'MARKER-x'}]\n"
    "(Background on this error at: https://sqlalche.me/e/21/f405)"
)


_AUTOFLUSH_KEPT_LINES = (
    f"({AUTOFLUSH_DETAIL})\n"
    "(psycopg.errors.RaiseException) raised for a reason"
)
_MARKER_LINE = "\n[text after the main line withheld (#464)]"


@pytest.mark.parametrize(
    "captured,as_exception,kept",
    [
        (PSYCOPG_RAISE, False, f"({AUTOFLUSH_DETAIL}){_MARKER_LINE}"),
        (PSYCOPG_RAISE, True, f"{_AUTOFLUSH_KEPT_LINES}{_MARKER_LINE}"),
        (
            _RAISE_WITH_NO_SERVER_FIELD,
            False,
            f"({AUTOFLUSH_DETAIL}){_MARKER_LINE}",
        ),
        # Nothing follows the main line, so nothing is cut and no marker stands.
        (_RAISE_WITH_NO_SERVER_FIELD, True, _AUTOFLUSH_KEPT_LINES),
    ],
    ids=["fields-text", "fields-exception", "none-text", "none-exception"],
)
def test_accepted_trade_an_autoflush_error_given_as_text_loses_its_main_line(
    db_url, captured, as_exception, kept
):
    """
    **SYNTHETIC — composed** as in the test above. **The accepted trade, for
    text only** (#509): the ``detail`` line stands in front of ``args[0]``, so
    it is the text's first line, and the driver's main line goes with what
    follows, server fields or none. The exception says where ``args[0]``
    starts, and every caller in ``src`` passes it.
    """
    db_url()
    given = f"({AUTOFLUSH_DETAIL})\n{captured}"
    if as_exception:
        given = _sqlalchemy_error(
            captured,
            ProgrammingError,
            "SELECT raise464(%(x)s)",
            {"x": "MARKER-x"},
            hidden=False,
        )
        given.add_detail(AUTOFLUSH_DETAIL)
    assert engine_module.redact(given) == (
        f"{kept}\n"
        "[SQL: SELECT raise464(%(x)s)]\n"
        "[parameters withheld (#464)]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )


def test_redact_looks_for_the_driver_text_rather_than_assuming_where_it_is(db_url):
    """
    **SYNTHETIC — no SQLAlchemy renders this.** A line in front of ``args[0]``
    that ``detail`` does not account for, as another version might write one.
    The trailer still starts where ``args[0]`` ends.
    """
    db_url()
    driver_text = "refused\nDETAIL:  detail quotes MARKER-a"
    prefaced = type(
        "Prefaced",
        (StatementError,),
        {"__str__": lambda self: f"a line in front of it\n{driver_text}\n[SQL: SELECT 1]"},
    )
    assert engine_module.redact(prefaced(driver_text, "SELECT 1", None, None)) == (
        "a line in front of it\nrefused\n[text after the main line withheld (#464)]\n"
        "[SQL: SELECT 1]"
    )


def test_redact_is_not_moved_by_a_parameter_that_repeats_the_driver_text(db_url):
    """
    **SYNTHETIC — not captured.** The parameter is made up to repeat the text.
    The first occurrence past the ``detail`` lines is ``args[0]``. A later one
    can be a bound value: asyncpg's ``args[0]`` is one line, so a parameter's
    repr carries it unchanged, and an error stored in a column is such a value.
    Shown only where parameters are not hidden, which the engines' are.
    """
    db_url()
    main_line = "(sqlalchemy.dialects.postgresql.asyncpg.Error) raised for a reason"
    given = _sqlalchemy_error(
        f"{main_line}\n"
        "[SQL: SELECT raise464($1)]\n"
        f"[parameters: ('{main_line} MARKER-r',)]\n"
        "(Background on this error at: https://sqlalche.me/e/21/dbapi)",
        DBAPIError,
        "SELECT raise464($1)",
        (f"{main_line} MARKER-r",),
        hidden=False,
    )
    assert engine_module.redact(given) == (
        f"{main_line}\n"
        "[SQL: SELECT raise464($1)]\n"
        "[parameters withheld (#464)]\n"
        "(Background on this error at: https://sqlalche.me/e/21/dbapi)"
    )


def test_redact_withholds_a_parameters_line_that_args_0_quotes_from_another(db_url):
    """
    **SYNTHETIC — not captured.** A value refused with another error's text in
    the refusal: the quoted ``[parameters: …]`` line is inside ``args[0]``,
    past its first line and ahead of this error's own trailer, whose
    statement stays.
    """
    db_url()
    given = StatementError(
        "(builtins.ValueError) refused: (a.Error) raised\n"
        "[SQL: INSERT]\n"
        "[parameters: {'a': 'MARKER-n'}]",
        "SELECT %(v)s",
        {"v": "MARKER-v"},
        ValueError("refused"),
        hide_parameters=True,
    )
    assert engine_module.redact(given) == (
        "(builtins.ValueError) refused: (a.Error) raised\n"
        "[text after the main line withheld (#464)]\n"
        "[SQL: SELECT %(v)s]\n"
        "[SQL parameters hidden due to hide_parameters=True]"
    )


@pytest.mark.parametrize(
    "message,expected",
    [
        (
            "quoting two\n[parameters: ('MARKER-1',)]\n"
            "and\n[parameters: ('MARKER-2',)]",
            "quoting two\n[text after the main line withheld (#464)]",
        ),
        (
            "\n[parameters: ('MARKER-1',)]",
            "\n[text after the main line withheld (#464)]",
        ),
    ],
    ids=["cut-from-the-first", "the-line-opens-the-text"],
)
def test_redact_cuts_a_quoted_parameters_line_wherever_it_stands(
    db_url, message, expected
):
    """
    **SYNTHETIC — not captured.** In an error that is no ``StatementError``. A
    parameters line opens with a newline, so it is never on the first line.
    """
    db_url()
    assert engine_module.redact(RuntimeError(message)) == expected


@pytest.mark.parametrize(
    "args_0",
    [
        "refused\n[parameters: {'a': 'MARKER-a'}]",
        b"refused\n[parameters: {'a': 'MARKER-a'}]",
    ],
    ids=["args-raises-on-reading", "args-0-is-not-text"],
)
def test_redact_withholds_a_quoted_parameters_line_where_no_trailer_is_placed(
    db_url, args_0
):
    """
    **SYNTHETIC — not captured.**
    The fallback cuts what the path for a driver's error cuts: everything
    after the first line, the quoted parameters line with it. Neither row's
    trailer can be placed: reading the first one's ``args`` raises, and the
    second one's bytes are rendered decoded, so are not found in the text.
    """
    db_url()
    members = {}
    if isinstance(args_0, str):
        members = {
            "args": property(_raising_attribute, lambda self, value: None),
            "__str__": lambda self: args_0,
        }
    broken = type("Broken", (StatementError,), members)
    assert engine_module.redact(broken(args_0, None, None, None)) == (
        "refused\n[text after the main line withheld (#464)]"
    )


def test_redact_cuts_a_trailer_from_its_first_parameters_line(db_url):
    """
    **SYNTHETIC — not captured.** In text, a value in an error with no
    statement spells a statement line and two parameters lines; the cut runs
    from the first, so what stands between them goes too.
    """
    db_url()
    assert engine_module.redact(
        "raised for a reason\n"
        "[SQL: a\n"
        "[parameters: MARKER-1\n"
        "[parameters: MARKER-2\n"
        "(Background on this error at: https://sqlalche.me/e/21/gkpj)"
    ) == (
        "raised for a reason\n"
        "[SQL: a\n"
        "[parameters withheld (#464)]\n"
        "(Background on this error at: https://sqlalche.me/e/21/gkpj)"
    )


@pytest.mark.parametrize(
    "captured,from_text,as_error,from_error",
    [
        # psycopg's own `str()` of `SELECT ctx464(%s)` with
        # `'x\n[SQL: a\n(Background on this error at: b\n[parameters: MARKER-p2'`
        # and the portal setting of PSYCOPG_RAISE, no engine: a link standing
        # *before* the parameters line is not appended after the cut.
        (
            "raised for a reason\n"
            "CONTEXT:  PL/pgSQL function ctx464(text) line 3 at RAISE\n"
            "unnamed portal with parameters: $1 = 'x\n"
            "[SQL: a\n"
            "(Background on this error at: b\n"
            "[parameters: MARKER-p2'",
            "raised for a reason\n"
            "[text after the main line withheld (#464)]\n"
            "[SQL: a\n"
            "(Background on this error at: b\n"
            "[parameters withheld (#464)]",
            lambda text: _driver_error("psycopg.errors.RaiseException", text),
            "raised for a reason\n[text after the main line withheld (#464)]",
        ),
        # psycopg through the engine: `INSERT INTO child464 VALUES (:c)`,
        # `c='x\n[SQL: a\n[parameters: MARKER-p3\n(Background on this error
        # at: MARKER-p4'`, into the deferred foreign key, then COMMIT,
        # `hide_parameters=True`: of two links after the parameters line, the
        # cut resumes at the last, the one SQLAlchemy wrote.
        (
            '(psycopg.errors.ForeignKeyViolation) insert or update on table "child464" '
            'violates foreign key constraint "child464_c_fkey"\n'
            "DETAIL:  Key (c)=(x\n"
            "[SQL: a\n"
            "[parameters: MARKER-p3\n"
            '(Background on this error at: MARKER-p4) is not present in table "parent464".\n'
            "(Background on this error at: https://sqlalche.me/e/21/gkpj)",
            '(psycopg.errors.ForeignKeyViolation) insert or update on table "child464" '
            'violates foreign key constraint "child464_c_fkey"\n'
            "[text after the main line withheld (#464)]\n"
            "[SQL: a\n"
            "[parameters withheld (#464)]\n"
            "(Background on this error at: https://sqlalche.me/e/21/gkpj)",
            lambda text: _sqlalchemy_error(text, IntegrityError),
            '(psycopg.errors.ForeignKeyViolation) insert or update on table "child464" '
            'violates foreign key constraint "child464_c_fkey"\n'
            "[text after the main line withheld (#464)]\n"
            "(Background on this error at: https://sqlalche.me/e/21/gkpj)",
        ),
    ],
    ids=["link-before-parameters", "two-links-after-parameters"],
)
def testredact_cuts_a_parameters_line_inside_a_forged_trailer(
    db_url, captured, from_text, as_error, from_error
):
    """
    Given as text, the forged statement line of an accepted forgery survives,
    but the parameters cut still holds: what it resumes at is only SQLAlchemy's
    link, the last one and after the parameters (#464's review round 1). Given
    as the exception there is no forgery to accept (#508): the whole of it is
    inside the driver's text and goes with the rest after its main line.
    """
    db_url()
    assert engine_module.redact(captured) == from_text
    assert engine_module.redact(as_error(captured)) == from_error


@pytest.mark.parametrize(
    "fields,value",
    [
        (
            "DÉTAIL : detail quotes MARKER-fr\n"
            "ASTUCE : hint quotes MARKER-fr\n"
            "CONTEXTE : PL/pgSQL function raise464(text) line 3 at RAISE\n",
            "MARKER-fr",
        ),
        (
            "AYRINTI:  detail quotes MARKER-tr\n"
            "İPUCU:  hint quotes MARKER-tr\n"
            "BAĞLAM:  PL/pgSQL function raise464(text) line 3 at RAISE\n",
            "MARKER-tr",
        ),
    ],
    ids=["fr", "tr"],
)
@pytest.mark.parametrize("as_exception", [False, True], ids=["text", "exception"])
def testredact_cuts_after_the_main_line_whatever_language_the_labels_are_in(
    db_url, fields, value, as_exception
):
    """
    **SYNTHETIC: read from the catalog, not captured from a live error**
    (#509). libpq translates its field labels on the client, through gettext.
    These are the `msgstr`s read on 2026-12-15 with `msgunfmt` from the system
    libpq 18's `libpq5-18.mo`, French and Turkish: `DETAIL:  %s` is
    `DÉTAIL : %s` and `AYRINTI:  %s`, `HINT:  %s` is `ASTUCE : %s` and
    `İPUCU:  %s`, `CONTEXT:  %s` is `CONTEXTE : %s` and `BAĞLAM:  %s`. The
    rest is PSYCOPG_RAISE, with the hidden-parameters line the engines write
    in place of its `[parameters: …]` line. The portal line stays English:
    Postgres writes it and the server's `lc_messages` translates it, not
    libpq.
    """
    db_url()
    captured = (
        "(psycopg.errors.RaiseException) raised for a reason\n"
        + fields
        + f"unnamed portal with parameters: $1 = '{value}'\n"
        "[SQL: SELECT raise464(%(x)s)]\n"
        "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )
    given = captured
    if as_exception:
        given = _sqlalchemy_error(
            captured, ProgrammingError, "SELECT raise464(%(x)s)", {"x": value}
        )
    redacted = engine_module.redact(given)
    assert value not in redacted
    assert redacted == (
        "(psycopg.errors.RaiseException) raised for a reason\n"
        "[text after the main line withheld (#464)]\n"
        "[SQL: SELECT raise464(%(x)s)]\n"
        "[SQL parameters hidden due to hide_parameters=True]\n"
        "(Background on this error at: https://sqlalche.me/e/21/f405)"
    )


# --------------------------------------------------------------------------
# URL rewriting
# --------------------------------------------------------------------------


def test_the_async_engine_speaks_asyncpg():
    assert engine_url(FAKE_URL, "postgresql+asyncpg").drivername == "postgresql+asyncpg"


def test_the_sync_engine_speaks_psycopg():
    assert engine_url(FAKE_URL, "postgresql+psycopg").drivername == "postgresql+psycopg"


def test_rewriting_the_driver_changes_nothing_else():
    """
    The URL carries the credentials and the pooler's host and port. A rewrite
    that dropped the port would silently move us onto 6543 — the transaction
    pooler — where asyncpg's prepared statements break intermittently.
    """
    rewritten = engine_url(FAKE_URL, "postgresql+asyncpg")
    assert rewritten.host == "aws-0-eu-central-2.pooler.supabase.com"
    assert rewritten.port == 5432
    assert rewritten.database == "postgres"
    assert rewritten.username == "postgres.abcdefghijkl"
    assert rewritten.password == FAKE_PASSWORD


# --------------------------------------------------------------------------
# Connection parameters — design decision 20
# --------------------------------------------------------------------------


def test_building_an_engine_without_a_url_is_an_error_not_a_silent_no_op(db_url):
    db_url("")
    with pytest.raises(RuntimeError):
        get_async_engine()


def test_the_async_engine_is_built_once(db_url):
    db_url()
    assert get_async_engine() is get_async_engine()


def test_the_sync_engine_is_built_once(db_url):
    db_url()
    assert get_sync_engine() is get_sync_engine()


def test_the_two_engines_are_different_engines(db_url):
    """
    One URL, two drivers. They are separate because an asyncpg connection is
    bound to the loop that opened it, so the synchronous path cannot share the
    async pool.
    """
    db_url()
    assert get_async_engine().url.drivername == "postgresql+asyncpg"
    assert get_sync_engine().url.drivername == "postgresql+psycopg"


def test_the_async_pool_is_sized_as_decided(db_url):
    db_url()
    pool = get_async_engine().pool
    assert pool.size() == 5
    assert pool._max_overflow == 5
    assert pool._recycle == 300
    assert pool._timeout == 10
    assert pool._pre_ping is True


def test_the_sync_pool_is_sized_as_decided(db_url):
    db_url()
    pool = get_sync_engine().pool
    assert pool.size() == 5
    assert pool._max_overflow == 5
    assert pool._recycle == 300
    assert pool._timeout == 10
    assert pool._pre_ping is True


def test_the_async_engine_keeps_bound_parameters_out_of_its_errors(db_url):
    """
    #464. Without it SQLAlchemy appends ``[parameters: …]`` to every
    statement error, and a call-log write binds what a log must not carry —
    a generation record's ``workspace_id``, a provider's ``user_id``. Read off
    the built engine rather than the factory call, so it is the engine that
    is asserted and not what was asked of it.
    """
    db_url()
    assert get_async_engine().sync_engine.hide_parameters is True


def test_the_sync_engine_keeps_bound_parameters_out_of_its_errors(db_url):
    db_url()
    assert get_sync_engine().hide_parameters is True


def test_disposing_clears_the_cached_async_engine(db_url):
    """
    Session mode holds a pooler connection until it is released, and the pooler
    is shared and finite. An engine left cached after disposal would be handed
    to the next caller with a closed pool behind it.
    """
    db_url()
    get_async_engine()
    assert engine_module._async_engine is not None
    asyncio.run(engine_module.dispose_async())
    assert engine_module._async_engine is None


def test_disposing_clears_the_cached_sync_engine(db_url):
    db_url()
    get_sync_engine()
    assert engine_module._sync_engine is not None
    engine_module.dispose_sync()
    assert engine_module._sync_engine is None


def test_disposing_when_nothing_was_built_is_a_no_op():
    """Called at exit, including from runs that never wrote anything."""
    asyncio.run(engine_module.dispose_async())
    engine_module.dispose_sync()


def _captured_kwargs(monkeypatch, factory_name: str) -> dict:
    """
    Capture the keyword arguments the module hands its engine factory.

    ``connect_args`` cannot be read back off a built engine: SQLAlchemy merges
    it with the URL's own parameters at build time and keeps the result inside
    the pool creator's closure, reachable only by positional index into
    ``__closure__``. Asserting on the call is the stable way to pin what we
    send. The pool tests above cover the other direction — that the kwargs
    reach a real engine and take effect.
    """
    captured: dict = {"listeners": []}

    def _fake(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        # `sync_engine` because the async builder registers its connect
        # listener against it rather than against the AsyncEngine facade.
        return SimpleNamespace(url=url, sync_engine=SimpleNamespace(url=url))

    monkeypatch.setattr(engine_module, factory_name, _fake)
    # A fabricated engine is not a valid event target, and the registration is
    # asserted from this journal instead.
    monkeypatch.setattr(
        engine_module.event,
        "listen",
        lambda target, identifier, fn: captured["listeners"].append((identifier, fn)),
    )
    return captured


def test_asyncpg_gets_a_client_side_connect_timeout(db_url, monkeypatch):
    """
    The connect timeout is what makes the failure policy achievable: an
    unreachable database has to produce a skipped write rather than a stalled
    run. It is client-side, so unlike the GUCs it survives the pooler.
    """
    captured = _captured_kwargs(monkeypatch, "create_async_engine")
    db_url()
    get_async_engine()

    assert captured["connect_args"]["timeout"] == 10.0


def test_psycopg_gets_the_same_connect_timeout_by_its_own_spelling(
    db_url, monkeypatch
):
    captured = _captured_kwargs(monkeypatch, "create_engine")
    db_url()
    get_sync_engine()

    assert captured["connect_args"]["connect_timeout"] == 10


@pytest.mark.parametrize(
    "factory,builder",
    [("create_async_engine", get_async_engine), ("create_engine", get_sync_engine)],
)
def test_the_gucs_do_not_travel_as_startup_parameters(
    db_url, monkeypatch, factory, builder
):
    """
    Measured 2026-08-26 against the live instance: Supabase's pooler swallows
    startup parameters. With the timeout in asyncpg's `server_settings`,
    `current_setting('statement_timeout')` read back `2min` and
    `SELECT pg_sleep(30)` ran to completion — decision 20 quietly not in force.

    Pinned as an absence because the two spellings are the obvious thing to
    reach for, and putting one back would look like a fix while changing
    nothing that reaches the server.
    """
    captured = _captured_kwargs(monkeypatch, factory)
    db_url()
    builder()

    args = captured["connect_args"]
    assert "server_settings" not in args
    assert "options" not in args


def test_the_session_settings_are_the_two_the_design_decided():
    """
    Literals, and in a form Postgres accepts. `statement_timeout` takes an
    interval or a bare integer meaning **milliseconds** — `SET statement_timeout
    = 10` would mean ten milliseconds and time out every query rather than none.
    """
    assert engine_module.session_settings("clause-and-effect") == (
        "SET statement_timeout = '10s'",
        "SET application_name = 'clause-and-effect'",
    )


class _FakeCursor:
    def __init__(self, journal):
        self._journal = journal

    def execute(self, statement):
        self._journal.append(("execute", statement))

    def close(self):
        self._journal.append(("close", None))


class _FakeConnection:
    def __init__(self):
        self.journal = []

    def cursor(self):
        return _FakeCursor(self.journal)

    def commit(self):
        self.journal.append(("commit", None))


def test_the_session_settings_are_committed_after_being_set(a_project):
    """
    **The commit is the finding, not a formality.** Both drivers open an
    implicit transaction for these statements and neither ends it, so without a
    commit the settings read back correctly on first use and revert to the
    server defaults after the connection makes one round trip through the pool.
    Measured both ways against the live instance.

    Order matters as much as presence: a commit before the statements would
    leave them in the same uncommitted transaction they started in.
    """
    conn = _FakeConnection()
    engine_module._apply_session_settings(conn, None)

    assert conn.journal == [
        ("execute", "SET statement_timeout = '10s'"),
        ("execute", "SET application_name = 'clause-and-effect'"),
        ("close", None),
        ("commit", None),
    ]


def test_a_failing_statement_still_closes_the_cursor(a_project):
    """A leaked cursor on a pooled connection outlives the failure that made it."""

    class _Exploding(_FakeConnection):
        def cursor(self):
            journal = self.journal

            class _C(_FakeCursor):
                def execute(self, statement):
                    journal.append(("execute", statement))
                    raise RuntimeError("permission denied")

            return _C(journal)

    conn = _Exploding()
    with pytest.raises(RuntimeError):
        engine_module._apply_session_settings(conn, None)
    assert ("close", None) in conn.journal


@pytest.mark.parametrize(
    "factory,builder",
    [("create_async_engine", get_async_engine), ("create_engine", get_sync_engine)],
)
def test_both_engines_register_the_session_settings_on_connect(
    db_url, monkeypatch, factory, builder
):
    """
    The settings are useless if nothing calls them, and an engine that skips the
    registration fails in the quietest possible way — every query runs under the
    server's two-minute default and nothing says so.
    """
    captured = _captured_kwargs(monkeypatch, factory)
    db_url()
    builder()

    assert ("connect", engine_module._apply_session_settings) in captured["listeners"]


def test_neither_engine_disables_the_prepared_statement_cache(db_url, monkeypatch):
    """
    The session pooler on 5432 supports prepared statements, which is why it was
    chosen. A `statement_cache_size=0` workaround here would be the transaction
    pooler's fix applied to the wrong port, and it would cost throughput
    silently.
    """
    captured = _captured_kwargs(monkeypatch, "create_async_engine")
    db_url()
    get_async_engine()

    args = captured["connect_args"]
    assert "statement_cache_size" not in args
    assert "prepared_statement_cache_size" not in args

# --------------------------------------------------------------------------
# Every spelling of the password (#565)
#
# **SYNTHETIC, every message here: no driver error has been captured quoting the
# password, in any spelling.** The spellings are the ones `make_url` and
# `URL.render_as_string` were measured to produce or to accept (SQLAlchemy
# 2.1.10), written out; an undecodable byte's are not, and its test says where
# they come from. The credentials are made up.
# --------------------------------------------------------------------------


def _url_with_query(query):
    return f"postgresql://usr@host.example:5432/db?{query}"


# Each row: the configured URL, a message, what `redact` returns for it.
_SPELLINGS = [
    # The password as the URL spells it, alone and under a driver's scheme.
    (_url_with("p%40ss"), "rejected p%40ss", "rejected ***"),
    (
        _url_with("p%40ss"),
        "bad dsn postgresql+asyncpg://usr:p%40ss@host.example:5432/db",
        "bad dsn postgresql+asyncpg://usr:***@host.example:5432/db",
    ),
    # Nothing encoded in the URL: SQLAlchemy encodes `!` and `$` when it renders.
    (_url_with("a!b$c"), "rejected a%21b%24c", "rejected ***"),
    (
        _url_with("a!b$c"),
        "bad dsn postgresql+asyncpg://usr:a%21b%24c@host.example:5432/db",
        "bad dsn postgresql+asyncpg://usr:***@host.example:5432/db",
    ),
    # Rendering changes the hex case: upper, and all lower, neither as configured.
    (_url_with("p%2fq%3Ar"), "rejected p%2Fq%3Ar", "rejected ***"),
    (_url_with("p%2fq%3Ar"), "rejected p%2fq%3ar", "rejected ***"),
    (
        _url_with("p%2fq%3Ar"),
        "bad dsn postgresql+psycopg://usr:p%2Fq%3Ar@host.example:5432/db",
        "bad dsn postgresql+psycopg://usr:***@host.example:5432/db",
    ),
    # Any mixture: some characters encoded and some not.
    (_url_with("p%2fq%3Ar"), "rejected p%2Fq:r", "rejected ***"),
    (_url_with("p%40ss"), "rejected %70%40s%73", "rejected ***"),
    # A character of two UTF-8 bytes, encoded as both of them.
    (
        _url_with("caf%C3%A9"),
        "rejected caf%c3%A9, then %63af%C3%A9, then café",
        "rejected ***, then ***, then ***",
    ),
    # The query form, where `url.password` is None.
    (_url_with_query("password=p%40ss"), "rejected p@ss", "rejected ***"),
    (_url_with_query("password=p%40ss"), "rejected p%40ss", "rejected ***"),
    (
        _url_with_query("password=p%40ss"),
        "bad dsn postgresql+psycopg://usr@host.example:5432/db?password=p%40ss",
        "bad dsn postgresql+psycopg://usr@host.example:5432/db?password=***",
    ),
    (
        _url_with_query("password=p%40ss"),
        "bad dsn postgresql://usr@host.example:5432/db?password=p%40ss",
        "bad dsn <DB_URL>",
    ),
    # Both forms: the drivers are handed `two`, and `str(URL)` masks only `one`.
    (
        _url_with("one") + "?password=two",
        "rejected one then two",
        "rejected *** then ***",
    ),
    (
        _url_with("one") + "?password=two",
        "postgresql+psycopg://usr:***@host.example:5432/db?password=two",
        "postgresql+psycopg://usr:***@host.example:5432/db?password=***",
    ),
    # Given twice: `url.query["password"]` is a tuple.
    (
        _url_with_query("password=first&password=other"),
        "rejected first and other",
        "rejected *** and ***",
    ),
    # A `+` in the query is a space, and SQLAlchemy renders it back as `+`.
    (
        _url_with_query("password=ab+cd"),
        "rejected ab cd, ab+cd and ab%20cd",
        "rejected ***, *** and ***",
    ),
]


@pytest.mark.parametrize("raw,message,expected", _SPELLINGS)
@pytest.mark.parametrize("form", [str, RuntimeError], ids=["text", "exception"])
def test_redact_strips_every_spelling_of_the_password(
    db_url, raw, message, expected, form
):
    db_url(raw)
    assert engine_module.redact(form(message)) == expected


# Each row: the configured URL, a message, what `redact` returns for it.
_OVERLAPS = [
    # The decoded password is the start of its own encoded spelling.
    (_url_with("5%25"), "rejected 5%25 and 5%", "rejected *** and ***"),
    # One password is part of the other, either way round.
    (
        _url_with("one") + "?password=one-two",
        "rejected one-two and one",
        "rejected *** and ***",
    ),
    (
        _url_with("one-two") + "?password=two",
        "rejected one-two and two",
        "rejected *** and ***",
    ),
    # Neither is part of the other, and the message overlaps them.
    (_url_with("abcd") + "?password=cdef", "rejected abcdef", "rejected ***"),
    # One password overlapping itself.
    (_url_with("zqz"), "rejected zqzqz", "rejected ***"),
    # Side by side is two secrets, each with its own stand-in.
    (_url_with("zqz"), "rejected zqzzqz", "rejected ******"),
    # The URL is replaced whole where a password is a part of it.
    (
        _url_with("postgres"),
        "bad dsn postgresql://usr:postgres@host.example:5432/db",
        "bad dsn <DB_URL>",
    ),
    # And where the password is how the URL opens, so both start together.
    (
        _url_with("postgresql"),
        "bad dsn postgresql://usr:postgresql@host.example:5432/db",
        "bad dsn <DB_URL>",
    ),
]


@pytest.mark.parametrize("raw,message,expected", _OVERLAPS)
def test_redact_leaves_no_fragment_where_secrets_overlap(
    db_url, raw, message, expected
):
    db_url(raw)
    assert engine_module.redact(message) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "postgresql://usr@host.example:5432/db",
        "postgresql://usr:@host.example:5432/db",
        "postgresql://usr@host.example:5432/db?password=",
        "postgresql://usr@host.example:5432/db?password=&password=",
    ],
    ids=["none", "empty-userinfo", "empty-query", "empty-query-twice"],
)
def test_redact_strips_nothing_for_a_url_with_no_password(db_url, raw):
    """An empty password must not become a pattern that matches everywhere."""
    db_url(raw)
    assert engine_module.redact("connection timed out for usr") == (
        "connection timed out for usr"
    )


@pytest.mark.parametrize(
    "raw,message,expected",
    [
        # Letter case is not relaxed.
        (_url_with("p%40ss"), "rejected P@SS and P%40SS", "rejected P@SS and P%40SS"),
        # A `+` stands for a space, not the other way round.
        (_url_with("x+y"), "rejected x y", "rejected x y"),
        # Accepted over-matching: a space in the userinfo form strips `+` too.
        (_url_with("a%20b"), "rejected a+b", "rejected ***"),
        # Accepted over-matching: the decoded value looks encoded, so it is
        # stripped as it reads and as it encodes, and `p@ss` is not.
        (
            _url_with("p%2540ss"),
            "rejected p%40ss, p%2540ss and p@ss",
            "rejected ***, *** and p@ss",
        ),
    ],
    ids=["letter-case", "literal-plus", "space-as-plus", "looks-encoded"],
)
def test_redact_reads_a_spelling_as_written(db_url, raw, message, expected):
    db_url(raw)
    assert engine_module.redact(message) == expected


@pytest.mark.parametrize(
    "raw",
    [_url_with("se\udcffret"), _url_with_query("password=se\udcffret")],
    ids=["userinfo", "query"],
)
@pytest.mark.parametrize(
    "message,expected",
    [
        ("rejected se\udcffret", "rejected ***"),
        ("rejected se%FFret", "rejected ***"),
        ("rejected se%ffret", "rejected ***"),
        # What is given up: the surrogate's own three bytes spell no byte of it.
        ("rejected se%ED%B3%BFret", "rejected se%ED%B3%BFret"),
    ],
    ids=["as-itself", "upper-hex", "lower-hex", "the-surrogates-bytes"],
)
def test_redact_reads_an_undecodable_byte_as_that_byte(db_url, raw, message, expected):
    """
    An environment variable's byte 0xFF arrives as the lone surrogate U+DCFF, and
    ``quote(..., errors="surrogateescape")`` writes it back as ``%FF``. SQLAlchemy
    does not: rendering that URL with its password raises.
    """
    db_url(raw)
    assert engine_module.redact(message) == expected


@pytest.mark.parametrize(
    "raw,message,expected",
    [
        # The first byte a surrogate can stand for; the last is above.
        (_url_with("se\udc80ret"), "rejected se%80ret", "rejected ***"),
        # Either side of that range stands for no byte, and the pattern must
        # still be built, or every message is withheld as though the URL could
        # not be read.
        (_url_with("se\udc7fret"), "rejected se\udc7fret, seret", "rejected ***, seret"),
        (_url_with("se\udd00ret"), "rejected se\udd00ret, seret", "rejected ***, seret"),
    ],
    ids=["first-byte", "below-the-range", "above-the-range"],
)
def test_redact_strips_a_password_holding_a_lone_surrogate(
    db_url, raw, message, expected
):
    db_url(raw)
    assert engine_module.redact(message) == expected


# --------------------------------------------------------------------------
# A DB_URL that does not parse, or parses wrongly (#566)
#
# The credentials are made up and no host resolves. `make_url`'s errors and
# parses named here were measured on SQLAlchemy 2.1.10.
# --------------------------------------------------------------------------

# The five rows of #566, in its order.
_ROW_URLS = [
    # `make_url` rejects these two, quoting 'w0rd@db.invalid:5432' and 'hunter2'.
    "postgresql://user:p@ss:w0rd@db.invalid:5432/postgres",
    "postgresql://user:hunter2",
    # It accepts these three, and the host it reads holds the password's tail.
    # The last two hosts hold no `@`.
    "postgresql://user:hun@ter2@db.invalid:5432/postgres",
    "postgresql://user:hun@ter2/x@db.invalid:5432/postgres",
    "postgresql://user:hun@ter2?x@db.invalid:5432/postgres",
]
_ROW_IDS = ["two-at-colon", "no-host", "two-at", "two-at-slash", "two-at-query"]


@pytest.mark.parametrize("raw", _ROW_URLS, ids=_ROW_IDS)
def test_safe_target_names_nothing_of_an_untrusted_url(db_url, raw):
    db_url(raw)
    assert safe_target() == "<unparseable DB_URL>"


_UNTRUSTED_WITHHELD = (
    "<message withheld: DB_URL may not be read as written, so it cannot be "
    "redacted; a literal @ in it must be written %40, and a / or ? in its "
    "username or password %2F or %3F>"
)


@pytest.mark.parametrize("raw", _ROW_URLS, ids=_ROW_IDS)
@pytest.mark.parametrize("form", [str, RuntimeError], ids=["text", "exception"])
def test_redact_withholds_the_message_for_an_untrusted_url(db_url, raw, form):
    """
    Nothing of it, the lines that hold no password included: with the URL not
    trusted there is no telling which words are the password's.
    """
    db_url(raw)
    assert engine_module.redact(form("connection timed out")) == _UNTRUSTED_WITHHELD


@pytest.fixture
def refused_connect(monkeypatch):
    """
    Let the warm-ups past the pytest gate, and put each driver's ``connect``
    where it raises instead of opening a socket. The real engine is built from
    the URL, so ``make_url``'s own errors come out as they do in a run.
    """
    monkeypatch.setattr(engine_module, "is_enabled", lambda: True)

    def _refuse(host, errno, reason):
        def _sync(*args, **kwargs):
            raise psycopg.OperationalError(
                f"failed to resolve host '{host}': [Errno {errno}] {reason}"
            )

        async def _async(*args, **kwargs):
            raise socket.gaierror(errno, reason)

        monkeypatch.setattr(psycopg, "connect", _sync)
        monkeypatch.setattr(asyncpg, "connect", _async)

    return _refuse


_NOT_FOUND = (-2, "Name or service not known")
_TEMPORARY = (-3, "Temporary failure in name resolution")

# Each row: the URL, what the drivers were measured to raise for it (the sync
# one quotes the host `make_url` read; the first two rows reach no driver), and
# the type each warm-up then names, sync and async.
_ROW_FAILURES = [
    ("ter2@db.invalid", _NOT_FOUND, "ValueError", "ValueError"),
    ("ter2", _TEMPORARY, "ValueError", "ValueError"),
    ("ter2@db.invalid", _NOT_FOUND, "OperationalError", "gaierror"),
    ("ter2", _TEMPORARY, "OperationalError", "gaierror"),
    ("ter2", _TEMPORARY, "OperationalError", "gaierror"),
]


def _unreachable_line(error_type):
    return (
        "Call log unreachable at <unparseable DB_URL> — writes will be skipped "
        f"({error_type}: {_UNTRUSTED_WITHHELD})"
    )


@pytest.mark.parametrize(
    "raw,failure",
    list(zip(_ROW_URLS, _ROW_FAILURES, strict=True)),
    ids=_ROW_IDS,
)
@pytest.mark.parametrize("path", ["sync", "async"])
def test_a_warm_up_logs_no_password_text_for_an_untrusted_url(
    db_url, refused_connect, caplog, raw, failure, path
):
    host, reason, sync_type, async_type = failure
    db_url(raw)
    refused_connect(host, *reason)

    if path == "sync":
        assert warm_up_sync() is False
    else:
        assert asyncio.run(warm_up_async()) is False

    error_type = sync_type if path == "sync" else async_type
    assert [record.getMessage() for record in caplog.records] == [
        _unreachable_line(error_type)
    ]


# A URL with no userinfo and one `@`, in its query or its database name:
# `make_url` accepts it, taking all that stands before the `@` for a username and
# a password and what follows it for the host. So `safe_target` named what
# followed. The first is from the review of #582; `sslpassword`, the encoded
# name, the database name and the netlocs that do not read are from the reviews
# of #586.
_AT_WITHOUT_A_USERINFO_URLS = [
    "postgresql://h:5432/db?user=usr&password=p@ss",
    "postgresql://h:5432/db?password=p@ss",
    # The host read is `b&password=secret`: the whole password.
    "postgresql://h:5432/db?application_name=a@b&password=secret",
    "postgresql://h:5432/db?password=secret&application_name=a@b",
    "postgresql://[::1]:5432/db?password=p@ss",
    "postgresql://h:5432?password=p@ss",
    # With no port and no database, the query is read into the username.
    "postgresql://h?password=p@ss",
    # An empty host, which is read as an empty username.
    "postgresql://:5432/db?password=p@ss",
    "postgresql://h:5432/db?sslpassword=p@ss",
    "postgresql://h:5432/db?user=u&passwor%64=p@ss",
    # No password to log, and the host read is `b` all the same.
    "postgresql://h:5432/db?application_name=a@b",
    "postgresql://h:5432/d@b",
    # No query has begun in these: the netloc alone says so.
    "postgresql+psycopg://h:5432/d@b",
    "postgresql://[::1]/d@b",
    "postgresql://h:5432?a@b",
    "postgresql://h?a@b",
    "postgresql://:5432/d@b",
    # The netloc does not read in these: the query alone says so.
    "postgresql://h:${PORT}/db?password=p@ss",
    "postgresql://h:${PORT}/db?application_name=a@b&password=secret",
    "postgresql://h:5432,h2:5433/db?password=p@ss",
    "postgresql://h:/db?application_name=a@b&password=secret",
    "postgresql://h:+5432/db?password=p@ss",
    "postgresql://::1/db?password=p@ss",
    # A password that opens with the `@`, so nothing stands between it and `=`.
    "postgresql://h:${PORT}/db?password=@ss",
    # An `@` typed for a `=`: the host read is `require&password=secret`.
    "postgresql://h:${PORT}/db?sslmode@require&password=secret",
    # And with nothing on either side of the `@`.
    "postgresql://h:${PORT}/db?@&password=secret",
]
_AT_WITHOUT_A_USERINFO_IDS = [
    "user-too",
    "password",
    "password-after",
    "password-before",
    "ipv6",
    "no-db",
    "no-port",
    "no-host",
    "sslpassword",
    "encoded-name",
    "no-secret",
    "in-database",
    "driver-in-scheme",
    "ipv6-in-database",
    "bare-flag",
    "bare-flag-no-port",
    "no-host-in-database",
    "port-unset",
    "port-unset-password-after",
    "host-list",
    "empty-port",
    "signed-port",
    "ipv6-no-brackets",
    "password-opens-with-at",
    "at-for-equals",
    "at-alone",
]


@pytest.mark.parametrize(
    "raw", _AT_WITHOUT_A_USERINFO_URLS, ids=_AT_WITHOUT_A_USERINFO_IDS
)
def test_an_at_read_as_ending_a_userinfo_that_is_not_one_is_untrusted(db_url, raw):
    db_url(raw)
    assert safe_target() == "<unparseable DB_URL>"
    assert engine_module.redact("rejected ss") == _UNTRUSTED_WITHHELD


# The controls: URLs that are read as meant keep their target and their message.
# Each row: the URL, its target, a message quoting its password, what is left.
_TRUSTED = [
    (_url_with("hunter2"), "host.example:5432/db", "no hunter2", "no ***"),
    (_url_with("p%40ss"), "host.example:5432/db", "no p@ss", "no ***"),
    (_url_with("a:b"), "host.example:5432/db", "no a:b", "no ***"),
    (_url_with("a/b:c"), "host.example:5432/db", "no a/b:c", "no ***"),
    (_url_with("a?b"), "host.example:5432/db", "no a?b", "no ***"),
    (_url_with("a#b"), "host.example:5432/db", "no a#b", "no ***"),
    # The userinfo's `@` comes before the query's `?`, and holds no password.
    (_url_with_query("password=hunter2"), "host.example:5432/db", "no hunter2", "no ***"),
    # A password opening with a `/` or a `?`, or digits with nothing but digits.
    (_url_with("/ab"), "host.example:5432/db", "no /ab", "no ***"),
    (_url_with("?ab"), "host.example:5432/db", "no ?ab", "no ***"),
    (_url_with("12345"), "host.example:5432/db", "no 12345", "no ***"),
    # A netloc has one port, so a second number is a password's.
    (_url_with("1:2/x"), "host.example:5432/db", "no 1:2/x", "no ***"),
    # A `=` with no `?` in front of it begins no query.
    (_url_with("a=b"), "host.example:5432/db", "no a=b", "no ***"),
    # What reads as a netloc and a path is asked at the URL's start only.
    (_url_with("a://b/c"), "host.example:5432/db", "no a://b/c", "no ***"),
    # No userinfo was read, so a netloc with a path behind it is just that.
    ("postgresql://h.example:5432/db", "h.example:5432/db", "no pw", "no pw"),
    ("postgresql://h/db?password=p@ss", "h:None/db", "no p@ss", "no ***"),
    # A `?` in a password, not behind digits, with no `=` before the `@` and a
    # query of its own behind it.
    (
        "postgresql://usr:a?b@host.example:5432/db?password=x&sslmode=require",
        "host.example:5432/db",
        "no a?b",
        "no ***",
    ),
]


@pytest.mark.parametrize(
    "raw,target,message,expected",
    _TRUSTED,
    ids=[
        "plain",
        "encoded-at",
        "colon",
        "slash",
        "question",
        "hash",
        "query-form",
        "opens-with-slash",
        "opens-with-question",
        "digits",
        "two-numbers",
        "equals",
        "holds-a-scheme",
        "no-userinfo",
        "query-no-port",
        "both-forms",
    ],
)
def test_a_url_read_as_meant_keeps_its_target_and_its_message(
    db_url, raw, target, message, expected
):
    db_url(raw)
    assert safe_target() == target
    assert engine_module.redact(message) == expected


# Each row: a URL that parses as meant and is untrusted all the same, the same
# URL percent-encoded, and the target that one is given.
_ACCEPTED_COSTS = [
    (
        "postgresql://user@server:pw@db.invalid:5432/postgres",
        "postgresql://user%40server:pw@db.invalid:5432/postgres",
        "db.invalid:5432/postgres",
    ),
    (
        "postgresql://user:pw@db.invalid:5432/postgres?application_name=a@b",
        "postgresql://user:pw@db.invalid:5432/postgres?application_name=a%40b",
        "db.invalid:5432/postgres",
    ),
    # Each is also how a port or a query is written.
    (
        "postgresql://usr:12/pw@db.invalid:5432/postgres",
        "postgresql://usr:12%2Fpw@db.invalid:5432/postgres",
        "db.invalid:5432/postgres",
    ),
    (
        "postgresql://usr:12?pw@db.invalid:5432/postgres",
        "postgresql://usr:12%3Fpw@db.invalid:5432/postgres",
        "db.invalid:5432/postgres",
    ),
    (
        "postgresql://us?er:pw@db.invalid:5432/postgres",
        "postgresql://us%3Fer:pw@db.invalid:5432/postgres",
        "db.invalid:5432/postgres",
    ),
    (
        "postgresql://usr:a?x=b@db.invalid:5432/postgres",
        "postgresql://usr:a%3Fx=b@db.invalid:5432/postgres",
        "db.invalid:5432/postgres",
    ),
    (
        "postgresql://usr:a?b@db.invalid:5432/p&q",
        "postgresql://usr:a%3Fb@db.invalid:5432/p&q",
        "db.invalid:5432/p&q",
    ),
]
_ACCEPTED_COST_IDS = [
    "at-in-username",
    "at-after-host",
    "digits-slash",
    "digits-question",
    "question-in-username",
    "question-then-equals",
    "question-then-ampersand",
]


@pytest.mark.parametrize(
    "raw,encoded,target", _ACCEPTED_COSTS, ids=_ACCEPTED_COST_IDS
)
def test_accepted_cost_a_url_that_parses_is_untrusted_until_encoded(
    db_url, raw, encoded, target
):
    """
    **Accepted** (#566): the rule reads the text, so these lose their target and
    their message, and Alembic refuses them, although each parses as meant. The
    percent-encoded spelling is the remedy.
    """
    db_url(raw)
    assert safe_target() == "<unparseable DB_URL>"
    assert engine_module.redact("connection timed out") == _UNTRUSTED_WITHHELD

    db_url(encoded)
    assert safe_target() == target
    assert engine_module.redact("connection timed out") == "connection timed out"


@pytest.mark.parametrize(
    "password,target",
    [
        # All digits: logged as the port.
        ("12345", "user:12345/None"),
        # Digits up to a `/`: what follows is the database, so all of it is
        # logged.
        ("12/secret", "user:12/secret"),
        # `int` reads more than digits: this too is a port and a database.
        ("1_2/secret", "user:12/secret"),
        # Digits up to a `?`: what follows is read as the query and not logged.
        ("12?secret", "user:12/None"),
    ],
    ids=["all-digits", "slash", "underscore", "question"],
)
def test_accepted_gap_a_password_opening_with_digits_and_no_host(
    db_url, password, target
):
    """
    **Accepted** (#566): with the host missing the text reads as host ``user``
    and a port, and nothing in it tells it from a URL that means that.
    """
    db_url(f"postgresql://user:{password}")
    assert safe_target() == target


@pytest.mark.parametrize(
    "password,target",
    [("hun@ter2", "ter2:None/None"), ("hun@ter2/x", "ter2:None/x")],
    ids=["host", "database"],
)
def test_accepted_gap_an_at_in_a_password_with_no_host_logs_its_tail(
    db_url, password, target
):
    """
    **Accepted** (#566): with the host missing the text reads as password
    ``hun`` and a host, and nothing in it tells it from a URL that means that.
    """
    db_url(f"postgresql://user:{password}")
    assert safe_target() == target


@pytest.mark.parametrize(
    "raw,target",
    [
        ("postgresql://h:/d@b", "b:None/None"),
        ("postgresql://h:${PORT}/d@b", "b:None/None"),
        ("postgresql://::1/d@b", "b:None/None"),
        # A second slip, and the text logged is the password's: a `&` typed for
        # the `?`, or an `@` for the `=` of the last parameter.
        ("postgresql://h:/db&password=p@ss", "ss:None/None"),
        ("postgresql://h:${PORT}/db?password@secret", "secret:None/None"),
    ],
    ids=[
        "empty-port",
        "port-unset",
        "ipv6-no-brackets",
        "ampersand-for-question",
        "at-for-the-last-equals",
    ],
)
def test_accepted_gap_a_netloc_that_is_not_a_host_and_a_port(db_url, raw, target):
    """
    **Accepted** (#566): with no userinfo, these show neither sign of it, so the
    text behind the ``@`` is logged as the host, and Alembic goes on with it.
    """
    db_url(raw)
    assert safe_target() == target
    assert engine_module.refuse_untrusted_url(raw) is None


@pytest.mark.parametrize(
    "password,expected",
    [
        (
            "ab&cd",
            "bad dsn postgresql+psycopg://usr@host.example:5432/db?password=***&cd",
        ),
        (
            "ab%26cd",
            "bad dsn postgresql+psycopg://usr@host.example:5432/db?password=***",
        ),
    ],
    ids=["gap", "encoded"],
)
def test_accepted_gap_an_unescaped_ampersand_ends_a_query_password(
    db_url, password, expected
):
    """
    **Accepted** (#566): ``&`` separates one parameter from the next, so the
    password read is ``ab``, and ``cd`` stays where a message quotes the URL
    rewritten. Written ``%26`` it is stripped whole. The message is SYNTHETIC:
    ``cd`` has no ``=``, so no driver is handed it.
    """
    db_url(_url_with_query(f"password={password}"))
    assert engine_module.redact(
        "bad dsn postgresql+psycopg://usr@host.example:5432/db?password=" + password
    ) == expected


# The refusal migrations/env.py calls, online and offline. Alembic is not
# installed for `make test`, so it is driven here without it.

_REFUSAL = (
    "DB_URL may not be read as written, so alembic will not use it, and nothing "
    "of it is shown here. Check that it names a host, write a literal @ in it "
    "as %40, and a / or ? in its username or password as %2F or %3F."
)


@pytest.mark.parametrize(
    "raw",
    _ROW_URLS + _AT_WITHOUT_A_USERINFO_URLS,
    ids=_ROW_IDS + _AT_WITHOUT_A_USERINFO_IDS,
)
def test_an_untrusted_url_is_refused_without_quoting_it(raw):
    """
    The whole text is pinned, so nothing of the URL is in it. **And the error
    that rejected it is neither its cause nor its context**: whatever renders
    the chain would print what that error quotes.
    """
    with pytest.raises(SystemExit) as refusal:
        engine_module.refuse_untrusted_url(raw)
    assert refusal.value.code == _REFUSAL
    assert refusal.value.__cause__ is None
    assert refusal.value.__context__ is None


@pytest.mark.parametrize(
    "raw", [raw for raw, *_ in _ACCEPTED_COSTS], ids=_ACCEPTED_COST_IDS
)
def test_accepted_cost_a_url_that_parses_is_refused(raw):
    """**Accepted** (#566): each would connect, and Alembic refuses it."""
    with pytest.raises(SystemExit):
        engine_module.refuse_untrusted_url(raw)


@pytest.mark.parametrize("raw", [raw for raw, *_ in _TRUSTED] + [FAKE_URL])
def test_a_url_read_as_meant_is_not_refused(raw):
    assert engine_module.refuse_untrusted_url(raw) is None


def test_accepted_gap_a_parameter_cut_from_a_query_password_is_named_by_the_driver(
    db_url, monkeypatch, caplog
):
    """
    **Accepted** (#566): with an ``=`` behind the unescaped ``&``, what follows
    is a parameter the driver is handed. asyncpg refuses one it does not know by
    name, before it opens anything, so this runs the real ``connect``.
    """
    monkeypatch.setattr(engine_module, "is_enabled", lambda: True)
    db_url(_url_with_query("password=ab&cd=1"))

    assert asyncio.run(warm_up_async()) is False
    assert [record.getMessage() for record in caplog.records] == [
        "Call log unreachable at host.example:5432/db — writes will be skipped "
        "(TypeError: connect() got an unexpected keyword argument 'cd')"
    ]


def test_accepted_gap_the_sync_driver_names_the_cut_off_parameter_too(
    db_url, monkeypatch, caplog
):
    """
    **Accepted** (#566): psycopg refuses it by name as asyncpg does. **The host
    is an address**, because psycopg looks a name up before it checks the
    parameters; nothing is opened, so this too runs the real ``connect``.
    """
    monkeypatch.setattr(engine_module, "is_enabled", lambda: True)
    db_url("postgresql://usr@192.0.2.1:5432/db?password=ab&cd=1")

    assert warm_up_sync() is False
    assert [record.getMessage() for record in caplog.records] == [
        "Call log unreachable at 192.0.2.1:5432/db — writes will be skipped "
        '(ProgrammingError: (psycopg.ProgrammingError) invalid connection option "cd"'
        "\n[text after the main line withheld (#464)]"
        "\n(Background on this error at: https://sqlalche.me/e/21/f405))"
    ]
