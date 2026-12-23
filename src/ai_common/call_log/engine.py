"""
Engines, session factories, and the ``DB_URL`` gate.

One URL, two engines, and the reason is not symmetry. An asyncpg connection is
bound to the event loop that opened it, so a synchronous caller cannot borrow
the async pool by wrapping each write in ``asyncio.run()`` — the second call
would find the pool holding connections belonging to a loop that has closed.
The judge path is ``async`` (every probe is a single ``asyncio.run(main())``)
and gets asyncpg; the product path is synchronous (``Generator.generate()``
through ``llm_call_sync()``, ``ComplianceAgent.ask()``) and gets psycopg.
**Only one of them is ever built in a given process**, because both are built lazily and no entry point today mixes
the two. One exception is accepted rather than guarded: the socket patch writes
through the engine that matches the client it intercepts, so a process that
sends through both an ``httpx.AsyncClient`` and an ``httpx.Client`` builds both.
:mod:`ai_common.call_log.capture.socket_patch` says why that is accepted.

The alternative — one engine on a dedicated background loop, with synchronous
callers blocking on ``run_coroutine_threadsafe`` — was considered and not taken.
It saves a dependency and costs a thread whose shutdown has to be right.

**Nothing here decides whether a failure is fatal**, save
:func:`refuse_untrusted_url`, which stops a migration. These functions build,
connect and report; the failure policy of design §Failure policy — catch, never
raise into a judged call, never fail silently — belongs to the repository layer
above. What this module guarantees is that the failure arrives *fast*, which is
what makes that policy achievable: every timeout below exists so that an
unreachable database produces a skipped write rather than a stalled run.

The timeouts and pool sizes are design decision 20, restated here so the
numbers have their reasons attached rather than looking arbitrary:

- **Connect 10s, not 5.** A scale-to-zero Supabase instance takes seconds to
  wake, and a 5-second budget turns a cold start into a failed write.
- **Statement 10s**, set as a server-side GUC rather than a client-side
  cancel, so the server stops working on it too — but applied **after** the
  connection is open rather than as a startup parameter, because the pooler
  swallows startup parameters. See :func:`session_settings`.
- **Pool 5 + 5 overflow, not ``NullPool``.** In the *session* pooler on 5432 a
  pooler connection is held for the session's duration, so opening and closing
  one per write is the expensive option — the opposite of the advice that
  applies to the transaction pooler on 6543. That port choice is also why no
  ``statement_cache_size=0`` workaround appears here: session mode supports
  prepared statements, so asyncpg runs with its defaults.
- **``pool_timeout`` 10s**, down from SQLAlchemy's default of 30. An exhausted
  pool is a stalled write, and a write that must not stall a run may not wait
  three times longer than the query it is waiting to make.
- **``pool_pre_ping``, because a serverless host drops idle connections** and
  a stale one surfaces as a failed write rather than as a reconnect. Kept
  ``True`` on both engines, on the argument below.
- **``pool_recycle`` 300s bounds connection *age*, not idle time**, and does
  not cover the same failure. Verified against SQLAlchemy's source rather than
  assumed: ``_ConnectionRecord`` tests ``time.time() - starttime > _recycle``
  and ``starttime`` is stamped when the connection is opened, so a connection
  that idled 280 seconds inside its first 300 is never recycled. The idle drop
  is the case only ``pool_pre_ping`` covers; the two are not redundant.

**The round trip, measured 2026-08-26** against the live instance from this
machine, ``aws-0-eu-central-2``. The design quotes 0.012 ms median for a local
SQLite row as the *shape* of an argument and explicitly not as a stand-in for
this; the real figure is four orders of magnitude larger, and how it is spent
turns out to matter more than the network. These figures are ``SELECT 1`` and
a two-column ``UPDATE``:

| one statement, connection already open        |  47 ms | 1 round trip  |
| checkout + statement, implicit BEGIN/ROLLBACK | 141 ms | 3 round trips |
| checkout + statement, ``AUTOCOMMIT``          |  48 ms | 1 round trip  |
| checkout + statement, ``AUTOCOMMIT`` + pre-ping| 202 ms | ~4 round trips |

**One consequence for the layer above, which this module does not decide.** A
single-row insert wrapped in an implicit transaction costs three round trips
for one statement — so a repository writing one row should say ``AUTOCOMMIT``
and a repository writing a call plus its attempts should batch them into one
transaction, and the difference between those two is 100 ms per call.

**The pre-ping row above is superseded.** It was repeated once the repositories
existed, against the real 23-column ``llm_call`` row with its JSONB and its
NUMERIC — 20 samples, median. This is the generation of the figure that
:mod:`ai_common.call_log.repos.call_log` and design §*The remote figure* carry:

| connection already open, no checkout       | 46.8 ms |
| checkout + insert, ``pool_pre_ping=False`` | 47.7 ms |
| checkout + insert, ``pool_pre_ping=True``  | 91.1 ms |

**``pool_pre_ping`` costs 43.4 ms per write**, about 6.5 seconds over a
150-call run — a quarter of the 23 seconds the ``SELECT 1`` figure implied, and
under one percent of a panel that has been seen to take 19 minutes. **That
trade is settled, not open**: Bertan, 2026-09-04, on the corrected figure. What
decided it was not the size of the loss but the **direction** of it. A
connection's idle gap before call *N*'s write approximates the duration of call
*N*, so the longer a call takes the likelier its connection was dropped, and an
unprotected pool would lose the rows of the *slowest* calls by preference —
thinning the evidence hardest in the retry storms and worst cases this log was
commissioned to measure. What such a loss costs is bounded: a failed write is
caught, counted in :data:`~ai_common.call_log.repos.ledger.LEDGER` and reported, so what
goes missing is *which* row and what was in it, never the fact that something
went missing. An idle-aware conditional ping — a ``checkin``/``checkout``
listener pair stamping the return time and pinging only past a threshold — was
considered and rejected: custom pool code in the half of the repository held to
the strict standard, in exchange for a share of 6.5 seconds.

Trap 6: **``DB_URL`` is a secret and contains a password.** It is never logged.
Every message here names :func:`safe_target` — host, port and database — and
every exception is passed through :func:`redact` before it reaches a log line,
because a connection error may quote the DSN it failed on. The
same function keeps a statement's bound values out of the line (#464), with
both engines built with ``hide_parameters=True`` as its first half.
"""
from __future__ import annotations

import logging
import re
import sys
import threading
import time
from typing import TYPE_CHECKING

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import StatementError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker

from ai_common.call_log.settings import registered

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine, URL
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

# One thing `redact` strips: the pattern of its spellings, and what stands for it.
_Secret = tuple[re.Pattern[str], str]

logger = logging.getLogger(__name__)

# The two dialects the one URL is rewritten into. `DB_URL` is stored with a
# bare `postgresql://` scheme so it stays a valid DSN for psql and for
# Supabase's own tooling; the driver is our business, not the URL's.
ASYNC_DRIVER = "postgresql+asyncpg"
SYNC_DRIVER = "postgresql+psycopg"

# Design decision 20. See the module docstring for why each one is what it is.
POOL_SIZE = 5
MAX_OVERFLOW = 5
POOL_RECYCLE_SECONDS = 300
POOL_TIMEOUT_SECONDS = 10
CONNECT_TIMEOUT_SECONDS = 10
STATEMENT_TIMEOUT_SECONDS = 10

_lock = threading.Lock()
_async_engine: AsyncEngine | None = None
_sync_engine: Engine | None = None


# Applied after every connection is opened. **Not** sent as startup parameters —
# `asyncpg`'s `server_settings` and psycopg's `options` both reach Supabase's
# pooler and go no further. Measured 2026-08-26 against the live instance: with
# the timeout in `server_settings`, `current_setting('statement_timeout')` read
# back `2min` (the project default) and `application_name` read back
# `Supavisor`, and `SELECT pg_sleep(30)` ran to completion. Decision 20 was
# quietly not in force.
def session_settings(project: str) -> tuple[str, ...]:
    """
    ``project`` is stamped on every connection, so that a session on the
    Supabase dashboard can be traced back to the application that opened it
    rather than showing up as an anonymous client. It stands between quotes
    here, which ``CallLogSettings`` has made safe by refusing any but plain names.
    """
    return (
        f"SET statement_timeout = '{STATEMENT_TIMEOUT_SECONDS}s'",
        f"SET application_name = '{project}'",
    )


def _apply_session_settings(dbapi_connection, _connection_record) -> None:
    """
    Set the session GUCs on a freshly opened connection, and commit them.

    **The commit is the whole point and it is not decoration.** Both drivers
    open an implicit transaction for these statements and neither ends it, so
    the settings live in a transaction that is never committed: measured, they
    read back correctly on the first use of the connection and revert to the
    server defaults the moment it goes back to the pool and comes out again.
    With the commit they survive — checked by reading them back after a pool
    round trip, not by assuming.

    ``pool_reset_on_return`` is not the cause and turning it off does not help;
    the same reversion happens with it disabled.
    """
    cursor = dbapi_connection.cursor()
    try:
        for statement in session_settings(registered().project):
            cursor.execute(statement)
    finally:
        cursor.close()
    dbapi_connection.commit()


def engine_url(raw: str, driver: str) -> URL:
    """
    Rewrite ``raw`` onto ``driver``, keeping everything else untouched.

    Pure, and separated from the settings on purpose: it is the one
    piece of this module a hermetic test can exercise directly, without an
    environment and without a connection.
    """
    return make_url(raw).set(drivername=driver)


def _under_pytest() -> bool:
    """
    Whether this process is a test run.

    **Trap 5 is not covered by the empty ``DB_URL`` default on this machine.**
    The design argues the suite is hermetic by construction because ``DB_URL``
    defaults to empty — but ``Settings`` reads the repository's ``.env``, and on
    a developer's machine that file has a real URL in it. Under that default
    alone, a test that touched the log would write to the production record it
    exists to verify, and nothing would say so until someone read the table and
    found fixture rows in it.

    So the guard is structural rather than a fixture: a test run cannot be
    enabled, whatever the environment says. Putting test-awareness in
    non-test code is a smell and it is taken deliberately, because the
    alternative is hermeticity that depends on every future test remembering to
    unset something — which is exactly the arrangement the design rejected.

    If integration tests against a scratch database are ever wanted, this is the
    one line to revisit, and revisiting it should be a deliberate change with
    its own review rather than an environment variable anybody can set.
    """
    return "pytest" in sys.modules


def is_enabled() -> bool:
    """
    Whether the call log should write at all.

    Absent ``DB_URL`` is the default and means *do not write*: a fresh clone
    runs the whole pipeline with no infrastructure, and no entry point has to
    opt out of logging. So do settings that were never registered (#588).
    """
    if _under_pytest():
        return False
    return bool(raw_url())


def raw_url() -> str:
    """
    The registered ``DB_URL``, stripped. Empty string when there is none, or
    when the application registered no settings at all.

    Public because the migration environment reads it too, and one function
    means one answer to "is a URL configured?" — the stripping in particular,
    without which a ``DB_URL`` holding a stray newline would be absent here and
    present to Alembic. What is deliberately *not* shared is the reaction to it
    being empty: :func:`_require_url` says the call log's writes were not gated,
    which is not what a migration run needs to hear.
    """
    settings = registered()
    return "" if settings is None else settings.db_url().strip()


# The start of a URL that reads as a netloc, a host and perhaps a port in
# digits, with a path or a query behind it. See _trusted_url().
_NETLOC_AND_BEYOND = re.compile(r"[\w+]+://(?:\[[^\]]*\]|[^:@]*)(?::\d+)?[/?]")
# A query that had already begun at the `@`: a `=` stands between its `?` and
# the `@`, or it runs on behind the `@` to a `&` with no new `?` before that.
_QUERY_OVER_THE_AT = re.compile(r"\?[^@]*(?:=[^@]*@|@[^?]*&)")


def _trusted_url(raw: str) -> URL | None:
    """
    :func:`make_url` of ``raw``, or ``None`` where ``raw`` is **untrusted**: it
    cannot be taken to have been read as its writer meant, so nothing read from
    it, or said about it, may be printed (#566). :func:`safe_target`,
    :func:`redact` and :func:`refuse_untrusted_url` all ask here, so the three
    cannot drift. :func:`redact` states what this gives up and what it does not
    see; this says why each clause is there:

    - :func:`make_url` rejects it. Its error quotes a part of the password:
      ``postgresql://user:hunter2``, the host missing, gives ``invalid literal
      for int() with base 10: 'hunter2'``.
    - It holds more than one literal ``@``. An unescaped one in the password
      ends the password early, and the rest of it is read as the host. Asking
      whether the parsed host holds an ``@``, as #566 first proposed, is too
      narrow: of ``user:hun@ter2/x@host`` the host read is ``ter2``.
    - :func:`make_url` read a userinfo where the text says there may be none.
      Its pattern lets a password run on over a ``/`` and a ``?``, so with no
      userinfo, one ``@`` in the query or the database name makes it take the
      host and the port for a username and a password, and what follows the
      ``@`` for the host: of ``h:5432/db?application_name=a@b&password=secret``
      the host read is ``b&password=secret``. **The clauses ask about that
      misreading, not about what the query names**: an ``sslpassword`` holding
      an ``@`` puts its tail in the host the same way. Two signs are asked for,
      because each misses what the other catches:

      - the text reads as a netloc, a host and perhaps a port in digits, with a
        path or a query behind it. ``h:5432/d@b``, with no query at all, sends
        a migration to host ``b``;
      - a query had already begun at the ``@``: a ``=`` stands before it, or a
        ``&`` behind it with no new ``?``. This needs no netloc that reads
        well: of ``h:${PORT}/db?password=p@ss``, the port never substituted,
        the host read is ``ss``, and of
        ``h:${PORT}/db?sslmode@require&password=secret`` it is
        ``require&password=secret``.
    """
    if raw.count("@") > 1:
        return None
    try:
        url = make_url(raw)
    except Exception:  # noqa: BLE001 — a failure path's helper; see redact()
        return None
    if url.username is not None and (
        _NETLOC_AND_BEYOND.match(raw) or _QUERY_OVER_THE_AT.search(raw)
    ):
        return None
    return url


def refuse_untrusted_url(raw: str) -> None:
    """
    Stop a migration before it uses an untrusted ``raw`` (#566): an error that
    reaches the command's traceback can quote a part of the password. The
    migration environment calls this, online and offline, and it is here so
    that a test can drive it without Alembic installed.

    ``SystemExit``, so that the command reports the setting and no traceback.
    **Raised outside any handler**, the parse's being in :func:`_trusted_url`,
    so it carries no cause and no context for whatever renders the chain.
    """
    if _trusted_url(raw) is None:
        raise SystemExit(
            "DB_URL may not be read as written, so alembic will not use it, and "
            "nothing of it is shown here. Check that it names a host, write a "
            "literal @ in it as %40, and a / or ? in its username or password "
            "as %2F or %3F."
        )


def safe_target() -> str:
    """
    ``host:port/database`` — the only form of the URL that may be logged, and
    ``<unparseable DB_URL>`` for every untrusted one (:func:`_trusted_url`),
    though some of those parse (#566).

    Returns a placeholder rather than raising when there is nothing to describe,
    since this is called from failure paths and a logging helper that throws
    inside an exception handler replaces the error it was reporting. **That
    includes settings that cannot be read** (#449): a settings defect is what
    makes :func:`is_enabled` raise, so a failure path that counts the gate's
    exception reaches this with the same defect, and raising here lost the
    count it was called to describe.
    """
    try:
        raw = raw_url()
    except Exception:  # noqa: BLE001 — a failure path's helper; see above
        return "<DB_URL unreadable>"
    if not raw:
        return "<no DB_URL>"
    url = _trusted_url(raw)
    if url is None:
        return "<unparseable DB_URL>"
    return f"{url.host}:{url.port}/{url.database}"


def redact(message: object) -> str:
    """
    Strip the password, the URL carrying it, and the statement's bound values
    out of ``message``.

    Trap 6. A driver-level connection error may quote the DSN it failed on, and a
    ``SecretStr`` protects the value in *our* code without protecting it in a
    library's exception text. Applied to every exception this module logs, and
    public because the repository layer logs the same class of exception from
    the same driver — a second implementation there would be a second thing to
    get right, and this one is the tested one.

    **Bound values are withheld too** (#464). A call-log write binds what a
    log line must not carry: the generation record's ``workspace_id``, which
    identifies the OpenRouter account, and a provider's ``error_message``,
    whose 400 body has been seen to carry a ``user_id``. A log line is one
    paste from a public document. Two of the things in an exception's text
    that quote them are cut here; what else does, and is kept, is the
    accepted residual below:

    - SQLAlchemy's ``[parameters: …]`` line. Both engines are built with
      ``hide_parameters=True``, so it should never arrive; it is cut here as
      well, as a second line of defence, and replaced by a line that says so.
    - **Everything after the driver's main line, which ``hide_parameters``
      does not touch** (#509). psycopg renders the server's ``DETAIL:``,
      ``HINT:``, ``QUERY:``, ``CONTEXT:`` and ``LINE n:`` after the main line,
      and any of them can quote a value: ``CONTEXT:`` quotes the JSON around a
      refused character, and it gains a continuation line naming each bound
      parameter: with ``log_parameter_max_length_on_error`` at its default of
      0 the value is elided as ``'...'``, at -1 it is quoted whole (both
      captured), and a positive setting quotes a prefix of that many bytes
      (Postgres's documentation; not captured). **No label is looked for.**
      Continuation lines carry none, and libpq writes the labels on the
      client, through gettext: the libpq psycopg bundles, which loads here,
      has no gettext and writes English, but one built with NLS, under a
      non-English ``LC_MESSAGES``, writes ``DÉTAIL :``, ``BAĞLAM:`` and the
      like. So the cut starts where the main line ends, whatever stands
      there, and runs to the start of SQLAlchemy's trailer. The same
      continuation line quotes a value raw, newlines included, and can spell
      any of SQLAlchemy's lines, so **an exception is asked where its trailer
      starts rather than read for it** (:func:`_withhold_from_exception`,
      #508); only text is read (:func:`_withhold_from_text`). **asyncpg's
      wrapped text has none of the server's fields**, but not because asyncpg
      leaves them out: its own ``str()`` carries ``DETAIL:`` and ``HINT:``
      (``CONTEXT:`` is only its ``context`` attribute), and SQLAlchemy 2.1.4's
      asyncpg adapter builds the wrapper from ``exc.args[0]``, the main line
      alone. An unwrapped asyncpg error is cut like psycopg's. The drivers'
      shapes were captured, not written from memory; the tests carry them as
      literals with their provenance, and mark SYNTHETIC what is not a
      capture.

    What stays is the main error line, the ``[SQL: …]`` statement and
    SQLAlchemy's background link.

    **The accepted residual: a value quoted in the main line survives**, up to
    its first newline. Postgres's ``invalid input syntax for type integer:
    "abc"`` quotes the value it refused, and asyncpg's client-side ``invalid
    input for query argument $1: 'abc'`` does the same; the main line is the
    error, and stripping it removes what the failure report exists to say. A
    test pins that it survives, so a change that strips it is taken on
    purpose.

    **The accepted costs.** A failure no longer shows which row it was — the
    statement, the exception's type and its main line remain (#464). And the
    cut does not ask what a line says, so it withholds what is no server field
    too (#509), each pinned by a test:

    1. a main line whose quoted value holds a newline loses its tail;
    2. text that is not the server's loses everything after its first line,
       and ``redact`` is handed such text by the warm-ups, the run seam, the
       structured-LLM diagnostic and the ledger. **What goes can be a cause,
       not only advice.** psycopg's refused connection is ``connection failed:
       connection to server at "127.0.0.1", port 1 failed: Connection refused``
       and then, on a second line, ``Is the server running on that host and
       accepting TCP/IP connections?``, which goes. And where it made more
       than one attempt, one for each address a host name resolves to, its
       first line is the last attempt's error and every attempt is listed
       below: only the last one's main line is left, so an earlier address
       that failed for another reason is not logged;
    3. **as text only**, a ``StatementError`` under ``hide_parameters=True``
       loses its statement: of one, ``(builtins.ValueError) refused`` is what
       is left. Its trailer has no line the reading looks for, neither a
       background link nor a parameters line, so the statement line and the
       hidden-parameters line are cut as the driver's. Given the exception,
       #508's reading keeps both;
    4. **as text only**, an error a Query-invoked autoflush raised loses the
       driver's main line, server fields or none: SQLAlchemy writes a
       ``detail`` line in front of it, so that is the text's first line. Given
       the exception, the main line is read from ``args[0]`` and kept;
    5. a ``detail`` entry of more than one line is cut into, which loses the
       driver's main line in both forms (:func:`_withhold_from_exception`).
       No SQLAlchemy 2.1.10 caller writes one.

    So the marker says "text after the main line" and not "server message
    fields": it stands in for the hint and the earlier attempts of 2, the
    statement of 3 and the main line of 4 as well.

    **Also accepted, for string input only: a quoted value that spells one of
    SQLAlchemy's own lines** can pass for it, in three captured shapes
    :func:`_withhold_from_text` names. Every caller in ``src`` passes the
    exception, which closes all three, so the reading was left as it was for
    text (#508).

    **An exception that is not a ``StatementError`` has no trailer of its
    own**, so nothing in it is kept past its first line. Where it quotes
    another error, as ``PendingRollbackError`` does, that costs the quoted
    trailer and the error's own background link. Only the exception handed in
    is read, not its ``__cause__`` or ``__context__``, which ``str()`` does
    not render.

    **The password and the URL are stripped after the cut, not before it.**
    Stripped first, a password that is part of one of SQLAlchemy's lines is
    replaced there too: with the password ``meter``, ``[parameters: `` becomes
    ``[para***s: ``, the parameters line is not found, and the bound values are
    logged. So the cut is made first, **and where it would fall inside a
    secret, it moves back to the secret's start** (:func:`_before_any_secret`).
    Only a secret holding a newline can be split that way, and its first part
    would match neither replacement. What follows it on the main line goes
    with it.

    **What is stripped as a password** (#565): the userinfo password, and every
    value of a ``password`` query parameter. Where both are present all of them
    are stripped, though the drivers are handed only the query's.

    **And in every spelling of it**: each character written as itself or as its
    percent-encoded UTF-8 bytes (an environment variable's undecodable byte as
    that byte), hex digits in either case, in any mixture, and a space also as
    ``+``. The URL as configured becomes ``<DB_URL>`` and every
    spelling of a password ``***``; matches that overlap are replaced as one, so
    no piece of one is left. No driver error has been captured quoting the
    password, in any spelling [NEEDS OBSERVATION]. SQLAlchemy hands both drivers
    the decoded one. Some of the others are what it writes when it renders a URL
    with its password, which no product, script or migration code here asks of
    it.

    **The accepted over-matching**, each a few characters of a log line: a
    password with a space also strips the same text with ``+``; one that itself
    looks encoded, ``p%40ss``, strips ``p%40ss`` as well as ``p%2540ss``, though
    not ``p@ss``; and a userinfo password the drivers are not handed is stripped
    all the same. Letter case is not relaxed. Encodings other than percent-
    encoding are not read, and a percent-encoded byte that is not UTF-8 reaches
    :func:`make_url`'s password as U+FFFD, so how the URL spelled it is matched
    only inside the URL as configured.

    **An untrusted URL withholds the message** (#566): what would be stripped
    was not read as written, and ``make_url``'s own error quotes a part of the
    password. :func:`safe_target` then names nothing either, and
    :func:`refuse_untrusted_url` stops a migration. A non-empty ``DB_URL`` is
    untrusted when :func:`make_url` rejects it, when it holds more than one
    literal ``@``, or when a userinfo was read and either the text reads as a
    host, perhaps with a port in digits, and a ``/`` or a ``?`` behind it, or a
    query had already begun at the ``@``: a ``?`` with a ``=`` between it and
    the ``@``, or with a ``&`` behind the ``@`` and no new ``?`` before that
    (:func:`_trusted_url` says why each). Whether the call log connects is not
    changed: the engines still try the URL.

    **What that gives up**, each a URL that parses as meant and is untrusted all
    the same, and each trusted once that character is percent-encoded:

    - more than one literal ``@``, as with one in the username
      (``user@server:pw@host``) or one after the host of a URL with a userinfo
      (``…/db?application_name=a@b``);
    - a password that opens with digits and then a ``/`` or a ``?``:
      ``usr:12/secret@h/db`` is also how a host ``usr``, a port ``12`` and a
      database ``secret@h/db`` are written;
    - a username holding a ``?``, which is also how a query starts;
    - a password holding a ``?`` with a ``=`` after it (``usr:a?x=b@h/db``), or
      with a ``&`` behind the ``@`` and no ``?`` before it (``usr:a?b@h/p&q``),
      which is how a query goes on.

    The call log loses the target and the message from its lines, and Alembic
    refuses the URL, so there this stops one that works.

    **What it does not see**, accepted because nothing in the text tells these
    from a URL that means what it reads as, each pinned by a test:

    - with the host missing, a password with no ``@`` whose part before its
      first ``/`` or ``?`` is a number as :class:`int` reads one, so digits,
      and also ``+12``
      or ``1_2``: ``postgresql://user:12345`` reads as host ``user``, port
      ``12345``, and ``postgresql://user:12/secret`` as port ``12``, database
      ``secret``, so :func:`safe_target` logs it;
    - with the host missing, a password holding one ``@`` and neither sign:
      ``postgresql://user:hun@ter2`` reads as password ``hun``, host ``ter2``,
      so the password's tail is logged as the target;
    - with no userinfo and one ``@``, a URL that shows neither sign: it does not
      read as a host, perhaps with a port in digits, and a ``/`` or a ``?`` (an
      empty port, a ``${PORT}`` never substituted, a list of hosts, an IPv6
      address with no brackets), and no ``=`` or ``&`` stands where the second
      sign looks for one. What follows the ``@`` is read as the host, so it is
      logged as the target and Alembic goes on with it. Of ``h:/d@b`` that is
      ``b``, no password. It is password text where a second slip puts some
      behind the ``@``: ``h:/db&password=p@ss``, a ``&`` typed for the ``?``,
      logs ``ss``, and ``h:/db?password@secret``, an ``@`` typed for the ``=``
      of the last parameter, logs ``secret``;
    - an unescaped ``&`` ends a query's password early, and what follows is
      read as another parameter. Of ``?password=ab&cd`` the password read is
      ``ab``; ``cd``, having no ``=``, is dropped, so no driver is handed it,
      and it stays where a message quotes the URL rewritten. Of
      ``?password=ab&cd=1`` the driver is handed ``cd``, and both warm-ups log
      an error that names it, the sync one where the host resolves. Written
      ``%26`` the whole of it is stripped.

    **One more is open, and this rule does not cover it** (#585): an unescaped
    ``/`` in the username ends the netloc early, so of
    ``postgresql://corp/usr:pw@h/db`` the database read holds the password, and
    :func:`safe_target` logs it. Reported there too, and with no ``@`` at all: a
    ``&`` typed for the ``?``, ``usr:pw@h/db&password=secret``, leaves the
    parameter in the database name.

    **Settings that cannot be read withhold the message** (#449): without the
    URL there is nothing to strip, and a message that may quote it cannot be
    let through on the hope that it does not.

    **Never raises, for** :func:`safe_target`'s reason — it runs inside
    exception handlers. That takes a guard on each step that runs code this
    module does not own: rendering the message, reading the exception's
    attributes, reading the settings, parsing the URL. Where the trailer
    cannot be placed, because an attribute raises or ``args[0]`` is not text in
    the message, the message is cut as though SQLAlchemy wrote none of it,
    which can only withhold more. **The first was missing until #493**: an
    exception whose ``__str__`` raises came out of here, and out of the callers
    that do not guard the call. Such a message is withheld, because there is no
    text of it to redact.
    """
    try:
        rendered = str(message)
    except Exception:  # noqa: BLE001 — a failure path's helper; see above
        return "<message withheld: it could not be rendered as text>"
    try:
        raw = raw_url()
        secrets: list[_Secret] = []
        if raw:
            url = _trusted_url(raw)
            if url is None:
                return (
                    "<message withheld: DB_URL may not be read as written, so it "
                    "cannot be redacted; a literal @ in it must be written %40, "
                    "and a / or ? in its username or password %2F or %3F>"
                )
            secrets = _secrets(raw, url)
    except Exception:  # noqa: BLE001 — a failure path's helper; see above
        return "<message withheld: DB_URL unreadable, so it cannot be redacted>"
    try:
        if isinstance(message, BaseException):
            text_out = _withhold_from_exception(message, rendered, secrets)
        else:
            text_out = _withhold_from_text(rendered, secrets)
    except Exception:  # noqa: BLE001 — a failure path's helper; see above
        text_out = _keep_main_line(rendered, secrets)
    return _strip_secrets(text_out, secrets)


def _secrets(raw: str, url: URL) -> list[_Secret]:
    """
    What :func:`redact` strips out of a message, each as a pattern with what
    stands for it: the URL ``raw``, matched as it is, then every spelling of
    each password ``url``, its parse, carries, the userinfo one and each
    ``password`` query value.
    """
    userinfo, query = url.password, url.query.get("password", ())
    # A parameter given once is a string, and given twice a tuple of them.
    passwords = (userinfo, *((query,) if isinstance(query, str) else query))
    patterns = [(re.escape(raw), "<DB_URL>")]
    patterns += [(_spellings(password), "***") for password in passwords if password]
    # Inside a lookahead, so that a match may start inside an earlier one.
    return [(re.compile(f"(?=({pattern}))"), stand_in) for pattern, stand_in in patterns]


def _spellings(password: str) -> str:
    """
    The pattern of every spelling of ``password``, as :func:`redact` defines
    one.

    The encoded form is tried first, so that where ``%`` is a character of the
    password, ``%25`` is read whole and not as a ``%`` with two characters left
    over.

    **An environment variable's undecodable byte arrives as a lone surrogate**,
    ``0xFF`` as ``U+DCFF``, which plain UTF-8 refuses to encode. It is
    percent-encoded as the byte it was, ``%FF``, which ``surrogateescape``
    gives back. Only ``U+DC80`` to ``U+DCFF`` stand for a byte, and
    ``surrogateescape`` refuses every other lone surrogate: those take
    ``surrogatepass``, so that the pattern is still built.
    """
    pattern = []
    for char in password:
        errors = "surrogateescape" if "\udc80" <= char <= "\udcff" else "surrogatepass"
        encoded = "".join(f"%{byte:02X}" for byte in char.encode("utf-8", errors))
        written = [f"(?i:{encoded})", re.escape(char)]
        if char == " ":
            written.append(re.escape("+"))
        pattern.append(f"(?:{'|'.join(written)})")
    return "".join(pattern)


def _secret_spans(text_in: str, secrets: list[_Secret]) -> list[tuple[int, int, str]]:
    """
    Where ``text_in`` spells a secret, as ``(start, end, stand_in)``,
    overlapping matches included. What is stripped and what the cut moves back
    over are both read from here, so the two cannot differ about a spelling.
    """
    return [
        (*match.span(1), stand_in)
        for pattern, stand_in in secrets
        for match in pattern.finditer(text_in)
    ]


def _strip_secrets(text_in: str, secrets: list[_Secret]) -> str:
    """
    ``text_in`` with each secret replaced by its stand-in.

    **Every match is found before anything is replaced**, and matches that
    overlap are replaced as one, so no order of replacement can leave a piece
    of one. The stand-in is that of the match that starts first; of those that
    start together it is the one :func:`_secrets` lists first, the URL's, which
    holds where the password is how the URL opens.
    """
    # Stable, so matches that start together stay in the order `secrets` has.
    spans = sorted(_secret_spans(text_in, secrets), key=lambda span: span[0])
    pieces, done = [], 0
    for start, end, stand_in in spans:
        if start >= done:
            pieces += [text_in[done:start], stand_in]
        done = max(done, end)
    pieces.append(text_in[done:])
    return "".join(pieces)


# SQLAlchemy's trailer, which it appends after the driver's text: the
# statement, then the parameters or the line saying they are hidden, then the
# background link of an error that has a code. A value in the parameters line
# is a repr, newlines escaped; the statement is ours. So once SQLAlchemy's
# trailer is found, nothing after its start is the server's. An exception says
# where that is. In text it is searched for, and where a value spelled what was
# found, what follows is the value's (the three forgeries
# `_withhold_from_text` names).
_SQL_TRAILER = "\n[SQL: "
_PARAMETERS = "\n[parameters: "
_BACKGROUND = "\n(Background on this error at: "
_BACKGROUND_LINE = re.compile(r"\n\(Background on this error at: [^\n]*\)\Z")
# Without a background link, only a parameters line marks the trailer as
# SQLAlchemy's: that is a ``StatementError``, which has no error code. **Its
# hidden-parameters line is not looked for, on purpose** (#509). Reading it
# would add a forgery spelling: a quoted value writing a statement line and then
# that one, and what stood between them would pass. Left unread, such an
# error's text is all body and its statement goes with what follows the main
# line. #508 restores it, by asking the exception where its trailer starts.
_PARAMETERS_LINE = re.compile(r"\n\[parameters: ")
# Stands for everything that followed the main line, server field or not.
_AFTER_MAIN_LINE_WITHHELD = "\n[text after the main line withheld (#464)]"
_PARAMETERS_WITHHELD = "\n[parameters withheld (#464)]"


def _withhold_from_text(text_in: str, secrets: list[_Secret]) -> str:
    """
    Cut what follows the main line, and SQLAlchemy's parameters, out of an
    exception's text. :func:`redact` says why; this says how, **where there is
    only the text**: a caller that holds the exception gets
    :func:`_withhold_from_exception`.

    **Where the server's text ends is read from the end of the message**,
    because a value the server quotes is quoted raw — a ``CONTEXT:`` line can
    spell ``[SQL:`` of its own. The last ``[SQL: …]`` line is SQLAlchemy's only
    when SQLAlchemy's own lines follow it, a background link closing the text
    or a parameters line after it; otherwise the text is a driver's own, and
    everything after its first line is cut. A background link counts only
    as the text's last line, so one a value spells mid-text is not taken for
    SQLAlchemy's.

    **Three forgeries pass, each accepted and each captured** (#464's review
    round 1). Reading text cannot tell a quoted value from the lines
    SQLAlchemy writes, and what the forged line carries survives:

    - a wrapped error with **no statement** — one raised at connect, COMMIT or
      rollback — whose field spells ``[SQL:``: the real link closes the text,
      so that line is taken for the statement, and it and the rest of its
      field are kept. A deferred constraint refused at COMMIT quotes its key
      in ``DETAIL:`` this way; the schema has none today;
    - a driver's own text, unwrapped, whose **last field ends in a value that
      spells the background link**: the forged link is kept. asyncpg writes
      no ``CONTEXT:``, so a ``HINT:`` that quotes a value ends its text;
    - a driver's own text, unwrapped, whose value spells **a statement line
      and then a parameters line**: what lies between them is kept.

    The exception tells them apart, and #508 reads it where there is one.
    These three are accepted **for text only**, because every caller in
    ``src`` hands :func:`redact` the exception; the test
    ``test_accepted_forgery_…`` pins each.
    """
    background = _BACKGROUND_LINE.search(text_in)
    end = background.start() if background else len(text_in)
    split = text_in.rfind(_SQL_TRAILER, 0, end)
    if split >= 0 and not background and not _PARAMETERS_LINE.search(text_in, split):
        split = -1  # an `[SQL:` that a quoted value spelled, not SQLAlchemy's
    if split < 0:
        split = end
    return _keep_main_line(text_in[:split], secrets) + _withhold_parameters(
        text_in[split:]
    )


def _withhold_from_exception(
    exc: BaseException, rendered: str, secrets: list[_Secret]
) -> str:
    """
    :func:`_withhold_from_text`, told by the exception where its trailer
    starts, so that no marker is searched for to find it (#508).

    SQLAlchemy renders a ``StatementError`` as a ``(…)`` line for each entry of
    its ``detail``, then ``args[0]``, which holds all of the driver's text that
    ``str()`` carries, then what it writes after it: the statement line where
    there is a statement, the parameters line, or the line saying they are
    hidden, where that statement has parameters, and the background link where
    there is a code. So the trailer starts where ``args[0]`` ends, with a
    statement or without one, and ``statement`` itself is not read.

    **``args[0]`` need not open the text**: a Query-invoked autoflush adds a
    ``detail`` line in front of it (``Session._autoflush``, SQLAlchemy 2.1.10).
    So it is searched for, from where the ``detail`` lines end, and one of them
    that quoted ``args[0]`` is not taken for it. That one caller writes a
    constant, so no error SQLAlchemy raises quotes it there.

    **So the main line is the first line of ``args[0]``**, not of the text,
    which a ``detail`` line may open. A ``detail`` entry of more than one line
    is not that constant, and what follows its first line could be anything it
    quotes, so the cut starts in the first such entry instead. **That costs the
    driver's main line**, which stands after it (#509).

    Read off ``StatementError._sql_message``: the tests build the real classes
    and assert their ``str()``, with a ``detail`` line and without, so a
    SQLAlchemy that renders otherwise is seen there.

    Any other exception has no trailer of its own: a driver's error SQLAlchemy
    did not wrap is the driver's text throughout, and a trailer such an error
    quotes from another is cut with whatever else follows its first line. The
    type decides this, not an attribute: asyncpg's errors have a ``detail``
    too, the server's ``DETAIL`` text or ``None``.
    """
    if not isinstance(exc, StatementError):
        return _keep_main_line(rendered, secrets)
    (driver_text,) = exc.args
    detail_ends, multiline_detail_starts = 0, None
    for line in exc.detail:
        if multiline_detail_starts is None and "\n" in line:
            multiline_detail_starts = detail_ends
        detail_ends += len(f"({line})\n")
    start = rendered.index(driver_text, detail_ends)
    end = start + len(driver_text)
    main_line_starts = (
        start if multiline_detail_starts is None else multiline_detail_starts
    )
    return (
        _keep_main_line(rendered[:end], secrets, main_line_starts)
        + _withhold_parameters(rendered[end:])
    )


def _keep_main_line(
    body: str, secrets: list[_Secret], main_line_starts: int = 0
) -> str:
    """
    Cut ``body`` after the line that starts at ``main_line_starts``, or before
    a secret that cut would split, and say so.
    """
    end = body.find("\n", main_line_starts)
    if end < 0:
        return body
    return body[: _before_any_secret(body, end, secrets)] + _AFTER_MAIN_LINE_WITHHELD


def _before_any_secret(body: str, cut: int, secrets: list[_Secret]) -> int:
    """
    ``cut``, moved back until no secret starts before it and ends after it.

    A move made for one secret can land inside another, as where the password's
    start is also the URL's end. So the matches are read from the last start to
    the first: a move lands at a start, and every match that could straddle it
    starts earlier and is still to be read.
    """
    for start, end, _ in sorted(_secret_spans(body, secrets), reverse=True):
        if start < cut < end:
            cut = start
    return cut


def _withhold_parameters(trailer: str) -> str:
    """Replace the parameters line of SQLAlchemy's trailer, keeping the link."""
    start = trailer.find(_PARAMETERS)
    if start < 0:
        return trailer
    stop = trailer.rfind(_BACKGROUND)
    return (
        trailer[:start] + _PARAMETERS_WITHHELD + (trailer[stop:] if stop > start else "")
    )


def get_async_engine() -> AsyncEngine:
    """
    The asyncpg engine, built once per process on first use.

    Raises if ``DB_URL`` is absent — callers gate on :func:`is_enabled` first.
    That is deliberate: "no database configured" is a state the caller must
    already have handled, so reaching here without one is a bug, not a
    condition to be absorbed.
    """
    global _async_engine
    # The lock is taken on every call rather than guarded by a fast path. A
    # double-checked lock would make the two checks individually redundant and
    # therefore individually untestable — mutation-verified: removing either one
    # alone changes nothing observable. An uncontended lock costs tens of
    # nanoseconds in front of a write that crosses the Atlantic.
    with _lock:
        if _async_engine is None:
            _async_engine = create_async_engine(
                engine_url(_require_url(), ASYNC_DRIVER),
                pool_size=POOL_SIZE,
                max_overflow=MAX_OVERFLOW,
                pool_pre_ping=True,
                pool_recycle=POOL_RECYCLE_SECONDS,
                pool_timeout=POOL_TIMEOUT_SECONDS,
                # #464: no [parameters: …] line in an error's text. See redact().
                hide_parameters=True,
                connect_args={
                    # asyncpg spells the connect timeout `timeout`. It is
                    # client-side, so unlike the GUCs it survives the pooler.
                    # `server_settings` deliberately absent — see
                    # session_settings().
                    "timeout": float(CONNECT_TIMEOUT_SECONDS),
                },
            )
            event.listen(
                _async_engine.sync_engine, "connect", _apply_session_settings
            )
    return _async_engine


def get_sync_engine() -> Engine:
    """The psycopg engine, built once per process on first use."""
    global _sync_engine
    with _lock:  # See get_async_engine for why there is no fast path.
        if _sync_engine is None:
            _sync_engine = create_engine(
                engine_url(_require_url(), SYNC_DRIVER),
                pool_size=POOL_SIZE,
                max_overflow=MAX_OVERFLOW,
                pool_pre_ping=True,
                pool_recycle=POOL_RECYCLE_SECONDS,
                pool_timeout=POOL_TIMEOUT_SECONDS,
                # #464: no [parameters: …] line in an error's text. See redact().
                hide_parameters=True,
                connect_args={
                    # A libpq keyword, handled client-side. The GUCs that would
                    # travel here as `options="-c ..."` are set after connect
                    # instead — see session_settings().
                    "connect_timeout": CONNECT_TIMEOUT_SECONDS,
                },
            )
            event.listen(_sync_engine, "connect", _apply_session_settings)
    return _sync_engine


def _require_url() -> str:
    raw = raw_url()
    if not raw:
        raise RuntimeError(
            "DB_URL is not set. Call log writes must be gated on is_enabled()."
        )
    return raw


def get_async_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """
    Session factory for the judge path.

    ``expire_on_commit=False`` because a repository returns the row it wrote and
    the caller may read its id afterwards; the default would make that a second
    round trip to a remote database for a value we already have.
    """
    return async_sessionmaker(get_async_engine(), expire_on_commit=False)


def get_sync_sessionmaker() -> sessionmaker[Session]:
    """Session factory for the product path. Same reasoning as the async one."""
    return sessionmaker(get_sync_engine(), expire_on_commit=False)


async def warm_up_async() -> bool:
    """
    Open one connection before the first judged call, and report the round trip.

    Design §Storage: the cold start is paid here rather than inside the first
    call being timed. Returns whether the log is usable, and **never raises** —
    an unreachable database costs rows, not a run. An entry point that would
    rather stop than run unlogged can act on the ``False``.
    """
    if not is_enabled():
        return False
    started = time.perf_counter()
    try:
        async with get_async_engine().connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as exc:
        logger.warning(
            "Call log unreachable at %s — writes will be skipped (%s: %s)",
            safe_target(),
            type(exc).__name__,
            redact(exc),
        )
        return False
    elapsed_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "Call log connected to %s in %.0f ms (asyncpg)", safe_target(), elapsed_ms
    )
    return True


def warm_up_sync() -> bool:
    """Synchronous counterpart of :func:`warm_up_async`, for the product path."""
    if not is_enabled():
        return False
    started = time.perf_counter()
    try:
        with get_sync_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        logger.warning(
            "Call log unreachable at %s — writes will be skipped (%s: %s)",
            safe_target(),
            type(exc).__name__,
            redact(exc),
        )
        return False
    elapsed_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "Call log connected to %s in %.0f ms (psycopg)", safe_target(), elapsed_ms
    )
    return True


async def dispose_async() -> None:
    """
    Return the async pool's connections. Safe to call when nothing was built.

    Worth calling at exit: in *session* mode a pooler connection is held until
    it is released, so a process that leaves without disposing keeps occupying
    slots on a shared, finite pooler.
    """
    global _async_engine
    with _lock:
        engine, _async_engine = _async_engine, None
    if engine is not None:
        await engine.dispose()


def dispose_sync() -> None:
    """Synchronous counterpart of :func:`dispose_async`."""
    global _sync_engine
    with _lock:
        engine, _sync_engine = _sync_engine, None
    if engine is not None:
        engine.dispose()
