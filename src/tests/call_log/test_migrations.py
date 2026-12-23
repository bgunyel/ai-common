"""
The migration and the models describe the same tables. No database is reached.

``upgrade head --sql`` prints what the migration would run, and SQLAlchemy prints
what the models would create. The two texts are compared whole: every column with
its type, nullability and default, every key, every index with its predicate. So a
column added to a model by an edit that never generated a migration is red here,
and so is a type or a default that differs, which Alembic's own ``check`` does not
all compare.

**It holds for one revision.** A second one will ``ALTER`` these tables, and its
text is then no longer the models'. :func:`test_there_is_one_revision` says so
instead of leaving a comparison that means less than it reads.

What this cannot see is the database: a migration that is a perfect description
of the models and was never applied passes. ``migrate current`` answers that.
"""
import io
import re

import pytest
from alembic import command
from alembic.config import CommandLine
from alembic.script import ScriptDirectory
from sqlalchemy.dialects.postgresql import psycopg
from sqlalchemy.schema import CreateIndex, CreateTable

from ai_common.call_log import migrate
from ai_common.call_log import settings as settings_module
from ai_common.call_log.models import Base

URL = "postgresql://user:hunter2@db.invalid:5432/postgres"


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    """The URL's host does not resolve, so a test that connected would fail and not write."""
    monkeypatch.setattr(settings_module, "_registered", None)
    monkeypatch.setenv("DB_URL", URL)
    migrate.register_the_environments_url()


def printed(run, *revision) -> list[str]:
    """The statements an offline command prints, each on one line."""
    out = io.StringIO()
    run(migrate.alembic_config(output_buffer=out), *revision, sql=True)
    text = re.sub(r"^--.*$", "", out.getvalue(), flags=re.MULTILINE)
    return [" ".join(statement.split()) for statement in text.split(";") if statement.strip()]


def of_the_models() -> list[str]:
    dialect = psycopg.dialect()
    ddl = []
    for table in Base.metadata.sorted_tables:
        ddl.append(CreateTable(table))
        ddl += [CreateIndex(index) for index in table.indexes]
    return [" ".join(str(item.compile(dialect=dialect)).split()) for item in ddl]


def test_there_is_one_revision():
    script = ScriptDirectory.from_config(migrate.alembic_config())
    assert len(list(script.walk_revisions())) == 1, (
        "A second revision alters the tables, so the comparison below no longer "
        "describes the chain. Fold the revisions, or compare a migrated database."
    )


def test_the_migration_creates_exactly_what_the_models_describe():
    statements = printed(command.upgrade, "head")

    created = [s for s in statements if "alembic_version" not in s and s not in ("BEGIN", "COMMIT")]
    assert created[0] == "CREATE SCHEMA IF NOT EXISTS llm_log"
    assert sorted(created[1:]) == sorted(of_the_models())
    assert len(created) == 1 + 3 + 5  # the schema, three tables, five indexes


def test_alembics_version_table_is_in_the_logs_schema():
    """Another project's chain in the same database has an ``alembic_version`` of its own."""
    about_it = [s for s in printed(command.upgrade, "head") if "alembic_version" in s]

    assert about_it[0].startswith("CREATE TABLE llm_log.alembic_version (")
    assert all("llm_log.alembic_version" in s for s in about_it)


def test_the_downgrade_drops_the_tables_and_touches_nothing_else():
    statements = printed(command.downgrade, "head:base")
    assert [s for s in statements if s.startswith("DROP TABLE")] == [
        "DROP TABLE llm_log.llm_call", "DROP TABLE llm_log.llm_run", "DROP TABLE llm_log.llm_attempt",
    ]
    assert all("llm_log." in s for s in statements if s not in (
        "BEGIN", "COMMIT", "CREATE SCHEMA IF NOT EXISTS llm_log",
    ))


@pytest.mark.parametrize(("url", "said"), [
    ("", "DB_URL is not set"),
    ("postgresql://user:hun@ter2@db.invalid/postgres", "DB_URL may not be read as written"),
])
def test_a_url_that_cannot_be_used_stops_the_command_and_is_not_shown(monkeypatch, url, said):
    monkeypatch.setenv("DB_URL", url)

    with pytest.raises(SystemExit) as stopped:
        printed(command.upgrade, "head")

    assert str(stopped.value).startswith(said)
    assert "hun" not in str(stopped.value) and "ter2" not in str(stopped.value)


def test_autogenerate_reads_no_table_that_is_not_the_logs(monkeypatch):
    """
    One it read and the models lack would be dropped by the next migration.
    ``env.py`` runs only inside Alembic, so its filter is taken from a run.
    """
    from alembic.runtime.environment import EnvironmentContext

    options = {}
    configure = EnvironmentContext.configure
    monkeypatch.setattr(
        EnvironmentContext, "configure",
        lambda self, *args, **kwargs: options.update(kwargs) or configure(self, *args, **kwargs),
    )
    printed(command.upgrade, "head")
    reads = options["include_name"]

    assert options["include_schemas"] is True
    assert reads("llm_log", "schema", {}) is True
    assert reads("public", "schema", {}) is False
    assert reads(None, "schema", {}) is False
    assert reads("llm_run", "table", {"schema_qualified_table_name": "llm_log.llm_run"}) is True
    assert reads("orders", "table", {"schema_qualified_table_name": "llm_log.orders"}) is False


def test_the_command_is_alembics_own_and_hands_it_the_packages_migrations(monkeypatch):
    seen = []
    monkeypatch.setattr(CommandLine, "run_cmd", lambda self, config, options: seen.append((config, options)))

    migrate.main(["upgrade", "head", "--sql"])

    (config, options), = seen
    assert (options.revision, options.sql) == ("head", True)
    assert config.get_main_option("script_location").endswith("ai_common/call_log/migrations")


def test_the_command_with_nothing_to_do_says_what_it_needs(capsys):
    with pytest.raises(SystemExit):
        migrate.main([])
    assert "such as: upgrade head" in capsys.readouterr().err
