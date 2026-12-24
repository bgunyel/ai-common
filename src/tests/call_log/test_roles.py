"""`roles.sql` grants the writer exactly the columns the call log's statements use.

A missing one would cost rows: the log never breaks the application, so a refused
statement is a counted miss and a warning. One too many would let an application
read what it has no need to, such as costs or a model's text.

The columns are taken from the statements themselves, so no database is needed.
"""
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy.dialects.postgresql.dml import OnConflictDoNothing
from sqlalchemy.sql import visitors
from sqlalchemy.sql.dml import Insert, Update
from sqlalchemy.sql.schema import Column

import ai_common.call_log
from ai_common.call_log.models.llm_log import EnrichmentOutcome, LlmAttempt, LlmCall, LlmRun
from ai_common.call_log.repos import statements

SQL = re.sub(r'--[^\n]*', '', (Path(ai_common.call_log.__file__).parent / 'roles.sql').read_text())
TABLES = {model.__table__.name: model.__table__ for model in (LlmRun, LlmCall, LlmAttempt)}
SOME_ID = uuid.uuid4()
NOW = datetime(2026, 12, 24, tzinfo=UTC)

# Every statement an application sends. `test_no_statement_is_missing_here` holds
# this list to the module.
STATEMENTS = {
    'insert_run': [statements.insert_run(LlmRun(run_id=SOME_ID))],
    'finish_run': [statements.finish_run(SOME_ID, finished_at=NOW, seam_matched=1, seam_unmatched=0)],
    'insert_call': [statements.insert_call(LlmCall(call_id=SOME_ID, run_id=SOME_ID))],
    'insert_attempt': [statements.insert_attempt(LlmAttempt(attempt_id=SOME_ID, run_id=SOME_ID))],
    'enrich_attempt': [
        statements.enrich_attempt(SOME_ID, outcome=EnrichmentOutcome.FOUND, generation_record={'data': {}}),
        statements.enrich_attempt(SOME_ID, outcome=EnrichmentOutcome.ABSENT),
        statements.enrich_attempt(SOME_ID, outcome=EnrichmentOutcome.UNREACHABLE),
    ],
    'defer_enrichment': [statements.defer_enrichment(SOME_ID)],
    'newest_pending': [statements.newest_pending('openrouter', project='p')],
    'pending_enrichment': [statements.pending_enrichment('openrouter', project='p', limit=1)],
}


def _name(column):
    return getattr(column, 'name', column)


def _columns(element):
    return {
        (column.table.name, column.name)
        for column in visitors.iterate(element)
        if isinstance(column, Column)
    }


def _used(statement):
    """The columns the statement reads, and those it updates."""
    if isinstance(statement, Insert):
        conflict = statement._post_values_clause
        if conflict is None:
            return set(), set()
        assert isinstance(conflict, OnConflictDoNothing)
        # Postgres asks for SELECT on the columns a conflict is looked up by.
        return {(statement.table.name, _name(column)) for column in conflict.inferred_target_elements}, set()
    if isinstance(statement, Update):
        table = statement.table
        updated = {(table.name, _name(column)) for column in statement._values}
        # SQLAlchemy adds these to every UPDATE itself.
        updated |= {(table.name, column.name) for column in table.columns if column.onupdate is not None}
        read = set()
        for part in (*statement._where_criteria, *statement._values.values()):
            read |= _columns(part)
        return read, updated
    return _columns(statement), set()


def _granted(role, privilege):
    """The columns `roles.sql` grants the role that privilege on, by name."""
    found = set()
    for privileges, tables, roles in re.findall(r'GRANT\s+(.*?)\s+ON\s+(llm_log\..*?)\s+TO\s+(.*?);', SQL, re.DOTALL):
        if role not in re.split(r'[,\s]+', roles):
            continue
        columns = re.search(privilege + r'\s*\((.*?)\)', privileges, re.DOTALL)
        if columns:
            for table in re.findall(r'llm_log\.(\w+)', tables):
                found |= {(table, name) for name in re.findall(r'\w+', columns.group(1))}
    return found


def _granted_on_whole_tables(role):
    return {
        (privileges, table)
        for privileges, tables, roles in re.findall(r'GRANT\s+([A-Z, ]+?)\s+ON\s+(llm_log\..*?)\s+TO\s+(.*?);', SQL, re.DOTALL)
        if role in re.split(r'[,\s]+', roles)
        for table in re.findall(r'llm_log\.(\w+)', tables)
    }


def test_no_statement_is_missing_here():
    public = {
        name
        for name, value in vars(statements).items()
        if getattr(value, '__module__', None) == statements.__name__
        and not name.startswith('_')
        and getattr(value, '__annotations__', {}).get('return') in ('PostgresInsert', 'Update', 'Select')
    }

    assert public - {'enrichment_write'} == set(STATEMENTS)  # it calls two of the others


def test_the_writer_reads_exactly_what_the_statements_read():
    read = set().union(*(_used(s)[0] for group in STATEMENTS.values() for s in group))

    assert _granted('llm_log_writer', 'SELECT') == read


def test_the_writer_updates_exactly_what_the_statements_update():
    updated = set().union(*(_used(s)[1] for group in STATEMENTS.values() for s in group))

    assert _granted('llm_log_writer', 'UPDATE') == updated


def test_the_writer_may_add_rows_to_each_table_and_nothing_else_on_a_whole_table():
    assert _granted_on_whole_tables('llm_log_writer') == {('INSERT', table) for table in TABLES}


def test_the_reader_may_only_read():
    assert _granted_on_whole_tables('llm_log_reader') == {('SELECT', table) for table in TABLES}
    assert _granted('llm_log_reader', 'SELECT') == _granted('llm_log_reader', 'UPDATE') == set()


@pytest.mark.parametrize(
    'column',
    ['cost', 'raw_output', 'error_message', 'prompt_sha256', 'metadata', 'generation_record', 'served_provider'],
)
def test_the_writer_cannot_read_results(column):
    assert any(column in table.columns for table in TABLES.values())
    assert column not in {name for _, name in _granted('llm_log_writer', 'SELECT')}
