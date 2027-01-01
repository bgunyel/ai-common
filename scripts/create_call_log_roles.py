"""Create the call log's tables and its two roles in one Postgres database.

Look first. This changes nothing, and says which database it is:

    uv run --all-groups python scripts/create_call_log_roles.py --admin-env FILE

Then create the tables and the roles, or bring them up to date:

    uv run --all-groups python scripts/create_call_log_roles.py --admin-env FILE --write-env FILE --apply

--admin-env holds DB_URL, with a login that may create a schema and a role.
--write-env gets CALL_LOG_DB_URL (llm_log_writer, for the applications) and
CALL_LOG_READER_DB_URL (llm_log_reader, for the analysis). Its other lines stay.

The passwords are made here, go only into that file, and are never printed. The
database is sent their hashes. A role that already exists keeps its password, so
that running this again does not lock out the applications that use it. Pass
--new-passwords to change both.
"""
import argparse
import os
import re
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import psycopg
from psycopg import sql

import ai_common.call_log

ROLES_SQL = Path(ai_common.call_log.__file__).parent / 'roles.sql'
SETTING_BY_ROLE = {
    'llm_log_writer': 'CALL_LOG_DB_URL',
    'llm_log_reader': 'CALL_LOG_READER_DB_URL',
}


def read_admin_url(path: Path) -> str:
    values = [line.partition('=')[2].strip().strip('"\'')
              for line in path.read_text().splitlines() if re.match(r'\s*DB_URL\s*=', line)]
    if len(values) != 1 or not values[0]:
        sys.exit(f'{path} must hold DB_URL once; it holds it {len(values)} times or empty.')
    return re.sub(r'^postgres(ql)?(\+\w+)?://', 'postgresql://', values[0])


def role_url(admin_url: str, role: str, password: str) -> str:
    """The admin's address with another login.

    On Supabase's pooler a login is `<role>.<project>`, so that ending is kept.
    """
    parts = urlsplit(admin_url)
    project = (parts.username or '').partition('.')[2]
    login = f'{role}.{project}' if project else role
    host = parts.netloc.rpartition('@')[2]
    return urlunsplit((parts.scheme, f'{login}:{password}@{host}', parts.path, parts.query, ''))


def look(conn: psycopg.Connection) -> set[str]:
    """Say which database this is and what is there. Returns the roles that exist."""
    info = conn.info
    print(f'Database: {info.host}:{info.port}/{info.dbname}, as {info.user}')
    print('Schemas and their tables:')
    for schema, count in conn.execute(
        "SELECT n.nspname, count(c.oid) FROM pg_namespace n "
        "LEFT JOIN pg_class c ON c.relnamespace = n.oid AND c.relkind IN ('r', 'p') "
        "WHERE n.nspname NOT LIKE 'pg\\_%' AND n.nspname <> 'information_schema' GROUP BY 1 ORDER BY 1"
    ):
        print(f'  {schema}: {count}')
    revision = None
    if conn.execute("SELECT to_regclass('llm_log.alembic_version')").fetchone()[0]:
        revision = conn.execute('SELECT version_num FROM llm_log.alembic_version').fetchone()
    print(f'The call log: {"revision " + revision[0] if revision else "not there"}')
    existing = {name for name, in conn.execute(
        'SELECT rolname FROM pg_roles WHERE rolname = ANY(%s)', [list(SETTING_BY_ROLE)])}
    print(f'Its roles: {", ".join(sorted(existing)) or "not there"}')
    return existing


def check_target(path: Path) -> None:
    """Refuse a file that git could pick up: it is going to hold passwords."""
    if not path.parent.is_dir():
        sys.exit(f'{path.parent} is not a folder.')
    git = ['git', '-C', str(path.parent)]
    inside = subprocess.run([*git, 'rev-parse', '--is-inside-work-tree'], capture_output=True, text=True)
    if inside.stdout.strip() == 'true' and subprocess.run([*git, 'check-ignore', '-q', path.name]).returncode != 0:
        sys.exit(f'{path} is not ignored by git, and it would hold passwords.')


def read_settings(path: Path) -> dict[str, str]:
    lines = path.read_text().splitlines() if path.exists() else []
    pairs = (line.partition('=') for line in lines)
    return {name.strip(): value.strip() for name, _, value in pairs if name.strip() in TRIES}


def write_settings(path: Path, settings: dict[str, str]) -> None:
    lines = path.read_text().splitlines() if path.exists() else []
    kept = [line for line in lines if line.partition('=')[0].strip() not in settings]
    text = '\n'.join([*kept, *(f'{name}={value}' for name, value in settings.items())]) + '\n'
    # mkstemp makes the file readable by its owner only.
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.')
    with os.fdopen(handle, 'w') as file:
        file.write(text)
    os.replace(temporary, path)


def create(admin_url: str, conn: psycopg.Connection, needs_password: list[str]) -> dict[str, str]:
    subprocess.run(
        [sys.executable, '-m', 'ai_common.call_log.migrate', 'upgrade', 'head'],
        env={**os.environ, 'DB_URL': admin_url}, check=True,
    )
    settings = {}
    with conn.transaction():
        conn.execute(ROLES_SQL.read_text())
        for role in needs_password:
            password = secrets.token_hex(24)
            hashed = conn.pgconn.encrypt_password(password.encode(), role.encode(), b'scram-sha-256')
            conn.execute(sql.SQL('ALTER ROLE {} PASSWORD {}').format(sql.Identifier(role), hashed.decode()))
            settings[SETTING_BY_ROLE[role]] = role_url(admin_url, role, password)
    return settings


def check_privileges(conn: psycopg.Connection) -> None:
    others = [name for name, in conn.execute(
        "SELECT rolname FROM pg_roles r WHERE has_schema_privilege(r.oid, 'llm_log', 'USAGE') "
        "AND NOT rolsuper AND rolname NOT LIKE 'pg\\_%%' AND rolname <> ALL(%s) "
        "AND oid <> (SELECT nspowner FROM pg_namespace WHERE nspname = 'llm_log') ORDER BY 1",
        [list(SETTING_BY_ROLE)])]
    print(f'Other roles that can reach the schema: {", ".join(others) or "none"}')


# What each role is tried with, and whether the database has to allow it. None of
# them returns or changes a row.
TRIES = {
    'CALL_LOG_DB_URL': [
        ('SELECT attempt_id FROM llm_log.llm_attempt LIMIT 0', True),
        ('SELECT cost FROM llm_log.llm_call LIMIT 0', False),
        ('UPDATE llm_log.llm_call SET cost = 0 WHERE false', False),
        ('DELETE FROM llm_log.llm_attempt WHERE false', False),
    ],
    'CALL_LOG_READER_DB_URL': [
        ('SELECT cost FROM llm_log.llm_call LIMIT 0', True),
        ('SET default_transaction_read_only = off; UPDATE llm_log.llm_call SET cost = 0 WHERE false', False),
        ('SET default_transaction_read_only = off; DELETE FROM llm_log.llm_call WHERE false', False),
    ],
}


def check_logins(settings: dict[str, str]) -> bool:
    good = True
    for setting, url in settings.items():
        with psycopg.connect(url, connect_timeout=15, autocommit=True) as conn:
            for statement, allowed in TRIES[setting]:
                try:
                    for part in statement.split('; '):
                        conn.execute(part)
                    was_allowed = True
                except psycopg.errors.InsufficientPrivilege:
                    was_allowed = False
                good &= was_allowed == allowed
                print(f'  {"ok " if was_allowed == allowed else "BAD"} {setting}: '
                      f'{"may" if was_allowed else "may not"} {statement.rpartition("; ")[2]}')
    return good


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--admin-env', type=Path, required=True)
    parser.add_argument('--write-env', type=Path)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--new-passwords', action='store_true')
    args = parser.parse_args()
    # The migration's own lines come between these, also when piped.
    sys.stdout.reconfigure(line_buffering=True)
    if args.apply and args.write_env is None:
        parser.error('--apply needs --write-env')
    if args.write_env is not None:
        args.write_env = args.write_env.expanduser().absolute()
        check_target(args.write_env)

    admin_url = read_admin_url(args.admin_env.expanduser())
    with psycopg.connect(admin_url, connect_timeout=15, autocommit=True) as conn:
        existing = look(conn)
        if not args.apply:
            print('Nothing was changed. Add --write-env FILE --apply to create or update the tables and roles.')
            return
        print()
        needs_password = [role for role in SETTING_BY_ROLE if args.new_passwords or role not in existing]
        settings = create(admin_url, conn, needs_password)
        if settings:
            write_settings(args.write_env, settings)
            print(f'Written to {args.write_env}: {", ".join(settings)}')
        else:
            print('Both roles were there already and keep their passwords. Their permissions are up to date.')
        check_privileges(conn)
    settings = read_settings(args.write_env)
    for setting in TRIES.keys() - settings.keys():
        print(f'  not tried: {setting} is not in {args.write_env}')
    if not check_logins(settings):
        sys.exit('A role may do something it should not, or not do something it should.')
    print('Done.')


if __name__ == '__main__':
    main()
