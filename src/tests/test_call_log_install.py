"""The call log is an optional install, and a plain ``ai-common`` works without it."""
import re
import subprocess
import sys
from importlib.metadata import metadata, requires

import pytest

from ai_common.call_log import settings as settings_module
from ai_common.call_log.settings import CallLogSettings, register, registered

#: Import name -> distribution, for what the ``call-log`` extra must bring.
NEEDED = {
    'sqlalchemy': 'sqlalchemy',
    'asyncpg': 'asyncpg',
    'psycopg': 'psycopg',
    'httpx': 'httpx',
}


def settings(**fields) -> CallLogSettings:
    return CallLogSettings(**{
        'project': 'a-project',
        'db_url': lambda: 'postgresql://user:hunter2@db.invalid/postgres',
        'openrouter_api_key': lambda: 'sk-or-hunter3',
        'code_version': lambda: ('c6cf492', []),
        **fields,
    })


@pytest.fixture(autouse=True)
def _nothing_registered(monkeypatch):
    monkeypatch.setattr(settings_module, '_registered', None)


def required_by(extra: str | None) -> set[str]:
    """The distributions the installed metadata asks for under ``extra``, or under none."""
    found = set()
    for line in requires('ai-common'):
        name = re.match(r'[A-Za-z0-9._-]+', line).group().lower()
        marker = re.search(r'''extra == ['"]([^'"]+)['"]''', line)
        if (marker.group(1) if marker else None) == extra:
            found.add(name)
    return found


def test_the_extra_brings_every_package_that_register_looks_for():
    assert set(settings_module._NEEDED) == set(NEEDED)
    assert required_by('call-log') == set(NEEDED.values())


def test_a_plain_install_asks_for_no_database_package():
    assert not required_by(None) & {'sqlalchemy', 'asyncpg', 'psycopg', 'alembic'}


def test_the_migrations_extra_adds_alembic():
    assert 'alembic' in required_by('call-log-migrations')
    assert set(metadata('ai-common').get_all('Provides-Extra')) == {'call-log', 'call-log-migrations'}


@pytest.mark.parametrize('absent', [['asyncpg'], ['sqlalchemy', 'psycopg'], list(NEEDED)])
def test_registering_without_the_install_raises_and_names_it(monkeypatch, absent):
    real = settings_module.find_spec
    monkeypatch.setattr(
        settings_module, 'find_spec', lambda name: None if name in absent else real(name)
    )

    with pytest.raises(ModuleNotFoundError, match=re.escape('depend on ai-common[call-log].')) as caught:
        register(settings())

    assert str(caught.value).endswith(
        f"Missing here: {', '.join(name for name in NEEDED if name in absent)}."
    )
    assert registered() is None


def test_registering_with_the_install_imports_none_of_it():
    """In a process of its own: this one has loaded half the dependency tree already."""
    printed = subprocess.run(
        [sys.executable, '-c', (
            'import sys\n'
            'from ai_common.call_log.settings import CallLogSettings, register, registered\n'
            "register(CallLogSettings('p', lambda: '', lambda: '', lambda: ('', [])))\n"
            "print(registered().project, sorted({'sqlalchemy', 'asyncpg', 'psycopg', 'httpx', "
            "'langchain_core'} & set(sys.modules)))"
        )],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert printed == 'p []'


def test_registering_asks_for_nothing_and_shows_no_secret():
    def ask():
        raise AssertionError('asked at registration')

    lazy = settings(db_url=ask, openrouter_api_key=ask, code_version=ask)
    register(lazy)

    assert registered() is lazy
    shown = repr(settings())
    assert 'hunter2' not in shown and 'hunter3' not in shown


def test_a_second_registration_replaces_the_first():
    register(settings())
    second = settings(project='another')
    register(second)
    assert registered() is second


@pytest.mark.parametrize('project', ['', "it's", 'a b', 'a;b', '-a', 'a\n', 'a' * 64, None, 7])
def test_a_project_name_that_cannot_stand_in_the_session_setting_is_refused(project):
    with pytest.raises(ValueError, match='project must be 1 to 63'):
        settings(project=project)


@pytest.mark.parametrize('project', ['clause-and-effect', 'a.plain_name', 'a', '7', 'a' * 63])
def test_a_plain_project_name_is_taken(project):
    assert settings(project=project).project == project
