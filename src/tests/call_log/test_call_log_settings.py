"""
What the application registers with the call log, and what the log does with it
(#588). Nothing here connects to anything.
"""
import subprocess
import sys

import pytest

from ai_common.call_log import engine as engine_module
from ai_common.call_log import settings as settings_module
from ai_common.call_log import sweep
from ai_common.call_log.capture import context as context_module
from ai_common.call_log.settings import CallLogSettings, register, registered

SECRET_URL = "postgresql://user:hunter2@db.invalid:5432/postgres"
SECRET_KEY = "sk-or-hunter3"


def settings(**fields) -> CallLogSettings:
    return CallLogSettings(**{
        "project": "a-project",
        "db_url": lambda: SECRET_URL,
        "openrouter_api_key": lambda: SECRET_KEY,
        "code_version": lambda: ("c6cf492", ["src/x.py"]),
        **fields,
    })


@pytest.fixture(autouse=True)
def _nothing_registered(monkeypatch):
    monkeypatch.setattr(settings_module, "_registered", None)
    monkeypatch.setattr(engine_module, "_under_pytest", lambda: False)


def test_with_nothing_registered_the_log_is_off_and_nothing_raises():
    assert registered() is None
    assert engine_module.is_enabled() is False
    assert engine_module.raw_url() == ""
    assert engine_module.safe_target() == "<no DB_URL>"
    assert sweep._resolve_key(None) is None


def test_the_log_takes_its_url_its_key_and_its_run_row_from_what_is_registered(monkeypatch):
    register(settings(db_url=lambda: f"  {SECRET_URL}\n"))

    assert engine_module.is_enabled() is True
    assert engine_module.raw_url() == SECRET_URL
    assert engine_module.safe_target() == "db.invalid:5432/postgres"
    assert sweep._resolve_key(None) == SECRET_KEY
    row = context_module._build_run_row()
    assert (row.project, row.commit_sha, row.git_dirty_paths) == (
        "a-project", "c6cf492", ["src/x.py"],
    )


@pytest.mark.parametrize("url", ["", "  \n"])
def test_an_empty_url_is_a_log_that_is_off(url):
    register(settings(db_url=lambda: url))
    assert engine_module.is_enabled() is False


def test_a_test_run_never_writes_whatever_is_registered(monkeypatch):
    """Trap 5: the structural guard stands before the settings are asked at all."""
    monkeypatch.undo()
    asked = []
    monkeypatch.setattr(
        settings_module, "_registered", settings(db_url=lambda: asked.append(1) or SECRET_URL)
    )

    assert engine_module.is_enabled() is False
    assert asked == []


def test_registering_asks_for_nothing_and_shows_no_secret():
    def ask():
        raise AssertionError("asked at registration")

    lazy = settings(db_url=ask, openrouter_api_key=ask, code_version=ask)
    register(lazy)

    assert registered() is lazy
    shown = repr(settings())
    assert "hunter2" not in shown and "hunter3" not in shown


def test_a_second_registration_replaces_the_first():
    register(settings())
    register(settings(db_url=lambda: ""))
    assert engine_module.is_enabled() is False


@pytest.mark.parametrize("project", ["", "it's", "a b", "a;b", "-a", "a\n", "a" * 64, None, 7])
def test_a_project_name_that_cannot_stand_in_the_session_setting_is_refused(project):
    with pytest.raises(ValueError, match="project must be 1 to 63"):
        settings(project=project)


@pytest.mark.parametrize("project", ["clause-and-effect", "ask.your_db", "a", "7", "a" * 63])
def test_a_plain_project_name_is_taken(project):
    assert settings(project=project).project == project


def test_a_connection_is_stamped_with_the_registered_project():
    executed = []

    class Cursor:
        def execute(self, statement):
            executed.append(statement)

        def close(self):
            pass

    class Connection:
        def cursor(self):
            return Cursor()

        def commit(self):
            executed.append("commit")

    register(settings(project="another-project"))
    engine_module._apply_session_settings(Connection(), None)

    assert executed == [
        "SET statement_timeout = '10s'",
        "SET application_name = 'another-project'",
        "commit",
    ]


def test_importing_the_settings_and_the_seam_loads_no_storage_and_no_client():
    """The cheap path: an application may import both on every model call."""
    loaded = subprocess.run(
        [sys.executable, "-c", (
            "import sys, ai_common.call_log.settings, ai_common.call_log.run\n"
            "print(sorted({'sqlalchemy', 'httpx', 'langchain_core'} & set(sys.modules)))"
        )],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert loaded == "[]"
