"""
What the call log takes from the application it runs in, registered once.

The log serves more than one project, so it reads no configuration of its own:
no ``.env``, no settings class, no path counted from where its files lie (#588).
The application builds one :class:`CallLogSettings` and hands it to
:func:`register` before it enters the seam or makes a model call.

**Registered, and not passed along.** ``llm_call`` and the socket patch need the
settings too, and neither is given them by its caller: the patch stands under a
client the application never sees. Passing them would have meant an argument at
every model call (Bertan, 2026-12-23).

**Functions, and not values**, for the three that cost something or can fail.
Reading the application's settings can raise, and asking git is a subprocess, so
each is asked where the log is already guarded against it, and not at import: a
broken setting costs a warning and the rows, never the model call (#451, #491).
It also keeps the database's password and the key out of this object's ``repr``.

**Nothing registered means a disabled log**, as an absent database URL does: a
model call runs unlogged. The seam warns of it, because an application that
enters the seam meant to log.

**Registering without the optional install raises** (:func:`register`). The log
needs database packages that a plain ``ai-common`` does not bring, and an
application that registers settings meant to log.

Standard library only, since the cheap path imports it.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib.util import find_spec

# What goes between quotes in `SET application_name = '…'`, and what Postgres
# keeps of it: 63 bytes.
_PROJECT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")

# What the ``call-log`` extra installs, by the name it is imported under.
# ``test_call_log_install.py`` holds the two lists to each other.
_NEEDED = ("sqlalchemy", "asyncpg", "psycopg", "httpx")


@dataclass(frozen=True)
class CallLogSettings:
    """
    ``project``
        The application's name, stamped on every database connection, so that a
        session on the server can be traced back to it.
    ``db_url``
        The database's URL, or an empty string for a log that is off. A secret.
    ``openrouter_api_key``
        For the enrichment sweep, which is skipped on an empty string. A secret.
    ``code_version``
        The commit the application runs from, and the paths that make its tree
        dirty: what ``llm_run`` records. An application that cannot tell returns
        a path that says so, and never an empty list, which reads as clean.
    """

    project: str
    db_url: Callable[[], str]
    openrouter_api_key: Callable[[], str]
    code_version: Callable[[], tuple[str, list[str]]]

    def __post_init__(self) -> None:
        """Raises: a wrong name is the application's bug, found on its first run."""
        if not isinstance(self.project, str) or not _PROJECT.fullmatch(self.project):
            raise ValueError(
                "project must be 1 to 63 letters, digits, dots, dashes or underscores, "
                f"starting with a letter or digit: {self.project!r}"
            )


_registered: CallLogSettings | None = None


def register(settings: CallLogSettings) -> None:
    """
    Make ``settings`` the process's. A second call replaces the first, which
    reaches the gate and the sweep but not an engine that was built already.

    Raises ``ModuleNotFoundError`` when a package of the ``call-log`` extra is
    missing, and registers nothing. Without this the storage layer's failed
    import would be a warning on each model call (#491), which is right for a
    fault that appears in a running application and wrong for a dependency that
    was never installed. The packages are looked for and not imported, so
    registering stays cheap.
    """
    missing = [name for name in _NEEDED if find_spec(name) is None]
    if missing:
        raise ModuleNotFoundError(
            "The LLM call log needs the optional install: depend on "
            f"ai-common[call-log]. Missing here: {', '.join(missing)}.",
            name=missing[0],
        )
    global _registered
    _registered = settings


def registered() -> CallLogSettings | None:
    """The process's settings, or ``None`` when no application registered any."""
    return _registered
