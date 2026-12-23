"""
The command that creates and updates the call log's tables.

::

    DB_URL=... python -m ai_common.call_log.migrate upgrade head
    uv run --env-file .env python -m ai_common.call_log.migrate upgrade head

It is Alembic's own command line, so ``current``, ``history``, ``check`` and
``upgrade head --sql``, which prints the SQL and applies nothing, work too. It
needs ``ai-common[call-log-migrations]``.

**There is no ``alembic.ini``.** The migrations ship inside this package, so an
application that depends on it has none of its own to point at them, and what an
ini would say is said here.

**The database's URL is read from the environment and from nowhere else.** This
is a command and not the log: no application is running that could have registered
its settings.

A new revision is written in this repository, not in an application's: its file
would land in the installed package.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path

from alembic.config import CommandLine, Config

from ai_common.call_log.settings import CallLogSettings, register

MIGRATIONS = Path(__file__).resolve().parent / "migrations"


def alembic_config(**kwargs) -> Config:
    """What an ``alembic.ini`` would have said."""
    config = Config(**kwargs)
    # The `%%` is configparser's escaping. Date first, so a listing is in order.
    config.set_main_option("script_location", str(MIGRATIONS).replace("%", "%%"))
    config.set_main_option("path_separator", "os")
    config.set_main_option(
        "file_template",
        "%%(year)d_%%(month).2d_%%(day).2d_%%(hour).2d%%(minute).2d-%%(rev)s_%%(slug)s",
    )
    return config


def register_the_environments_url() -> None:
    register(CallLogSettings(
        project="call-log-migrations",
        db_url=lambda: os.environ.get("DB_URL", ""),
        openrouter_api_key=lambda: "",
        code_version=lambda: ("unknown", ["<a migration, not an application>"]),
    ))


def main(argv: Sequence[str] | None = None) -> None:
    command_line = CommandLine(prog="python -m ai_common.call_log.migrate")
    options = command_line.parser.parse_args(argv)
    if not hasattr(options, "cmd"):
        command_line.parser.error("a command is needed, such as: upgrade head")
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    register_the_environments_url()
    command_line.run_cmd(alembic_config(cmd_opts=options), options)


if __name__ == "__main__":
    main()
