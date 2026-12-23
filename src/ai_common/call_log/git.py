"""
``CallLogSettings.code_version`` for an application that is a git checkout.

::

    from functools import partial
    code_version = partial(git_version, Path(__file__).resolve().parents[1])

The application says where its checkout is. Counted from this file it would be the
environment's folder, since the log is an installed package (#588).
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

# Enough to judge a normal working tree by, without a mass refactor's file list
# in every run row.
MAX_DIRTY_PATHS = 50

GIT_UNAVAILABLE = "<git unavailable>"

# Seconds. Asked once per process, when its first row is built.
TIMEOUT = 10


def git_version(root: Path) -> tuple[str, list[str]]:
    """
    The current commit of the checkout at ``root``, and the paths that make its
    tree dirty.

    The paths and not a boolean, because a draft in another folder marks a run
    dirty even when everything that produced it is committed, and only the paths
    let a reader tell the two apart months later. An empty list is a clean tree.
    Git being unavailable reads as dirty, never as clean: ``("unknown",
    ["<git unavailable>"])``.

    **No inherited** ``GIT_*`` **variable reaches git.** One that a git hook sets,
    such as ``GIT_DIR``, outranks the folder and names another repository, whose
    commit would be recorded with nothing raised.
    """
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("GIT_")
    }
    # `status` otherwise refreshes the index and takes its lock to do it.
    environment["GIT_OPTIONAL_LOCKS"] = "0"

    def run(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args], cwd=root, env=environment,
                capture_output=True, text=True, timeout=TIMEOUT, check=False,
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
        # Not stripped: the first column of `status` is a space for a change
        # that is only in the worktree, and `record[3:]` counts it.
        return result.stdout if result.returncode == 0 else None

    head = run("rev-parse", "HEAD")
    if head is None:
        return "unknown", [GIT_UNAVAILABLE]
    # `-z`: without it git quotes a path that holds a space or a non-ASCII byte,
    # and the quoting would be recorded as part of the name.
    status = run("status", "--porcelain", "-z")
    if status is None:
        return head.strip(), [GIT_UNAVAILABLE]

    paths = []
    records = iter([record for record in status.split("\0") if record])
    for record in records:
        code, path = record[:2], record[3:]
        # A rename or a copy sends the old path as a second record.
        if "R" in code or "C" in code:
            path = f"{next(records, '?')} -> {path}"
        paths.append(path)
    if len(paths) > MAX_DIRTY_PATHS:
        paths = [*paths[:MAX_DIRTY_PATHS], f"… and {len(paths) - MAX_DIRTY_PATHS} more"]
    return head.strip(), paths
