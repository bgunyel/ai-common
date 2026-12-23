"""
``git_version``, over real throwaway repositories. Their identity and settings
are given on the command line, so nothing of this machine's reaches them.
"""
import os
import subprocess
from pathlib import Path

import pytest

from ai_common.call_log.git import git_version


def git(root: Path, *args: str) -> str:
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    environment |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "-c", "commit.gpgsign=false", *args],
        cwd=root, env=environment, check=True, capture_output=True, text=True,
    ).stdout.strip()


def a_repository(root: Path, text: str) -> str:
    root.mkdir()
    git(root, "init", "-q")
    (root / "kept.txt").write_text(text)
    (root / "old name.txt").write_text("moved " * 50)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", text)
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def repository(tmp_path):
    return tmp_path / "here", a_repository(tmp_path / "here", "here")


def test_a_clean_checkout_is_its_commit_and_no_paths(repository):
    root, commit = repository
    assert git_version(root) == (commit, [])


def test_what_makes_it_dirty_is_named_as_it_is_spelled(repository):
    """A change only in the worktree, a rename, a space and a letter outside ASCII."""
    root, commit = repository
    (root / "kept.txt").write_text("changed")
    git(root, "mv", "old name.txt", "yeni ad\u0131.txt")
    (root / "untracked.txt").write_text("")

    assert git_version(root) == (
        commit, ["kept.txt", "old name.txt -> yeni ad\u0131.txt", "untracked.txt"],
    )


def test_a_long_list_is_cut_and_says_by_how_much(repository):
    root, _ = repository
    for n in range(53):
        (root / f"{n:02}.txt").write_text("")

    _, paths = git_version(root)

    assert len(paths) == 51
    assert paths[-1] == "\u2026 and 3 more"


@pytest.mark.parametrize("missing", ["not a checkout", "no such folder", "no git"])
def test_what_git_cannot_answer_reads_as_dirty(tmp_path, monkeypatch, missing):
    root = tmp_path
    if missing == "no such folder":
        root = tmp_path / "gone"
    if missing == "no git":
        monkeypatch.setenv("PATH", str(tmp_path))
    assert git_version(root) == ("unknown", ["<git unavailable>"])


def test_an_inherited_git_dir_names_no_other_repository(repository, tmp_path, monkeypatch):
    """What a git hook sets. It outranks the folder git is run in."""
    root, commit = repository
    other = a_repository(tmp_path / "other", "other")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "other" / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path / "other"))

    assert other != commit
    assert git_version(root) == (commit, [])
