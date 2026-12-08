"""Small helpers that record the git revision a run was produced from."""

from __future__ import annotations

import subprocess
from pathlib import Path

from medcf.paths import PROJECT_ROOT


def _run_git(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def get_git_commit(cwd: Path | None = None) -> str:
    """Return the current commit hash, or ``"unknown"`` outside a repo."""
    commit = _run_git(["rev-parse", "HEAD"], cwd or PROJECT_ROOT)
    return commit or "unknown"


def get_git_dirty(cwd: Path | None = None) -> bool:
    """Return whether the working tree has uncommitted changes."""
    status = _run_git(["status", "--porcelain"], cwd or PROJECT_ROOT)
    return bool(status)


__all__ = ["get_git_commit", "get_git_dirty"]
