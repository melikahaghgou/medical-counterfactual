"""Canonical filesystem locations for the project.

All paths are resolved against the repository root so scripts behave the same
regardless of the working directory they are launched from.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data" / "HAM10000"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
CONFIGS_DIR = PROJECT_ROOT / "configs"


def resolve(path: str | Path, base: Path = PROJECT_ROOT) -> Path:
    """Resolve ``path`` against ``base`` unless it is already absolute."""
    path = Path(path)
    return path if path.is_absolute() else (base / path).resolve()


__all__ = [
    "PROJECT_ROOT",
    "DATA_ROOT",
    "OUTPUTS_DIR",
    "CHECKPOINTS_DIR",
    "CONFIGS_DIR",
    "resolve",
]
