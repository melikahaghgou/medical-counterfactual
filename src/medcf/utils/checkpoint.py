"""Checkpoint format shared by all training scripts.

Every checkpoint is a dictionary containing at least the model ``state_dict``,
the fully resolved config, the git commit hash, and the run timestamp. Storing
the config inside the checkpoint means an evaluator can rebuild the exact model
without being handed a separate YAML file.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from medcf.paths import resolve
from medcf.utils.git import get_git_commit, get_git_dirty


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    config: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    step: int = 0,
    epoch: int = 0,
    model_name: str | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Serialise a training state to ``path`` and return the resolved path."""
    out_path = resolve(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "format_version": 1,
        "model_name": model_name or type(model).__name__,
        "model_state": model.state_dict(),
        "config": config,
        "git_commit": get_git_commit(),
        "git_dirty": get_git_dirty(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "step": step,
        "epoch": epoch,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    if extra is not None:
        payload["extra"] = extra

    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint dictionary written by :func:`save_checkpoint`."""
    in_path = resolve(path)
    if not in_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {in_path}")
    return torch.load(in_path, map_location=map_location, weights_only=False)


__all__ = ["save_checkpoint", "load_checkpoint"]
