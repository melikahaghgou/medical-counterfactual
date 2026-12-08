"""YAML configuration loading with optional inheritance.

A config file may contain a ``_base_`` key naming another YAML file (relative
to the including file). The base is loaded first and the including file is
deep-merged on top of it, which keeps shared sections such as ``data`` in one
place.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from medcf.paths import PROJECT_ROOT, resolve


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise TypeError(f"config root must be a mapping: {path}")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` and return a new dict."""
    merged = deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, resolving ``_base_`` inheritance."""
    config_path = resolve(path)
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")

    config = _read_yaml(config_path)
    base_ref = config.pop("_base_", None)
    if base_ref is None:
        return config

    base_path = resolve(base_ref, base=config_path.parent)
    return deep_merge(load_config(base_path), config)


def save_config(config: dict[str, Any], path: str | Path) -> Path:
    """Write ``config`` to ``path`` as YAML and return the resolved path."""
    out_path = resolve(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return out_path


def get(config: dict[str, Any], dotted: str, default: Any = None) -> Any:
    """Read a nested config value using a dotted key, e.g. ``train.lr``."""
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def resolve_paths(config: dict[str, Any], key: str = "paths") -> dict[str, Any]:
    """Resolve every entry under ``config[key]`` relative to the repo root."""
    paths = config.get(key)
    if not isinstance(paths, dict):
        return config
    config = deepcopy(config)
    config[key] = {name: str(resolve(value)) for name, value in paths.items()}
    return config


__all__ = [
    "PROJECT_ROOT",
    "deep_merge",
    "get",
    "load_config",
    "save_config",
    "resolve_paths",
]
