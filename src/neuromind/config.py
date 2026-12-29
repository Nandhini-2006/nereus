"""YAML configuration loading, recursive merging, and path resolution."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from neuromind.constants import PROJECT_ROOT


def resolve_path(path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path relative to project root (or given base_dir)."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (base_dir or PROJECT_ROOT) / p


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping with clear error messages."""
    full_path = resolve_path(path)
    if not full_path.exists():
        raise FileNotFoundError(f"Config file not found: {full_path}")
    with full_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at root of {full_path}, got {type(data).__name__}")
    return data


def save_yaml(data: dict[str, Any], path: str | Path) -> Path:
    """Save a dict as formatted YAML."""
    full_path = resolve_path(path)
    full_path.parent.mkdir(parents=True, exist_ok=True)
    with full_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    return full_path


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override keys into a copy of base."""
    result = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = deepcopy(v)
    return result


def apply_dot_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply CLI overrides of the form `section.key=value`."""
    if not overrides:
        return cfg
    result = deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'; expected key=value format")
        key_path, raw_value = item.split("=", 1)
        parsed_value = yaml.safe_load(raw_value)
        parts = key_path.strip().split(".")
        cursor = result
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = parsed_value
    return result
