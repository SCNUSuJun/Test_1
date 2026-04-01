"""Path helpers and YAML config merging."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import yaml

CONFIG_FILES_ROUND1 = (
    "base.yaml",
    "dataset.yaml",
    "regions.yaml",
    "preprocess.yaml",
    "clustering.yaml",
    "model.yaml",
    "training.yaml",
    "inference.yaml",
    "eval.yaml",
    "pipeline/offline_full.yaml",
    "pipeline/online_service.yaml",
)


def project_root_from_path(start: Path | None = None) -> Path:
    """Heuristic project root: directory containing configs/ or cwd."""
    cwd = (start or Path.cwd()).resolve()
    for p in [cwd, *cwd.parents]:
        if (p / "configs").is_dir():
            return p
    return cwd


def ensure_dir(path: Path) -> Path:
    """Create directory if missing; return path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML file; return empty dict if missing (optional configs)."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into base (mutates base)."""
    for k, v in override.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def load_merged_config(config_dir: Path) -> dict[str, Any]:
    """Load and merge all standard YAML files from config_dir (later wins)."""
    merged: dict[str, Any] = {}
    for name in CONFIG_FILES_ROUND1:
        path = config_dir / name
        part = load_yaml_file(path)
        deep_merge(merged, part)
    # Optional env override for raw root
    env_root = os.environ.get("AIS_DATA_ROOT", "").strip()
    if env_root:
        merged.setdefault("paths", {})
        merged["paths"]["raw_data_root"] = env_root
    return merged


def resolve_path(project_root: Path, p: str | Path) -> Path:
    """Resolve path; if relative, treat as relative to project_root."""
    path = Path(p)
    if path.is_absolute():
        return path
    return (project_root / path).resolve()
