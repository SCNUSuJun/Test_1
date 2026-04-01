"""Formal artifact filenames and partition keys (RSTPM_正式方案报告 §5.3, §3.3)."""

from __future__ import annotations

from typing import Any, Mapping

# --- Clean points (per day) ---
CLEAN_POINTS_FILENAME = "points.parquet"
LEGACY_CLEAN_POINTS_FILENAME = "clean.parquet"

# --- Merged resampled (region-level, no date folder) ---
MERGED_RESAMPLED_FILENAME = "all_voyages.parquet"

# --- CDDTW / downstream static partition (under each artifact kind) ---
DEFAULT_STATIC_PARTITION = "static"


def static_artifact_partition(cfg: Mapping[str, Any]) -> str:
    """Partition folder name for clustering, datasets, scalers, models after merged pipeline."""
    ev = cfg.get("eval") or {}
    art = ev.get("artifacts") or {}
    return str(art.get("static_partition", DEFAULT_STATIC_PARTITION))


def clustering_train_year(cfg: Mapping[str, Any]) -> int:
    """Calendar year whose AIS rows may inform CDDTW (正式方案 §20.3)."""
    ev = cfg.get("eval") or {}
    cl = ev.get("clustering") or {}
    return int(cl.get("train_year_only", (ev.get("train_year") or 2023)))

