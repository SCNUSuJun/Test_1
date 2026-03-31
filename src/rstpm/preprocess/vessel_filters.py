"""Filter rows by AIS vessel type code ranges (e.g. cargo / tanker)."""

from __future__ import annotations

import logging
from typing import Any, Mapping

import pandas as pd

from rstpm.domain import constants as C

logger = logging.getLogger(__name__)


def filter_vessel_types(df: pd.DataFrame, preprocess_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """
    Keep rows whose vessel type falls in configured closed ranges.

    If ``vessel_filters.enabled`` is false, returns ``df`` unchanged.
    If the canonical column is missing, logs a warning and returns ``df`` unchanged (no silent drop-all).
    """
    block = preprocess_cfg.get("vessel_filters") or {}
    if not block.get("enabled", False):
        return df
    col = str(block.get("canonical_column") or C.COL_VESSEL_TYPE)
    if col not in df.columns:
        logger.warning(
            "vessel_filters enabled but column %r missing; skipping vessel type filter", col
        )
        return df
    ranges = block.get("allowed_type_ranges") or []
    if not ranges:
        return df
    vt = pd.to_numeric(df[col], errors="coerce")
    mask = pd.Series(False, index=df.index)
    for pair in ranges:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        lo, hi = float(pair[0]), float(pair[1])
        mask = mask | (vt >= lo) & (vt <= hi)
    out = df.loc[mask].copy()
    return out
