"""Ordered preprocessing: field cleaning → vessel type filter → quality filters → stay removal."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from rstpm.preprocess.field_cleaning import run_field_cleaning
from rstpm.preprocess.quality_filters import apply_quality_filters
from rstpm.preprocess.stay_points import run_stay_removal
from rstpm.preprocess.vessel_filters import filter_vessel_types


def run_preprocess_pipeline(df: pd.DataFrame, preprocess_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """
    Run Round-1 **point-level** pipeline aligned with paper preprocessing order.

    Canonical chain (noise → stay before voyages) at point level:

    1. Field cleaning: timestamps, missing coercion, invalid AIS direction codes
       (Heading=511, COG=360.0 → NaN).
    2. Optional vessel type filter (e.g. cargo/tanker codes) when enabled in config.
    3. Quality filters: geographic/SOG/COG validity, duplicates, time order, jump points.
    4. Stay segment removal.

    Voyage extraction and fixed-interval resampling are performed **after** this stage
    (see ``scripts/03_build_voyages.py`` / ``trajectory`` modules).
    """
    out = run_field_cleaning(df, preprocess_cfg)
    out = filter_vessel_types(out, preprocess_cfg)
    out = apply_quality_filters(out, preprocess_cfg)
    out = run_stay_removal(out, preprocess_cfg)
    return out
