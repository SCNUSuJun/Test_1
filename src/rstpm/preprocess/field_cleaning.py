"""Timestamp normalization and invalid AIS code handling."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.utils.time_utils import ensure_utc_datetime_series


def standardize_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure TIMESTAMP is UTC-naive datetime64."""
    out = df.copy()
    if C.COL_TIMESTAMP in out.columns:
        out[C.COL_TIMESTAMP] = ensure_utc_datetime_series(out[C.COL_TIMESTAMP])
    return out


def mark_invalid_heading_cog(df: pd.DataFrame) -> pd.DataFrame:
    """
    Treat Heading==511 and COG==360.0 as invalid (NaN + validity flags).

    Per AIS conventions and project non-negotiables.
    """
    out = df.copy()
    if C.COL_HEADING in out.columns:
        h = pd.to_numeric(out[C.COL_HEADING], errors="coerce")
        h_arr = h.to_numpy(dtype=float)
        invalid_h = np.isfinite(h_arr) & (h_arr == float(C.INVALID_HEADING_AIS))
        out[C.COL_HEADING_VALID] = ~invalid_h
        out.loc[invalid_h, C.COL_HEADING] = np.nan

    if C.COL_COG in out.columns:
        c = pd.to_numeric(out[C.COL_COG], errors="coerce")
        invalid_c = np.isfinite(c.to_numpy(dtype=float)) & np.isclose(
            c.to_numpy(dtype=float), C.INVALID_COG_AIS, rtol=0.0, atol=0.0
        )
        out[C.COL_COG_VALID] = ~invalid_c
        out.loc[invalid_c, C.COL_COG] = np.nan

    return out


def fill_core_missing_with_nan(df: pd.DataFrame) -> pd.DataFrame:
    """Replace empty strings / inf with NaN for numeric core columns."""
    out = df.copy()
    for col in (C.COL_LON, C.COL_LAT, C.COL_SOG, C.COL_COG, C.COL_HEADING):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def run_field_cleaning(df: pd.DataFrame, _cfg: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Ordered field cleaning: timestamps, missing coercion, invalid AIS codes."""
    out = standardize_timestamps(df)
    out = fill_core_missing_with_nan(out)
    out = mark_invalid_heading_cog(out)
    return out
