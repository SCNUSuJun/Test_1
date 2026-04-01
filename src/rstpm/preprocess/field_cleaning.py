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


def _invalid_codes_list(cfg: Mapping[str, Any] | None, key: str, default: list[float]) -> list[float]:
    block = (cfg or {}).get("invalid_ais_codes") or {}
    raw = block.get(key)
    if raw is None:
        return list(default)
    return [float(x) for x in raw]


def mark_invalid_heading_cog(df: pd.DataFrame, cfg: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """
    Treat configured Heading / COG sentinels as invalid (NaN + validity flags).

    Defaults: Heading==511, COG==360.0 (正式方案 §4、§8.1).
    """
    out = df.copy()
    head_codes = _invalid_codes_list(cfg, "heading", [float(C.INVALID_HEADING_AIS)])
    cog_codes = _invalid_codes_list(cfg, "cog", [float(C.INVALID_COG_AIS)])

    if C.COL_HEADING in out.columns:
        h = pd.to_numeric(out[C.COL_HEADING], errors="coerce")
        h_arr = h.to_numpy(dtype=float)
        invalid_h = np.zeros(len(h_arr), dtype=bool)
        for code in head_codes:
            invalid_h |= np.isfinite(h_arr) & (h_arr == code)
        out[C.COL_HEADING_VALID] = ~invalid_h
        out.loc[invalid_h, C.COL_HEADING] = np.nan

    if C.COL_COG in out.columns:
        c = pd.to_numeric(out[C.COL_COG], errors="coerce")
        c_arr = c.to_numpy(dtype=float)
        invalid_c = np.zeros(len(c_arr), dtype=bool)
        for code in cog_codes:
            invalid_c |= np.isfinite(c_arr) & np.isclose(c_arr, code, rtol=0.0, atol=0.0)
        out[C.COL_COG_VALID] = ~invalid_c
        out.loc[invalid_c, C.COL_COG] = np.nan

    return out


def mark_invalid_sog(df: pd.DataFrame, cfg: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """SOG sentinel (e.g. 102.3 kn) -> NaN + ``SOG_valid`` flag (正式方案 §4、§8.1)."""
    if C.COL_SOG not in df.columns:
        return df
    out = df.copy()
    sog_codes = _invalid_codes_list(cfg, "sog", [float(C.INVALID_SOG_AIS)])
    s = pd.to_numeric(out[C.COL_SOG], errors="coerce").to_numpy(dtype=float)
    invalid = np.zeros(len(s), dtype=bool)
    for code in sog_codes:
        invalid |= np.isfinite(s) & np.isclose(s, float(code), rtol=0.0, atol=1e-5)
    out[C.COL_SOG_VALID] = ~invalid
    out.loc[invalid, C.COL_SOG] = np.nan
    return out


def normalize_draft_unit(df: pd.DataFrame, cfg: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """
    Per MMSI: if fraction of draft samples > threshold exceeds ``fraction_above_threshold``,
    divide all draft values by 10 (decimeters -> meters). 正式方案 §8.1.
    """
    dr = (cfg or {}).get("draft_normalization") or {}
    if not dr.get("enabled", True):
        return df
    if C.COL_DRAFT not in df.columns or C.COL_MMSI not in df.columns:
        return df
    thresh = float(dr.get("decimeter_threshold", 30.0))
    frac_req = float(dr.get("fraction_above_threshold", 0.30))
    out = df.copy()
    draft = pd.to_numeric(out[C.COL_DRAFT], errors="coerce")
    for _mmsi, grp in out.groupby(C.COL_MMSI):
        dsub = draft.loc[grp.index].dropna()
        if len(dsub) == 0:
            continue
        frac = float((dsub > thresh).mean())
        if frac > frac_req:
            out.loc[grp.index, C.COL_DRAFT] = draft.loc[grp.index] / 10.0
    return out


def fill_core_missing_with_nan(df: pd.DataFrame) -> pd.DataFrame:
    """Replace empty strings / inf with NaN for numeric core columns."""
    out = df.copy()
    for col in (C.COL_LON, C.COL_LAT, C.COL_SOG, C.COL_COG, C.COL_HEADING, C.COL_DRAFT):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def run_field_cleaning(df: pd.DataFrame, cfg: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """
    Ordered field cleaning: timestamps, numeric coercion, invalid AIS codes, draft units.

    Config keys under top-level preprocess YAML: ``invalid_ais_codes``, ``draft_normalization``.
    """
    out = standardize_timestamps(df)
    out = fill_core_missing_with_nan(out)
    out = mark_invalid_heading_cog(out, cfg)
    out = mark_invalid_sog(out, cfg)
    out = normalize_draft_unit(out, cfg)
    return out

