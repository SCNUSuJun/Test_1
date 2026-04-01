"""Point-level quality filters: bounds, duplicates, time order, jump detection."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.trajectory.geometry import haversine_meters


def filter_lat_lon_bounds(df: pd.DataFrame, qcfg: Mapping[str, Any]) -> pd.DataFrame:
    """Keep rows with LON/LAT inside configured geographic bounds."""
    lon = df[C.COL_LON]
    lat = df[C.COL_LAT]
    mask = (
        (lon >= qcfg["lon_min"])
        & (lon <= qcfg["lon_max"])
        & (lat >= qcfg["lat_min"])
        & (lat <= qcfg["lat_max"])
    )
    return df.loc[mask].copy()


def filter_sog_bounds(df: pd.DataFrame, qcfg: Mapping[str, Any]) -> pd.DataFrame:
    """
    Keep rows with SOG within [sog_min_knots, sog_max_knots], or SOG unknown (NaN).

    Matches 正式方案 §8.2: do not treat missing SOG as out-of-range after sentinel cleaning.
    """
    sog = df[C.COL_SOG]
    in_range = (sog >= qcfg["sog_min_knots"]) & (sog <= qcfg["sog_max_knots"])
    mask = sog.isna() | in_range
    return df.loc[mask].copy()


def filter_cog_range(df: pd.DataFrame, qcfg: Mapping[str, Any]) -> pd.DataFrame:
    """
    Keep rows where COG is NaN (unknown) or in [cog_min_deg, cog_max_deg).

    Note: 360.0 should already be cleared in field_cleaning.
    """
    cog = df[C.COL_COG]
    lo = qcfg["cog_min_deg"]
    hi = qcfg["cog_max_deg"]
    mask = cog.isna() | ((cog >= lo) & (cog < hi))
    return df.loc[mask].copy()


def drop_duplicate_records(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates on (MMSI, TIMESTAMP, LON, LAT)."""
    subset = [c for c in (C.COL_MMSI, C.COL_TIMESTAMP, C.COL_LON, C.COL_LAT) if c in df.columns]
    if len(subset) < 4:
        return df.copy()
    return df.drop_duplicates(subset=subset, keep="first").copy()


def drop_time_regressions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Within each MMSI, drop rows where TIMESTAMP is strictly less than previous row.

    First sorts by MMSI, TIMESTAMP for deterministic behavior.
    """
    if df.empty:
        return df.copy()
    out = df.sort_values([C.COL_MMSI, C.COL_TIMESTAMP]).copy()
    ts = out.groupby(C.COL_MMSI)[C.COL_TIMESTAMP].diff()
    ok = ts.isna() | (ts >= pd.Timedelta(0))
    return out.loc[ok].copy()


def filter_jump_points(df: pd.DataFrame, max_speed_knots: float) -> pd.DataFrame:
    """
    Remove rows whose implied speed from the previous point (same MMSI) exceeds threshold.

    Uses great-circle distance / delta time. First point per MMSI is kept.
    """
    if df.empty:
        return df.copy()
    out = df.sort_values([C.COL_MMSI, C.COL_TIMESTAMP]).reset_index(drop=True)
    keep_mask = np.ones(len(out), dtype=bool)

    mmsi = out[C.COL_MMSI].to_numpy()
    ts = pd.to_datetime(out[C.COL_TIMESTAMP]).astype("int64").to_numpy()
    lon = out[C.COL_LON].to_numpy(dtype=float)
    lat = out[C.COL_LAT].to_numpy(dtype=float)

    max_mps = max_speed_knots * C.KNOTS_TO_METERS_PER_SECOND

    for i in range(1, len(out)):
        if mmsi[i] != mmsi[i - 1]:
            continue
        dt_ns = ts[i] - ts[i - 1]
        if dt_ns <= 0:
            keep_mask[i] = False
            continue
        dist_m = haversine_meters(lon[i - 1], lat[i - 1], lon[i], lat[i])
        dt_s = dt_ns / C.NANOSECONDS_PER_SECOND
        implied = dist_m / dt_s if dt_s > 0 else np.inf
        if implied > max_mps:
            keep_mask[i] = False

    return out.loc[keep_mask].copy()


def apply_quality_filters(df: pd.DataFrame, preprocess_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Run all quality filters according to preprocess.quality block."""
    q = preprocess_cfg.get("quality") or {}
    out = filter_lat_lon_bounds(df, q)
    out = filter_sog_bounds(out, q)
    out = filter_cog_range(out, q)
    if q.get("drop_duplicate_points", True):
        out = drop_duplicate_records(out)
    if q.get("drop_time_regressions", True):
        out = drop_time_regressions(out)
    max_jump = float(q.get("max_jump_speed_knots", 80.0))
    out = filter_jump_points(out, max_jump)
    return out
