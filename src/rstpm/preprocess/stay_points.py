"""Detect and remove low-speed / stationary segments (anchorage / dwell)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.trajectory.geometry import euclidean_approx_meters


def _mark_stay_rows(
    df: pd.DataFrame,
    speed_max_knots: float,
    min_duration_seconds: float,
    max_radius_meters: float,
) -> pd.Series:
    """
    Return boolean Series (same index as df) True for rows that belong to a stay segment.

    A stay segment is a maximal consecutive run (same MMSI, time-ordered) where each point
    has SOG <= speed_max, duration from first to last >= min_duration, and all points stay
    within max_radius_meters (planar approx) of the segment's first point.
    """
    if df.empty:
        return pd.Series(dtype=bool)
    out = df.sort_values([C.COL_MMSI, C.COL_TIMESTAMP]).copy()
    stay = pd.Series(False, index=out.index)
    idx_order = out.index.to_list()
    mmsi_col = out[C.COL_MMSI].to_numpy()
    ts = pd.to_datetime(out[C.COL_TIMESTAMP]).view("int64")
    sog = pd.to_numeric(out[C.COL_SOG], errors="coerce").fillna(0.0).to_numpy()
    lon = out[C.COL_LON].to_numpy(dtype=float)
    lat = out[C.COL_LAT].to_numpy(dtype=float)

    i = 0
    n = len(out)
    min_dur_ns = int(min_duration_seconds * 1e9)

    while i < n:
        j = i
        # extend run of same MMSI with low SOG
        while j < n and mmsi_col[j] == mmsi_col[i] and sog[j] <= speed_max_knots:
            j += 1
        run_indices = list(range(i, j))
        if run_indices:
            i0 = run_indices[0]
            t0 = ts[i0]
            t_end = ts[run_indices[-1]]
            if t_end - t0 >= min_dur_ns:
                ok_radius = True
                for k in run_indices:
                    if euclidean_approx_meters(lon[i0], lat[i0], lon[k], lat[k]) > max_radius_meters:
                        ok_radius = False
                        break
                if ok_radius:
                    for k in run_indices:
                        stay.loc[idx_order[k]] = True
        i = j if j > i else i + 1

    return stay.reindex(df.index).fillna(False)


def remove_stay_segments(df: pd.DataFrame, stay_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Drop rows identified as stay segments."""
    if df.empty:
        return df.copy()
    speed_max = float(stay_cfg.get("speed_max_knots", 0.5))
    min_dur = float(stay_cfg.get("min_duration_seconds", 600))
    max_r = float(stay_cfg.get("max_radius_meters", 100.0))
    mark = _mark_stay_rows(df, speed_max, min_dur, max_r)
    return df.loc[~mark.to_numpy()].copy()


def run_stay_removal(df: pd.DataFrame, preprocess_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Remove stay segments using preprocess.stay block."""
    stay_cfg = preprocess_cfg.get("stay") or {}
    return remove_stay_segments(df, stay_cfg)
