"""Linear and circular (COG) interpolation with fixed-interval resampling."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from rstpm.domain import constants as C


def _interp_linear(t_src: np.ndarray, y_src: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    """1D linear interpolation; NaN in y propagated via numpy."""
    mask = np.isfinite(t_src) & np.isfinite(y_src)
    if mask.sum() < 2:
        return np.full_like(t_new, np.nan, dtype=float)
    return np.interp(t_new, t_src[mask], y_src[mask], left=np.nan, right=np.nan)


def _interp_circular_deg(t_src: np.ndarray, ang_src: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    """Interpolate angles in degrees via sin/cos, return angle in [0, 360)."""
    mask = np.isfinite(t_src) & np.isfinite(ang_src)
    if mask.sum() < 2:
        return np.full_like(t_new, np.nan, dtype=float)
    rad = np.radians(ang_src[mask])
    s = np.sin(rad)
    c = np.cos(rad)
    s_i = np.interp(t_new, t_src[mask], s, left=np.nan, right=np.nan)
    c_i = np.interp(t_new, t_src[mask], c, left=np.nan, right=np.nan)
    out_deg = np.degrees(np.arctan2(s_i, c_i))
    out_deg = np.mod(out_deg, 360.0)
    return out_deg


def resample_voyage(
    voyage_df: pd.DataFrame,
    interval_seconds: float,
) -> pd.DataFrame:
    """
    Resample one voyage to uniform time grid (UTC-naive).

    LON/LAT/SOG linear in time; COG via circular interpolation (invalid COG as NaN skipped).
    """
    if voyage_df.empty:
        return voyage_df.copy()
    df = voyage_df.sort_values(C.COL_TIMESTAMP).copy()
    ts = pd.to_datetime(df[C.COL_TIMESTAMP])
    t0 = ts.iloc[0]
    t1 = ts.iloc[-1]
    if t1 <= t0:
        return df.iloc[:0].copy()

    step = pd.Timedelta(seconds=interval_seconds)
    grid = pd.date_range(start=t0, end=t1, freq=step)
    if len(grid) == 0:
        return df.iloc[:0].copy()

    t_src = ts.astype("int64").to_numpy(dtype=np.float64)
    t_new = grid.astype("int64").to_numpy(dtype=np.float64)

    out = pd.DataFrame({C.COL_TIMESTAMP: grid})
    out[C.COL_MMSI] = df[C.COL_MMSI].iloc[0]
    if C.COL_REGION_ID in df.columns:
        out[C.COL_REGION_ID] = df[C.COL_REGION_ID].iloc[0]
    if C.COL_VOYAGE_ID in df.columns:
        out[C.COL_VOYAGE_ID] = df[C.COL_VOYAGE_ID].iloc[0]

    for col in (C.COL_LON, C.COL_LAT, C.COL_SOG):
        y = df[col].to_numpy(dtype=float)
        out[col] = _interp_linear(t_src, y, t_new)

    cog = df[C.COL_COG].to_numpy(dtype=float) if C.COL_COG in df.columns else np.full(len(df), np.nan)
    out[C.COL_COG] = _interp_circular_deg(t_src, cog, t_new)

    return out


def resample_all_voyages(df: pd.DataFrame, preprocess_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Resample each voyage_id separately."""
    if df.empty or C.COL_VOYAGE_ID not in df.columns:
        return df.copy()
    interval = float((preprocess_cfg.get("resample") or {}).get("interval_seconds", 60))
    parts: list[pd.DataFrame] = []
    for _, g in df.groupby(C.COL_VOYAGE_ID, sort=False):
        parts.append(resample_voyage(g, interval))
    if not parts:
        return df.iloc[:0].copy()
    return pd.concat(parts, ignore_index=True)
