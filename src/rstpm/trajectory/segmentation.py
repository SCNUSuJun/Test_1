"""Split continuous point streams into voyages by MMSI and time gaps."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from rstpm.domain import constants as C


def assign_voyage_ids(df: pd.DataFrame, gap_seconds: float) -> pd.DataFrame:
    """
    Sort by MMSI, TIMESTAMP; start a new voyage when MMSI changes or time gap exceeds threshold.

    ``voyage_id`` is ``"{mmsi}_{cum_segment}"`` with a global monotonic segment index.
    """
    if df.empty:
        out = df.copy()
        out[C.COL_VOYAGE_ID] = pd.Series(dtype=str)
        return out
    out = df.sort_values([C.COL_MMSI, C.COL_TIMESTAMP]).copy()
    ts = pd.to_datetime(out[C.COL_TIMESTAMP])
    gap = pd.Timedelta(seconds=gap_seconds)
    mmsi = out[C.COL_MMSI]
    prev_mmsi = mmsi.shift(1)
    prev_ts = ts.shift(1)
    new_trip = mmsi.ne(prev_mmsi) | ((ts - prev_ts) > gap)
    new_trip = new_trip.fillna(True)
    vid = new_trip.cumsum()
    out[C.COL_VOYAGE_ID] = mmsi.astype(str) + "_" + vid.astype(str)
    return out


def drop_short_voyages(df: pd.DataFrame, min_points: int) -> pd.DataFrame:
    """Remove rows belonging to voyages with fewer than min_points records."""
    if df.empty or C.COL_VOYAGE_ID not in df.columns:
        return df.copy()
    vc = df.groupby(C.COL_VOYAGE_ID)[C.COL_VOYAGE_ID].transform("count")
    return df.loc[vc >= min_points].copy()


def build_voyages(df: pd.DataFrame, preprocess_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Apply gap segmentation and minimum length filter using preprocess.voyages."""
    vcfg = preprocess_cfg.get("voyages") or {}
    gap = float(vcfg.get("gap_seconds", 3600))
    min_pts = int(vcfg.get("min_points_per_voyage", 5))
    out = assign_voyage_ids(df, gap)
    out = drop_short_voyages(out, min_pts)
    return out
