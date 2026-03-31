"""Voyage segmentation by MMSI and time gap."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.trajectory.resampling import resample_voyage
from rstpm.trajectory.segmentation import assign_voyage_ids, build_voyages


def test_assign_voyage_ids_time_gap() -> None:
    df = pd.DataFrame(
        {
            C.COL_MMSI: [1, 1, 1],
            C.COL_TIMESTAMP: pd.to_datetime(
                ["2020-01-01T00:00:00", "2020-01-01T00:10:00", "2020-01-01T05:00:00"],
                utc=True,
            ),
            C.COL_LON: [114.0, 114.1, 114.2],
            C.COL_LAT: [30.0, 30.0, 30.0],
            C.COL_SOG: [5.0, 5.0, 5.0],
            C.COL_COG: [1.0, 1.0, 1.0],
        }
    )
    out = assign_voyage_ids(df, gap_seconds=3600)
    # First two points same hour gap < 3600 -> same voyage; third far -> new voyage
    v0, v1, v2 = out.sort_values(C.COL_TIMESTAMP)[C.COL_VOYAGE_ID].tolist()
    assert v0 == v1
    assert v2 != v0


def test_build_voyages_min_points() -> None:
    df = pd.DataFrame(
        {
            C.COL_MMSI: [1, 1, 2, 2, 2, 2, 2],
            C.COL_TIMESTAMP: pd.date_range("2020-01-01", periods=7, freq="min", tz="UTC"),
            C.COL_LON: [114.0] * 7,
            C.COL_LAT: [30.0] * 7,
            C.COL_SOG: [5.0] * 7,
            C.COL_COG: [1.0] * 7,
        }
    )
    # 1-minute spacing: gap must exceed largest interval within a voyage (60s)
    cfg = {"voyages": {"gap_seconds": 120, "min_points_per_voyage": 5}}
    out = build_voyages(df, cfg)
    assert C.COL_VOYAGE_ID in out.columns
    assert len(out) >= 5


def test_resample_voyage_circular_cog_across_zero() -> None:
    """COG should interpolate across 350° → 10° near 0°/360°, not through 180°."""
    t0 = pd.Timestamp("2020-01-01T00:00:00")
    df = pd.DataFrame(
        {
            C.COL_MMSI: [1, 1],
            C.COL_TIMESTAMP: [t0, t0 + pd.Timedelta(seconds=60)],
            C.COL_LON: [114.0, 114.0],
            C.COL_LAT: [30.0, 30.0],
            C.COL_SOG: [5.0, 5.0],
            C.COL_COG: [350.0, 10.0],
        }
    )
    out = resample_voyage(df, interval_seconds=30)
    assert len(out) == 3
    mid = out.iloc[1][C.COL_COG]
    assert np.isfinite(mid)
    # Shortest path on circle passes near 0°
    assert mid < 30.0 or mid > 330.0
