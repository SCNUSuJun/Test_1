"""Invalid AIS codes and timestamp coercion."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.preprocess.field_cleaning import run_field_cleaning


def test_heading_511_and_cog_360_invalid() -> None:
    df = pd.DataFrame(
        {
            C.COL_MMSI: [1],
            C.COL_TIMESTAMP: pd.to_datetime(["2020-01-01"], utc=True),
            C.COL_LON: [114.0],
            C.COL_LAT: [30.0],
            C.COL_SOG: [5.0],
            C.COL_COG: [360.0],
            C.COL_HEADING: [511.0],
        }
    )
    out = run_field_cleaning(df, {})
    assert np.isnan(out[C.COL_COG].iloc[0])
    assert np.isnan(out[C.COL_HEADING].iloc[0])
    assert not bool(out[C.COL_COG_VALID].iloc[0])
    assert not bool(out[C.COL_HEADING_VALID].iloc[0])


def test_valid_cog_heading_unchanged() -> None:
    df = pd.DataFrame(
        {
            C.COL_MMSI: [1],
            C.COL_TIMESTAMP: pd.to_datetime(["2020-01-01"], utc=True),
            C.COL_LON: [114.0],
            C.COL_LAT: [30.0],
            C.COL_SOG: [5.0],
            C.COL_COG: [90.0],
            C.COL_HEADING: [90.0],
        }
    )
    out = run_field_cleaning(df, {})
    assert out[C.COL_COG].iloc[0] == 90.0
    assert out[C.COL_HEADING].iloc[0] == 90.0


def test_sog_1023_marked_invalid() -> None:
    df = pd.DataFrame(
        {
            C.COL_MMSI: [1],
            C.COL_TIMESTAMP: pd.to_datetime(["2020-01-01"], utc=True),
            C.COL_LON: [114.0],
            C.COL_LAT: [30.0],
            C.COL_SOG: [102.3],
            C.COL_COG: [10.0],
            C.COL_HEADING: [10.0],
        }
    )
    out = run_field_cleaning(df, {})
    assert np.isnan(out[C.COL_SOG].iloc[0])
    assert not bool(out[C.COL_SOG_VALID].iloc[0])


def test_draft_decimeter_to_meters_per_mmsi() -> None:
    cfg = {
        "draft_normalization": {
            "enabled": True,
            "decimeter_threshold": 30.0,
            "fraction_above_threshold": 0.30,
        }
    }
    df = pd.DataFrame(
        {
            C.COL_MMSI: [1, 1, 1, 2, 2],
            C.COL_TIMESTAMP: pd.to_datetime(["2020-01-01"] * 5, utc=True),
            C.COL_LON: [114.0] * 5,
            C.COL_LAT: [30.0] * 5,
            C.COL_SOG: [5.0] * 5,
            C.COL_COG: [10.0] * 5,
            C.COL_HEADING: [10.0] * 5,
            C.COL_DRAFT: [35.0, 35.0, 35.0, 3.0, 4.0],
        }
    )
    out = run_field_cleaning(df, cfg)
    assert np.allclose(out.loc[out[C.COL_MMSI] == 1, C.COL_DRAFT].to_numpy(), [3.5, 3.5, 3.5])
    assert np.allclose(out.loc[out[C.COL_MMSI] == 2, C.COL_DRAFT].to_numpy(), [3.0, 4.0])
