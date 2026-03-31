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
