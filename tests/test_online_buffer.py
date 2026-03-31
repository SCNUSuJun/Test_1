"""Online buffer window extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.inference.online_buffer import OnlineBuffer


def test_buffer_requires_full_window() -> None:
    buf = OnlineBuffer(maxlen=3)
    ts = pd.date_range("2020-01-01", periods=3, freq="min", tz="UTC").tz_localize(None)
    for i in range(2):
        row = pd.Series(
            {
                C.COL_MMSI: 1,
                C.COL_TIMESTAMP: ts[i],
                C.COL_LON: 114.0 + i * 0.001,
                C.COL_LAT: 30.0,
                C.COL_SOG: 5.0,
                C.COL_COG: 10.0,
            }
        )
        buf.push_row(row)
    w, _ = buf.window_array(1)
    assert w is None
    row = pd.Series(
        {
            C.COL_MMSI: 1,
            C.COL_TIMESTAMP: ts[2],
            C.COL_LON: 114.002,
            C.COL_LAT: 30.0,
            C.COL_SOG: 5.0,
            C.COL_COG: 10.0,
        }
    )
    buf.push_row(row)
    w, tss = buf.window_array(1)
    assert w is not None
    assert w.shape == (3, 4)
    assert len(tss) == 3
