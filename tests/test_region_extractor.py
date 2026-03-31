"""BBox slicing."""

from __future__ import annotations

import pandas as pd

from rstpm.domain import constants as C
from rstpm.domain.schemas import RegionBBox
from rstpm.io.region_extractor import extract_region


def test_extract_region_in_bbox() -> None:
    bbox = RegionBBox(113.0, 115.0, 29.0, 31.0)
    df = pd.DataFrame(
        {
            C.COL_MMSI: [1, 1],
            C.COL_TIMESTAMP: pd.to_datetime(
                ["2020-01-01T00:00:00", "2020-01-01T00:01:00"], utc=True, format="ISO8601"
            ),
            C.COL_LON: [114.0, 50.0],
            C.COL_LAT: [30.0, 30.0],
            C.COL_SOG: [5.0, 5.0],
            C.COL_COG: [10.0, 10.0],
        }
    )
    out = extract_region(df, bbox, "la_lb_port_bbox")
    assert len(out) == 1
    assert out[C.COL_REGION_ID].iloc[0] == "la_lb_port_bbox"
