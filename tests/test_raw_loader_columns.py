"""Raw loader retains optional MarineCadastre columns when mapped."""

from __future__ import annotations

import pandas as pd

from rstpm.domain import constants as C
from rstpm.io.raw_loader import rename_to_canonical


def test_rename_keeps_vessel_type_and_static_columns() -> None:
    raw_map = {
        "MMSI": C.COL_MMSI,
        "BaseDateTime": C.COL_TIMESTAMP,
        "LON": C.COL_LON,
        "LAT": C.COL_LAT,
        "SOG": C.COL_SOG,
        "COG": C.COL_COG,
        "Heading": C.COL_HEADING,
        "VesselType": C.COL_VESSEL_TYPE,
        "Status": C.COL_STATUS,
    }
    df = pd.DataFrame(
        {
            "MMSI": [123],
            "BaseDateTime": ["2020-01-01T00:00:00Z"],
            "LON": [-118.0],
            "LAT": [33.7],
            "SOG": [5.0],
            "COG": [90.0],
            "Heading": [100.0],
            "VesselType": [70],
            "Status": [0],
        }
    )
    out = rename_to_canonical(df, raw_map, None)
    assert C.COL_VESSEL_TYPE in out.columns
    assert C.COL_STATUS in out.columns
    assert out[C.COL_VESSEL_TYPE].iloc[0] == 70
