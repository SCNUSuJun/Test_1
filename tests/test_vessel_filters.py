"""Vessel type range filtering."""

from __future__ import annotations

import pandas as pd

from rstpm.domain import constants as C
from rstpm.preprocess.vessel_filters import filter_vessel_types


def _minimal_cfg(**vf: object) -> dict:
    return {"vessel_filters": {"enabled": True, "canonical_column": C.COL_VESSEL_TYPE, **vf}}


def test_filter_keeps_cargo_and_tanker_codes() -> None:
    df = pd.DataFrame(
        {
            C.COL_MMSI: [1, 2, 3, 4],
            C.COL_VESSEL_TYPE: [70, 85, 69, 90],
            C.COL_LON: [-118.2] * 4,
            C.COL_LAT: [33.7] * 4,
        }
    )
    cfg = _minimal_cfg(allowed_type_ranges=[[70, 79], [80, 89]])
    out = filter_vessel_types(df, cfg)
    assert len(out) == 2
    assert set(out[C.COL_MMSI].tolist()) == {1, 2}


def test_filter_disabled_passes_through() -> None:
    df = pd.DataFrame({C.COL_MMSI: [1], C.COL_VESSEL_TYPE: [1], C.COL_LON: [0.0], C.COL_LAT: [0.0]})
    out = filter_vessel_types(df, {"vessel_filters": {"enabled": False}})
    assert len(out) == 1


def test_filter_missing_column_no_drop(caplog: object) -> None:
    import logging

    df = pd.DataFrame({C.COL_MMSI: [1], C.COL_LON: [0.0], C.COL_LAT: [0.0]})
    with caplog.at_level(logging.WARNING):
        out = filter_vessel_types(df, _minimal_cfg(allowed_type_ranges=[[70, 79]]))
    assert len(out) == 1
    assert "skipping vessel type filter" in caplog.text
