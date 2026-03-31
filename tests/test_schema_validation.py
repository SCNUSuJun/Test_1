"""Domain schema helpers."""

from __future__ import annotations

import pytest

from rstpm.domain import constants as C
from rstpm.domain.schemas import (
    RegionBBox,
    region_from_config,
    validate_normalized_columns_present,
)


def test_region_bbox_contains() -> None:
    b = RegionBBox(113.0, 115.0, 29.0, 31.0)
    assert b.contains(114.0, 30.0)
    assert not b.contains(112.0, 30.0)


def test_region_from_config() -> None:
    block = {"r1": {"min_lon": 0, "max_lon": 1, "min_lat": 2, "max_lat": 3}}
    r = region_from_config("r1", block)
    assert r.min_lat == 2.0


def test_region_from_config_missing() -> None:
    with pytest.raises(KeyError):
        region_from_config("nope", {})


def test_validate_normalized_columns_present_ok() -> None:
    validate_normalized_columns_present(list(C.REQUIRED_NORMALIZED_COLUMNS))


def test_validate_normalized_columns_present_fail() -> None:
    with pytest.raises(ValueError):
        validate_normalized_columns_present(["MMSI"])
