"""Structured types for configuration and rows (type hints + validation helpers)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from rstpm.domain import constants as C


@dataclass(frozen=True)
class RegionBBox:
    """Geographic bounding box in WGS84 degrees."""

    min_lon: float
    max_lon: float
    min_lat: float
    max_lat: float

    def contains(self, lon: float, lat: float) -> bool:
        """Return True if (lon, lat) lies inside the box (inclusive bounds)."""
        return (
            self.min_lon <= lon <= self.max_lon
            and self.min_lat <= lat <= self.max_lat
        )


@dataclass(frozen=True)
class AISPointNormalized:
    """Single normalized AIS point (optional helper; tables use DataFrames)."""

    mmsi: int | str
    timestamp_ns: int
    lon: float
    lat: float
    sog: float
    cog: float | None


def validate_normalized_columns_present(columns: list[str] | tuple[str, ...]) -> None:
    """Raise ValueError if any required normalized column is missing."""
    missing = [c for c in C.REQUIRED_NORMALIZED_COLUMNS if c not in columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def region_from_config(region_id: str, regions_block: Mapping[str, Any]) -> RegionBBox:
    """Build RegionBBox from configs/regions.yaml entry."""
    if region_id not in regions_block:
        raise KeyError(f"Unknown region_id: {region_id}")
    r = regions_block[region_id]
    return RegionBBox(
        min_lon=float(r["min_lon"]),
        max_lon=float(r["max_lon"]),
        min_lat=float(r["min_lat"]),
        max_lat=float(r["max_lat"]),
    )
