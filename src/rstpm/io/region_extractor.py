"""BBox region slicing and region_id tagging."""

from __future__ import annotations

import pandas as pd

from rstpm.domain import constants as C
from rstpm.domain.schemas import RegionBBox


def filter_by_bbox(df: pd.DataFrame, bbox: RegionBBox) -> pd.DataFrame:
    """
    Keep rows whose LON/LAT fall inside bbox (inclusive).

    Requires columns LON, LAT.
    """
    if df.empty:
        return df
    lon = df[C.COL_LON]
    lat = df[C.COL_LAT]
    mask = (
        (lon >= bbox.min_lon)
        & (lon <= bbox.max_lon)
        & (lat >= bbox.min_lat)
        & (lat <= bbox.max_lat)
    )
    return df.loc[mask].copy()


def add_region_id(df: pd.DataFrame, region_id: str) -> pd.DataFrame:
    """Assign constant region_id column."""
    out = df.copy()
    out[C.COL_REGION_ID] = region_id
    return out


def extract_region(
    df: pd.DataFrame,
    bbox: RegionBBox,
    region_id: str,
) -> pd.DataFrame:
    """Filter to bbox and set region_id."""
    sliced = filter_by_bbox(df, bbox)
    return add_region_id(sliced, region_id)
