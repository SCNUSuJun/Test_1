"""DataFrame column presence checks."""

from __future__ import annotations

import pandas as pd

from rstpm.domain import constants as C


def require_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
    """Raise ValueError if any column is missing."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing columns: {missing}")


def require_normalized_point_columns(df: pd.DataFrame) -> None:
    """Require MMSI, TIMESTAMP, LON, LAT, SOG, COG (COG may be NaN rows)."""
    require_columns(df, C.REQUIRED_NORMALIZED_COLUMNS)
