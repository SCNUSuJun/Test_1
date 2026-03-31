"""Timestamp and date helpers (UTC-first)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Iterator

import pandas as pd


def parse_iso_date(s: str) -> date:
    """Parse YYYY-MM-DD into a date."""
    return date.fromisoformat(s.strip())


def iter_dates_inclusive(start: date, end: date) -> Iterator[date]:
    """Yield each calendar date from start to end inclusive."""
    if end < start:
        raise ValueError("end date before start date")
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def date_to_dataframe_partition_str(d: date) -> str:
    """Folder name for artifact partitions (ISO date)."""
    return d.isoformat()


def ensure_utc_datetime_series(s: pd.Series) -> pd.Series:
    """Return datetime64[ns] naive timestamps (wall clock in UTC)."""
    ts = pd.to_datetime(s, utc=True, errors="coerce")
    # Strip timezone while keeping the same instant (UTC wall time as naive)
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts


def utc_now_iso() -> str:
    """Current UTC time as ISO string."""
    return datetime.now(timezone.utc).isoformat()
