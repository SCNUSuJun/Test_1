"""Map raw CSV columns to canonical names and coerce dtypes."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from rstpm.domain import constants as C
from rstpm.utils.time_utils import ensure_utc_datetime_series

# Canonical columns produced by rename_to_canonical (core dynamic + optional MarineCadastre fields).
_CANONICAL_RENAME_ORDER = (
    C.COL_MMSI,
    C.COL_TIMESTAMP,
    C.COL_LON,
    C.COL_LAT,
    C.COL_SOG,
    C.COL_COG,
    C.COL_HEADING,
    C.COL_VESSEL_TYPE,
    C.COL_STATUS,
    C.COL_LENGTH,
    C.COL_WIDTH,
    C.COL_DRAFT,
    C.COL_CARGO,
    C.COL_TRANSCEIVER_CLASS,
    C.COL_VESSEL_NAME,
    C.COL_IMO,
    C.COL_CALL_SIGN,
)


def raw_csv_usecols_from_config(read_cfg: Mapping[str, Any]) -> list[str] | None:
    """
    Build ``pandas.read_csv(..., usecols=...)`` from ``read.raw_column_map`` and aliases.

    Returns ``None`` if no map is configured (caller should read all columns).
    Deduplicates and sorts for stable I/O.
    """
    raw_map = read_cfg.get("raw_column_map") or {}
    aliases = read_cfg.get("raw_column_aliases") or {}
    if not raw_map and not aliases:
        return None
    names: list[str] = []
    for k in raw_map:
        names.append(str(k))
    for extra in aliases.values():
        if isinstance(extra, (list, tuple)):
            names.extend(str(x) for x in extra)
    if not names:
        return None
    return sorted(set(names))


def _candidate_raw_names_for_canonical(
    canonical: str,
    raw_column_map: Mapping[str, str],
    raw_column_aliases: Mapping[str, Any] | None,
) -> list[str]:
    """Build ordered list of raw header names that may map to canonical."""
    candidates: list[str] = []
    for raw_name, canon in raw_column_map.items():
        if canon == canonical and str(raw_name) not in candidates:
            candidates.append(str(raw_name))
    if raw_column_aliases and canonical in raw_column_aliases:
        extra = raw_column_aliases[canonical]
        if isinstance(extra, (list, tuple)):
            for e in extra:
                s = str(e)
                if s not in candidates:
                    candidates.append(s)
    return candidates


def pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return first candidate that exists in df.columns."""
    cols = set(str(c) for c in df.columns)
    for c in candidates:
        if c in cols:
            return c
    return None


def rename_to_canonical(
    df: pd.DataFrame,
    raw_column_map: Mapping[str, str],
    raw_column_aliases: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Rename raw columns to canonical names (dynamic state + optional static AIS fields).

    Keeps all mapped canonical columns present in the frame after rename.
    """
    renames: dict[str, str] = {}
    used_sources: set[str] = set()
    for canon in _CANONICAL_RENAME_ORDER:
        candidates = _candidate_raw_names_for_canonical(canon, raw_column_map, raw_column_aliases)
        src = pick_column(df, candidates)
        if src is not None and src not in used_sources:
            renames[src] = canon
            used_sources.add(src)
    out = df.rename(columns=renames)
    keep = [c for c in _CANONICAL_RENAME_ORDER if c in out.columns]
    return out[keep].copy()


def coerce_numeric_types(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce numeric columns where present; preserve text columns for names/signs."""
    out = df.copy()
    for col in (
        C.COL_LON,
        C.COL_LAT,
        C.COL_SOG,
        C.COL_COG,
        C.COL_HEADING,
        C.COL_VESSEL_TYPE,
        C.COL_STATUS,
        C.COL_LENGTH,
        C.COL_WIDTH,
        C.COL_DRAFT,
        C.COL_CARGO,
        C.COL_TRANSCEIVER_CLASS,
    ):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if C.COL_IMO in out.columns:
        out[C.COL_IMO] = pd.to_numeric(out[C.COL_IMO], errors="coerce")
    if C.COL_MMSI in out.columns:
        out[C.COL_MMSI] = pd.to_numeric(out[C.COL_MMSI], errors="coerce").astype("Int64")
    for text_col in (C.COL_VESSEL_NAME, C.COL_CALL_SIGN):
        if text_col in out.columns:
            out[text_col] = out[text_col].astype("string")
    return out


def normalize_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Parse TIMESTAMP to UTC-naive datetime64."""
    out = df.copy()
    if C.COL_TIMESTAMP in out.columns:
        out[C.COL_TIMESTAMP] = ensure_utc_datetime_series(out[C.COL_TIMESTAMP])
    return out


def load_normalized_chunk(
    df: pd.DataFrame,
    read_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """
    Apply column mapping and dtype normalization to one raw chunk.

    read_cfg is typically merged config ``cfg["read"]``.
    """
    raw_map = read_cfg.get("raw_column_map") or {}
    aliases = read_cfg.get("raw_column_aliases") or {}
    out = rename_to_canonical(df, raw_map, aliases)
    out = coerce_numeric_types(out)
    out = normalize_timestamps(out)
    return out
