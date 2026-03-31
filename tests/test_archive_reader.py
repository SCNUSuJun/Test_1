"""ZIP / CSV chunked reading."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from rstpm.io.archive_reader import (
    enumerate_zip_paths,
    first_csv_name,
    iter_csv_names_in_zip,
    read_zip_csv_chunks,
)
from rstpm.io.raw_loader import load_normalized_chunk


def _make_zip(path: Path, name: str = "data.csv") -> None:
    buf = io.StringIO()
    pd.DataFrame(
        {
            "longitude": [114.0, 114.1],
            "latitude": [30.0, 30.1],
            "mmsi": [123, 123],
        }
    ).to_csv(buf, index=False)
    raw = buf.getvalue().encode("utf-8")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, raw)


def test_iter_csv_names_and_chunks(tmp_path: Path) -> None:
    zp = tmp_path / "2023-01-01.zip"
    _make_zip(zp)
    assert iter_csv_names_in_zip(zp) == ["data.csv"]
    assert first_csv_name(zp) == "data.csv"
    chunks = list(read_zip_csv_chunks(zp, chunksize=1))
    assert len(chunks) == 2
    assert chunks[0].shape[0] == 1


def test_enumerate_zip_paths(tmp_path: Path) -> None:
    _make_zip(tmp_path / "a.zip")
    sub = tmp_path / "sub"
    sub.mkdir(parents=True, exist_ok=True)
    _make_zip(sub / "b.zip")
    found = enumerate_zip_paths(tmp_path)
    assert len(found) == 2


def test_read_zip_csv_chunks_usecols(tmp_path: Path) -> None:
    zp = tmp_path / "day.zip"
    _make_zip(zp)
    chunks = list(read_zip_csv_chunks(zp, usecols=["longitude", "latitude"], chunksize=10))
    assert len(chunks) == 1
    assert list(chunks[0].columns) == ["longitude", "latitude"]


def test_load_normalized_chunk_maps_columns() -> None:
    read_cfg = {
        "raw_column_map": {
            "longitude": "LON",
            "latitude": "LAT",
            "mmsi": "MMSI",
            "time": "TIMESTAMP",
            "sog": "SOG",
            "cog": "COG",
        },
        "raw_column_aliases": {},
    }
    raw = pd.DataFrame(
        {
            "longitude": [114.0],
            "latitude": [30.0],
            "mmsi": [123456789],
            "time": ["2020-01-01T00:00:00Z"],
            "sog": [5.0],
            "cog": [350.0],
        }
    )
    out = load_normalized_chunk(raw, read_cfg)
    assert "LON" in out.columns and out["LON"].iloc[0] == 114.0
    assert "MMSI" in out.columns
