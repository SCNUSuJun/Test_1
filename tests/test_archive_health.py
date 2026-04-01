"""Archive manifest / health scan."""

from __future__ import annotations

import zipfile
from pathlib import Path

from rstpm.io.archive_health import (
    load_unreadable_zip_paths,
    run_archive_health_scan,
)


def test_health_scan_writes_manifest_and_csv(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    zpath = raw / "AIS_2020_01_01.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr(
            "AIS_2020_01_01.csv",
            "MMSI,BaseDateTime,LAT,LON\n123,2020-01-01T00:00:00,30.0,-118.0\n",
        )
    cfg = {
        "paths": {"artifacts_root": str(tmp_path / "artifacts"), "raw_data_root": str(raw), "raw_zip_glob": "*.zip"},
    }
    mp, hp = run_archive_health_scan(tmp_path, cfg)
    assert mp.is_file()
    assert hp.is_file()
    bad = load_unreadable_zip_paths(tmp_path / "artifacts")
    assert bad == set()


def test_unreadable_zip_reported(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    bad_zip = raw / "broken.zip"
    bad_zip.write_bytes(b"not a zip")
    cfg = {
        "paths": {"artifacts_root": str(tmp_path / "artifacts"), "raw_data_root": str(raw), "raw_zip_glob": "*.zip"},
    }
    _mp, _hp = run_archive_health_scan(tmp_path, cfg)
    names = load_unreadable_zip_paths(tmp_path / "artifacts")
    assert "broken.zip" in names
