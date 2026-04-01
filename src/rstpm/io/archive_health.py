"""ZIP archive manifest + health scan (RSTPM_正式方案报告 §19.1, scripts/00)."""

from __future__ import annotations

import csv as csv_mod
import io
import json
import logging
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rstpm.pipelines.offline_pipeline import iter_zip_paths_for_config
from rstpm.utils.io_utils import resolve_path

logger = logging.getLogger(__name__)

META_DIR = "meta"
ARCHIVE_MANIFEST_JSON = "archive_manifest.json"
ARCHIVE_HEALTH_CSV = "archive_health_report.csv"


def _meta_dir(artifacts_root: Path) -> Path:
    return artifacts_root / META_DIR


def health_report_path(artifacts_root: Path) -> Path:
    return _meta_dir(artifacts_root) / ARCHIVE_HEALTH_CSV


def archive_manifest_path(artifacts_root: Path) -> Path:
    return _meta_dir(artifacts_root) / ARCHIVE_MANIFEST_JSON


def load_unreadable_zip_paths(artifacts_root: Path) -> set[str]:
    """Basenames (file names only) of ZIPs marked ``unreadable`` in the health CSV."""
    hp = health_report_path(artifacts_root)
    if not hp.is_file():
        return set()
    out: set[str] = set()
    with hp.open("r", encoding="utf-8", newline="") as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            if (row.get("status") or "").strip().lower() == "unreadable":
                zp = (row.get("zip_path") or "").strip()
                if zp:
                    out.add(Path(zp).name)
    return out


def _scan_one_zip(zip_path: Path) -> dict[str, Any]:
    """Return health row fields for a single archive."""
    row: dict[str, Any] = {
        "zip_path": str(zip_path.resolve()),
        "size_bytes": zip_path.stat().st_size if zip_path.is_file() else 0,
        "mtime_utc": "",
        "csv_inner": "",
        "line_count": "",
        "time_first": "",
        "time_last": "",
        "status": "healthy",
        "error": "",
    }
    try:
        mtime = datetime.fromtimestamp(zip_path.stat().st_mtime, tz=timezone.utc)
        row["mtime_utc"] = mtime.isoformat()
    except OSError as e:
        row["status"] = "unreadable"
        row["error"] = str(e)
        return row

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_names = sorted(
                n for n in zf.namelist() if n.lower().endswith(".csv") and not n.endswith("/")
            )
            if not csv_names:
                row["status"] = "unreadable"
                row["error"] = "no_csv_member"
                return row
            inner = csv_names[0]
            row["csv_inner"] = inner
            with zf.open(inner, "r") as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
                rdr = csv_mod.reader(text)
                header = next(rdr, [])
                n_lines = 1
                time_first = ""
                time_last = ""
                lower_h = [str(h).strip().lower() for h in header]
                try:
                    ti = lower_h.index("basedatetime")
                except ValueError:
                    try:
                        ti = lower_h.index("timestamp")
                    except ValueError:
                        ti = -1
                for data_row in rdr:
                    n_lines += 1
                    if ti >= 0 and len(data_row) > ti:
                        if not time_first:
                            time_first = str(data_row[ti])
                        time_last = str(data_row[ti])
                row["line_count"] = str(n_lines)
                row["time_first"] = time_first
                row["time_last"] = time_last
                if n_lines < 2:
                    row["status"] = "partial_day"
    except (zipfile.BadZipFile, OSError, RuntimeError, UnicodeError) as e:
        row["status"] = "unreadable"
        row["error"] = str(e)
    return row


def run_archive_health_scan(
    project_root: Path,
    cfg: dict[str, Any],
    *,
    skip_existing: bool = False,
) -> tuple[Path, Path]:
    """
    Enumerate raw ZIPs, write ``artifacts/meta/archive_manifest.json`` and health CSV.

    Returns (manifest_path, health_csv_path).
    """
    art = resolve_path(project_root, cfg["paths"]["artifacts_root"])
    meta = _meta_dir(art)
    meta.mkdir(parents=True, exist_ok=True)
    hp = health_report_path(art)
    mp = archive_manifest_path(art)
    if skip_existing and hp.is_file() and mp.is_file():
        logger.info("Skipping archive health scan (existing manifest + report).")
        return mp, hp

    zips = iter_zip_paths_for_config(project_root, cfg)
    manifest_list: list[dict[str, Any]] = []
    health_rows: list[dict[str, Any]] = []

    for zp in zips:
        try:
            st = zp.stat()
            manifest_list.append(
                {
                    "path": str(zp.resolve()),
                    "size_bytes": st.st_size,
                    "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                }
            )
        except OSError:
            manifest_list.append({"path": str(zp.resolve()), "size_bytes": None, "mtime_utc": ""})

        health_rows.append(_scan_one_zip(zp))

    mp.write_text(json.dumps(manifest_list, indent=2), encoding="utf-8")

    fieldnames = [
        "zip_path",
        "size_bytes",
        "mtime_utc",
        "csv_inner",
        "line_count",
        "time_first",
        "time_last",
        "status",
        "error",
    ]
    with hp.open("w", encoding="utf-8", newline="") as f:
        w = csv_mod.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in health_rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    logger.info("Wrote %s and %s (%s zips)", mp, hp, len(zips))
    return mp, hp
