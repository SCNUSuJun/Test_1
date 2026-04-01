#!/usr/bin/env python3
"""CLI: clean_points -> voyages + resampled (per-day or merged all_voyages.parquet)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rstpm.pipelines.offline_pipeline import (
    artifact_store,
    iter_days,
    run_voyages_and_resample_day,
    run_voyages_and_resample_merged_range,
)
from rstpm.utils.io_utils import load_merged_config, project_root_from_path
from rstpm.utils.logging_utils import logging_level_from_config, setup_logging
from rstpm.utils.time_utils import parse_iso_date


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build voyage and resampled trajectory artifacts (正式方案: 跨日合并默认开启)."
    )
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--region_id", type=str, required=True)
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--date_start", type=str, default=None)
    parser.add_argument("--date_end", type=str, default=None)
    parser.add_argument(
        "--per_day_only",
        action="store_true",
        help="If set with --date_start/--date_end, write daily voyages/resampled only (legacy).",
    )
    parser.add_argument("--project_root", type=Path, default=None)
    args = parser.parse_args(argv)

    project_root = args.project_root or project_root_from_path()
    cfg = load_merged_config(args.config.resolve())
    setup_logging(logging_level_from_config(cfg))

    if args.date:
        d = parse_iso_date(args.date)
        vp, rp, nv, nr = run_voyages_and_resample_day(project_root, cfg, args.region_id, d)
        print(f"{d.isoformat()}: voyages={vp} rows={nv}; resampled={rp} rows={nr}")
        return 0

    if args.date_start and args.date_end:
        ds = parse_iso_date(args.date_start)
        de = parse_iso_date(args.date_end)
        if args.per_day_only:
            for d in iter_days(ds, de):
                vp, rp, nv, nr = run_voyages_and_resample_day(project_root, cfg, args.region_id, d)
                print(f"{d.isoformat()}: voyages={vp} rows={nv}; resampled={rp} rows={nr}")
            return 0
        rpath, nv, nr = run_voyages_and_resample_merged_range(
            project_root, cfg, args.region_id, ds, de
        )
        print(f"merged {ds}..{de}: all_voyages={rpath} voyage_rows={nv} resampled_rows={nr}")
        return 0

    parser.error("Provide --date or both --date_start and --date_end")


if __name__ == "__main__":
    sys.exit(main())
