#!/usr/bin/env python3
"""CLI: clean_points -> voyages + resampled_trajectories."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rstpm.pipelines.offline_pipeline import iter_days, run_voyages_and_resample_day
from rstpm.utils.io_utils import load_merged_config, project_root_from_path
from rstpm.utils.logging_utils import logging_level_from_config, setup_logging
from rstpm.utils.time_utils import parse_iso_date


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build voyage and resampled trajectory artifacts.")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--region_id", type=str, required=True)
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--date_start", type=str, default=None)
    parser.add_argument("--date_end", type=str, default=None)
    parser.add_argument("--project_root", type=Path, default=None)
    args = parser.parse_args(argv)

    project_root = args.project_root or project_root_from_path()
    cfg = load_merged_config(args.config.resolve())
    setup_logging(logging_level_from_config(cfg))

    if args.date:
        days = [parse_iso_date(args.date)]
    elif args.date_start and args.date_end:
        days = list(iter_days(parse_iso_date(args.date_start), parse_iso_date(args.date_end)))
    else:
        parser.error("Provide --date or both --date_start and --date_end")

    for d in days:
        vp, rp, nv, nr = run_voyages_and_resample_day(project_root, cfg, args.region_id, d)
        print(f"{d.isoformat()}: voyages={vp} rows={nv}; resampled={rp} rows={nr}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
