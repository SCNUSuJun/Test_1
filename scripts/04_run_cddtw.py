#!/usr/bin/env python3
"""CLI: resampled trajectories -> CDDTW artifacts (clusters, features, eval)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rstpm.clustering.cddtw_pipeline import (
    load_resampled_day,
    run_cddtw_from_resampled_df,
    write_cddtw_artifacts,
)
from rstpm.pipelines.offline_pipeline import artifact_store, run_cddtw_merged_train_year
from rstpm.utils.io_utils import load_merged_config, project_root_from_path
from rstpm.utils.logging_utils import logging_level_from_config, setup_logging
from rstpm.utils.time_utils import parse_iso_date


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run CDDTW on merged all_voyages (default) or single-day resampled partition."
    )
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--region_id", type=str, required=True)
    parser.add_argument(
        "--mode",
        choices=("merged", "daily"),
        default="merged",
        help="merged: all_voyages.parquet + train-year filter (§20.3); daily: legacy dated partition.",
    )
    parser.add_argument("--date", type=str, default=None, help="YYYY-MM-DD (required for mode=daily)")
    parser.add_argument("--project_root", type=Path, default=None)
    args = parser.parse_args(argv)

    project_root = args.project_root or project_root_from_path()
    cfg = load_merged_config(args.config.resolve())
    setup_logging(logging_level_from_config(cfg))

    store = artifact_store(project_root, cfg)

    if args.mode == "merged":
        paths = run_cddtw_merged_train_year(project_root, cfg, args.region_id)
        for k, p in paths.items():
            print(f"{k}: {p}")
        return 0

    if not args.date:
        parser.error("--date is required when --mode=daily")
    day = parse_iso_date(args.date)
    df = load_resampled_day(store, args.region_id, day)
    result = run_cddtw_from_resampled_df(df, cfg)
    paths = write_cddtw_artifacts(store, args.region_id, day, result)
    for k, p in paths.items():
        print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
