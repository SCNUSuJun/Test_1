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
from rstpm.pipelines.offline_pipeline import artifact_store
from rstpm.utils.io_utils import load_merged_config, project_root_from_path
from rstpm.utils.logging_utils import logging_level_from_config, setup_logging
from rstpm.utils.time_utils import parse_iso_date


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CDDTW on resampled parquet.")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--region_id", type=str, required=True)
    parser.add_argument("--date", type=str, required=True, help="YYYY-MM-DD partition")
    parser.add_argument("--project_root", type=Path, default=None)
    args = parser.parse_args(argv)

    project_root = args.project_root or project_root_from_path()
    cfg = load_merged_config(args.config.resolve())
    setup_logging(logging_level_from_config(cfg))

    day = parse_iso_date(args.date)
    store = artifact_store(project_root, cfg)
    df = load_resampled_day(store, args.region_id, day)
    result = run_cddtw_from_resampled_df(df, cfg)
    paths = write_cddtw_artifacts(store, args.region_id, day, result)
    for k, p in paths.items():
        print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
