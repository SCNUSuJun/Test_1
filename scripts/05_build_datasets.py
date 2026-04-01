#!/usr/bin/env python3
"""CLI: cluster assignments + resampled -> per-cluster scalers + window npz + indexes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rstpm.datasets.dataset_pipeline import build_datasets_from_artifacts, build_datasets_from_merged_artifacts
from rstpm.pipelines.offline_pipeline import artifact_store
from rstpm.utils.io_utils import load_merged_config, project_root_from_path
from rstpm.utils.logging_utils import logging_level_from_config, setup_logging
from rstpm.utils.time_utils import parse_iso_date


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build sliding-window datasets per cluster.")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--region_id", type=str, required=True)
    parser.add_argument(
        "--mode",
        choices=("merged", "daily"),
        default="merged",
        help="merged: region-level assignments + all_voyages (§5.3); daily: dated partition.",
    )
    parser.add_argument("--date", type=str, default=None, help="YYYY-MM-DD partition (mode=daily)")
    parser.add_argument("--project_root", type=Path, default=None)
    args = parser.parse_args(argv)

    project_root = args.project_root or project_root_from_path()
    cfg = load_merged_config(args.config.resolve())
    setup_logging(logging_level_from_config(cfg))

    store = artifact_store(project_root, cfg)
    if args.mode == "merged":
        res = build_datasets_from_merged_artifacts(store, args.region_id, cfg)
    else:
        if not args.date:
            print("--date is required when --mode=daily", file=sys.stderr)
            return 2
        day = parse_iso_date(args.date)
        res = build_datasets_from_artifacts(store, args.region_id, day, cfg)

    print(json.dumps({k: str(v) for k, v in res.paths.items()}, indent=2))
    print("summary:", json.dumps(res.summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
