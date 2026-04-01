#!/usr/bin/env python3
"""CLI: read JSON lines from stdin and emit prediction JSON (non-production demo)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from rstpm.clustering.cddtw_pipeline import load_resampled_day, load_resampled_merged
from rstpm.inference.service_core import OnlinePredictionService, load_registry
from rstpm.io.artifact_layout import static_artifact_partition
from rstpm.pipelines.offline_pipeline import artifact_store
from rstpm.pipelines.online_pipeline import load_cluster_assignments_df
from rstpm.utils.io_utils import load_merged_config, project_root_from_path
from rstpm.utils.logging_utils import logging_level_from_config, setup_logging
from rstpm.utils.time_utils import date_to_dataframe_partition_str, parse_iso_date


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stdin JSON-lines -> prediction JSON-lines (demo).")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--region_id", type=str, required=True)
    parser.add_argument("--date", type=str, default=None, help="Required for --resampled_source=daily")
    parser.add_argument(
        "--resampled_source",
        choices=("merged", "daily"),
        default="merged",
    )
    parser.add_argument("--partition", type=str, default=None)
    parser.add_argument("--project_root", type=Path, default=None)
    parser.add_argument("--horizon", type=int, default=3)
    args = parser.parse_args(argv)

    project_root = args.project_root or project_root_from_path()
    cfg = load_merged_config(args.config.resolve())
    setup_logging(logging_level_from_config(cfg))

    store = artifact_store(project_root, cfg)
    if args.resampled_source == "merged":
        resampled = load_resampled_merged(store, args.region_id)
        part = args.partition or static_artifact_partition(cfg)
    else:
        if not args.date:
            print("--date is required when --resampled_source=daily", file=sys.stderr)
            return 2
        day = parse_iso_date(args.date)
        part = args.partition or date_to_dataframe_partition_str(day)
        resampled = load_resampled_day(store, args.region_id, day)

    reg = load_registry(project_root, cfg, store, args.region_id, part)
    assignments_df = load_cluster_assignments_df(store, args.region_id, part)
    svc = OnlinePredictionService(
        project_root,
        cfg,
        store,
        args.region_id,
        part,
        resampled,
        reg,
        horizon_default=args.horizon,
        assignments_df=assignments_df,
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        row = pd.Series(obj)
        out = svc.on_record(row, horizon=args.horizon)
        if out is None:
            print(json.dumps({"status": "buffering"}))
            continue
        print(
            json.dumps(
                {
                    "status": "ok",
                    "cluster_id": out.cluster_id,
                    "match_distance": out.match_distance,
                    "next": out.next_state_raw.tolist(),
                }
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
