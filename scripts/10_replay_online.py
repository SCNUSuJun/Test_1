#!/usr/bin/env python3
"""CLI: replay AIS rows through online buffer -> match -> predict (RSTPM)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from rstpm.io.artifact_layout import static_artifact_partition
from rstpm.pipelines.offline_pipeline import artifact_store
from rstpm.pipelines.online_pipeline import run_online_replay
from rstpm.utils.io_utils import load_merged_config, project_root_from_path
from rstpm.utils.logging_utils import logging_level_from_config, setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay online prediction on a Parquet slice.")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--region_id", type=str, required=True)
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="YYYY-MM-DD (required if --resampled_source=daily)",
    )
    parser.add_argument(
        "--resampled_source",
        choices=("merged", "daily"),
        default="merged",
        help="merged: all_voyages + static partition (default); daily: dated resampled parquet.",
    )
    parser.add_argument(
        "--partition",
        type=str,
        default=None,
        help="Override artifact partition (default: eval.artifacts.static_partition).",
    )
    parser.add_argument("--replay_parquet", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--project_root", type=Path, default=None)
    parser.add_argument("--max_rows", type=int, default=5000)
    args = parser.parse_args(argv)

    project_root = args.project_root or project_root_from_path()
    cfg = load_merged_config(args.config.resolve())
    setup_logging(logging_level_from_config(cfg))

    if args.resampled_source == "daily" and not args.date:
        print("--date is required when --resampled_source=daily", file=sys.stderr)
        return 2

    df = pd.read_parquet(args.replay_parquet)
    if args.max_rows > 0:
        df = df.iloc[: args.max_rows]
    part = args.partition or static_artifact_partition(cfg)
    results = run_online_replay(
        project_root,
        cfg,
        args.region_id,
        args.date,
        df,
        horizon=args.horizon,
        resampled_source=args.resampled_source,
        artifact_partition=part if args.resampled_source == "merged" else args.partition,
    )
    serial = [
        {
            "mmsi": int(r.mmsi) if hasattr(r.mmsi, "__int__") else r.mmsi,
            "cluster_id": r.cluster_id,
            "match_distance": r.match_distance,
            "next_lon": float(r.next_state_raw[0]),
            "next_lat": float(r.next_state_raw[1]),
            "next_sog": float(r.next_state_raw[2]),
            "next_cog": float(r.next_state_raw[3]),
            "n_future": len(r.timestamps_future),
        }
        for r in results
    ]
    print(json.dumps(serial[:200], indent=2))
    print(f"... total predictions: {len(serial)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
