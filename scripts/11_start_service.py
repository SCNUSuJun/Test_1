#!/usr/bin/env python3
"""CLI: read JSON lines from stdin and emit prediction JSON (non-production demo)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from rstpm.clustering.cddtw_pipeline import load_resampled_day
from rstpm.inference.service_core import OnlinePredictionService, load_registry
from rstpm.pipelines.offline_pipeline import artifact_store
from rstpm.utils.io_utils import load_merged_config, project_root_from_path
from rstpm.utils.logging_utils import logging_level_from_config, setup_logging
from rstpm.utils.time_utils import date_to_dataframe_partition_str, parse_iso_date


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stdin JSON-lines -> prediction JSON-lines (demo).")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--region_id", type=str, required=True)
    parser.add_argument("--date", type=str, required=True)
    parser.add_argument("--project_root", type=Path, default=None)
    parser.add_argument("--horizon", type=int, default=3)
    args = parser.parse_args(argv)

    project_root = args.project_root or project_root_from_path()
    cfg = load_merged_config(args.config.resolve())
    setup_logging(logging_level_from_config(cfg))

    day = parse_iso_date(args.date)
    part = date_to_dataframe_partition_str(day)
    store = artifact_store(project_root, cfg)
    resampled = load_resampled_day(store, args.region_id, day)
    reg = load_registry(project_root, cfg, store, args.region_id, part)
    svc = OnlinePredictionService(
        project_root,
        cfg,
        store,
        args.region_id,
        part,
        resampled,
        reg,
        horizon_default=args.horizon,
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
