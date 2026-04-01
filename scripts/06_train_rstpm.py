#!/usr/bin/env python3
"""CLI: train per-cluster RSTPM (LSTM) from datasets npz; write checkpoints + registry.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rstpm.pipelines.offline_pipeline import artifact_store
from rstpm.training.trainer import train_all_clusters, train_one_cluster
from rstpm.utils.io_utils import load_merged_config, project_root_from_path
from rstpm.utils.logging_utils import logging_level_from_config, setup_logging
from rstpm.io.artifact_layout import static_artifact_partition
from rstpm.utils.time_utils import date_to_dataframe_partition_str, parse_iso_date


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train RSTPM LSTM per cluster.")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--region_id", type=str, required=True)
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="YYYY-MM-DD artifact partition for daily layout; omit when --partition is set for merged/static.",
    )
    parser.add_argument(
        "--partition",
        type=str,
        default=None,
        help="Override datasets partition (default: static from eval.artifacts.static_partition when no --date).",
    )
    parser.add_argument("--cluster_id", type=int, default=None, help="Single cluster; omit with --all_clusters")
    parser.add_argument("--all_clusters", action="store_true")
    parser.add_argument("--project_root", type=Path, default=None)
    args = parser.parse_args(argv)

    project_root = args.project_root or project_root_from_path()
    cfg = load_merged_config(args.config.resolve())
    setup_logging(logging_level_from_config(cfg))

    if args.partition:
        part = args.partition
    elif args.date:
        part = date_to_dataframe_partition_str(parse_iso_date(args.date))
    else:
        part = static_artifact_partition(cfg)
    store = artifact_store(project_root, cfg)

    if args.all_clusters:
        res = train_all_clusters(
            project_root,
            cfg,
            store,
            args.region_id,
            part,
            "rstpm_lstm",
            registry_filename="registry.json",
        )
        print(json.dumps([{"cluster_id": r.cluster_id, "best_val_loss": r.best_val_loss, "best": str(r.best_weights_path)} for r in res], indent=2))
    else:
        if args.cluster_id is None:
            print("Provide --cluster_id or --all_clusters", file=sys.stderr)
            return 2
        r = train_one_cluster(
            project_root,
            cfg,
            store,
            args.region_id,
            part,
            args.cluster_id,
            "rstpm_lstm",
            registry_filename="registry.json",
        )
        print(json.dumps({"cluster_id": r.cluster_id, "best_val_loss": r.best_val_loss, "best": str(r.best_weights_path)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
