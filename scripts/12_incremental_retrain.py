#!/usr/bin/env python3
"""CLI: incremental retrain skeleton (prints plan; full run raises NotImplementedError)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rstpm.pipelines.retrain_pipeline import plan_incremental_retrain, run_incremental_retrain
from rstpm.utils.io_utils import load_merged_config, project_root_from_path
from rstpm.utils.logging_utils import logging_level_from_config, setup_logging
from rstpm.utils.time_utils import parse_iso_date


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Incremental retrain (skeleton).")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--region_id", type=str, required=True)
    parser.add_argument("--date", type=str, required=True)
    parser.add_argument("--project_root", type=Path, default=None)
    parser.add_argument("--execute", action="store_true", help="If set, calls stub (raises).")
    args = parser.parse_args(argv)

    project_root = args.project_root or project_root_from_path()
    cfg = load_merged_config(args.config.resolve())
    setup_logging(logging_level_from_config(cfg))

    day = parse_iso_date(args.date)
    plan = plan_incremental_retrain(project_root, cfg, args.region_id, day)
    print(json.dumps({"status": "planned", "region_id": plan.region_id, "day": plan.day.isoformat()}))
    if args.execute:
        try:
            run_incremental_retrain(plan)
        except NotImplementedError as e:
            print(str(e), file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
