#!/usr/bin/env python3
"""CLI: scan raw AIS ZIP inventory -> artifacts/meta manifest + health CSV (正式方案 §18 scripts/00, §19)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rstpm.io.archive_health import run_archive_health_scan
from rstpm.utils.io_utils import load_merged_config, project_root_from_path
from rstpm.utils.logging_utils import logging_level_from_config, setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build archive_manifest.json and archive_health_report.csv.")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--project_root", type=Path, default=None)
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="If both manifest and health CSV exist, do nothing.",
    )
    args = parser.parse_args(argv)

    project_root = args.project_root or project_root_from_path()
    cfg = load_merged_config(args.config.resolve())
    setup_logging(logging_level_from_config(cfg))

    mp, hp = run_archive_health_scan(project_root, cfg, skip_existing=args.skip_existing)
    print(f"manifest: {mp}")
    print(f"health: {hp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
