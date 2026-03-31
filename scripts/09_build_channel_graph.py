#!/usr/bin/env python3
"""CLI: write a minimal multifork channel_graph JSON template for routing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def minimal_graph() -> dict:
    # San Pedro Bay / LA–LB illustrative fork (replace polylines and cluster_id with trained cluster ids).
    return {
        "schema": "rstpm.channel_graph.v1",
        "forks": [
            {
                "fork_id": "la_lb_example_fork",
                "position": [-118.18, 33.72],
                "branches": [
                    {
                        "branch_id": "channel_A",
                        "cluster_id": 0,
                        "polyline": [[-118.18, 33.72], [-118.17, 33.73], [-118.16, 33.74]],
                    },
                    {
                        "branch_id": "channel_B",
                        "cluster_id": 1,
                        "polyline": [[-118.18, 33.72], [-118.19, 33.71], [-118.20, 33.70]],
                    },
                ],
            }
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emit example channel_graph JSON.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(minimal_graph(), f, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
