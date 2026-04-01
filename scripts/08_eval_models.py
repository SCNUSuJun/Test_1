#!/usr/bin/env python3
"""CLI: evaluate RSTPM / GRU on per-cluster test npz; write eval_reports JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from rstpm.domain.enums import ArtifactKind
from rstpm.evaluation.baseline_compare import compare_rstpm_vs_gru
from rstpm.io.artifact_store import ArtifactStore
from rstpm.pipelines.offline_pipeline import artifact_store
from rstpm.utils.io_utils import load_merged_config, project_root_from_path, resolve_path
from rstpm.utils.logging_utils import logging_level_from_config, setup_logging
from rstpm.io.artifact_layout import static_artifact_partition
from rstpm.utils.time_utils import date_to_dataframe_partition_str, parse_iso_date


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained models on test npz.")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--region_id", type=str, required=True)
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--partition", type=str, default=None)
    parser.add_argument("--cluster_id", type=int, required=True)
    parser.add_argument("--project_root", type=Path, default=None)
    parser.add_argument(
        "--plot_dir",
        type=Path,
        default=None,
        help="If set and RSTPM+GRU metrics exist, write a simple bar chart PNG here.",
    )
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
    ev_root = cfg.get("eval") or {}
    device = torch.device(str(ev_root.get("device") or cfg.get("training", {}).get("device", "cpu")))

    comp = compare_rstpm_vs_gru(project_root, cfg, args.region_id, part, args.cluster_id, device=device)

    root = resolve_path(project_root, cfg["paths"]["artifacts_root"])
    st = ArtifactStore(artifacts_root=root)
    out_dir = st.partition_dir(ArtifactKind.EVAL_REPORTS, args.region_id, part)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"cluster_{args.cluster_id}_metrics.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(comp, f, indent=2, default=str)
    st.write_json({"path": str(out_path)}, ArtifactKind.EVAL_REPORTS, args.region_id, part, "manifest.json")
    print(json.dumps(comp, indent=2, default=str))

    if args.plot_dir is not None:
        r = comp.get("rstpm") or {}
        g = comp.get("gru") or {}
        rm = (r.get("metrics") or {}) if isinstance(r, dict) else {}
        gm = (g.get("metrics") or {}) if isinstance(g, dict) else {}
        if rm and gm:
            from rstpm.evaluation.plots import save_error_bar_chart

            labels = ["pos_m_rstpm", "pos_m_gru", "sog_rstpm", "sog_gru", "cog_rstpm", "cog_gru"]
            values = [
                float(rm.get("mean_position_error_m", 0.0)),
                float(gm.get("mean_position_error_m", 0.0)),
                float(rm.get("mean_sog_abs_error", 0.0)),
                float(gm.get("mean_sog_abs_error", 0.0)),
                float(rm.get("mean_cog_error_deg", 0.0)),
                float(gm.get("mean_cog_error_deg", 0.0)),
            ]
            args.plot_dir.mkdir(parents=True, exist_ok=True)
            save_error_bar_chart(labels, values, args.plot_dir / f"cluster_{args.cluster_id}_compare.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
