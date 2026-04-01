"""Orchestrate OD DBSCAN → DTW refinement → feature trajectories → merge → metrics."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.domain.enums import ArtifactKind
from rstpm.io.artifact_store import ArtifactStore
from rstpm.clustering.cluster_merge import merge_similar_feature_clusters
from rstpm.clustering.cluster_refinement import refine_cluster_by_dtw
from rstpm.clustering.dbscan_od import (
    assign_coarse_cluster_labels,
    build_od_feature_table,
    cluster_od_points,
    scan_dbscan_parameter_grid,
)
from rstpm.clustering.dtw_improved import trajectory_array_from_df
from rstpm.clustering.feature_trajectory import select_feature_trajectory
from rstpm.clustering.metrics import build_eval_report, evaluate_cluster_compactness
from rstpm.io.artifact_layout import MERGED_RESAMPLED_FILENAME, clustering_train_year
from rstpm.utils.time_utils import date_to_dataframe_partition_str

logger = logging.getLogger(__name__)


def dtw_feature_weights(dtw_cfg: Mapping[str, Any]) -> np.ndarray:
    """Shape (4,) for LON,LAT,SOG,COG."""
    w = dtw_cfg.get("feature_weights") or {}
    return np.array(
        [
            float(w.get("lon", 1.0)),
            float(w.get("lat", 1.0)),
            float(w.get("sog", 0.01)),
            float(w.get("cog", 0.01)),
        ],
        dtype=np.float64,
    )


@dataclass
class CDDTWResult:
    """In-memory outputs of the CDDTW chain."""

    assignments: pd.DataFrame
    feature_library: pd.DataFrame
    eval_report: dict[str, Any]
    scan_report: pd.DataFrame | None


def run_cddtw_from_resampled_df(
    df: pd.DataFrame,
    cfg: Mapping[str, Any],
    random_seed: int = 42,
) -> CDDTWResult:
    """
    Run full CDDTW chain on resampled long-format dataframe.

    Required columns include ``voyage_id``, ``TIMESTAMP``, ``LON``, ``LAT``, ``SOG``, ``COG``.
    """
    od_cfg = cfg.get("od_dbscan") or {}
    dtw_cfg = cfg.get("dtw") or {}
    ref_cfg = cfg.get("refinement") or {}
    merge_cfg = cfg.get("merge") or {}

    weights = dtw_feature_weights(dtw_cfg)
    max_pts = int(dtw_cfg.get("max_points_per_trajectory", 500))
    max_traj = int(dtw_cfg.get("max_trajectories_per_coarse_cluster", 80))

    od_table = build_od_feature_table(df)
    scan_df: pd.DataFrame | None = None
    eps_scan = list(od_cfg.get("scan_eps_candidates") or [])
    ms_scan = list(od_cfg.get("scan_min_samples_candidates") or [])
    if eps_scan and ms_scan:
        scan_df = scan_dbscan_parameter_grid(
            od_table,
            eps_scan,
            ms_scan,
            metric=str(od_cfg.get("metric", "euclidean")),
            ball_tree_leaf_size=int(od_cfg.get("ball_tree_leaf_size", 40)),
        )

    coarse_lab = cluster_od_points(
        od_table,
        eps=float(od_cfg.get("eps", 0.001)),
        min_samples=int(od_cfg.get("min_samples", 5)),
        metric=str(od_cfg.get("metric", "euclidean")),
        ball_tree_leaf_size=int(od_cfg.get("ball_tree_leaf_size", 40)),
    )
    od_labeled = assign_coarse_cluster_labels(od_table, coarse_lab)
    voyage_to_coarse = dict(zip(od_labeled[C.COL_VOYAGE_ID], od_labeled[C.COL_COARSE_CLUSTER_ID]))

    rng = np.random.default_rng(random_seed)

    # (coarse, fine_local) -> list of trajectory arrays for compactness eval
    fine_groups: dict[tuple[int, int], list[np.ndarray]] = {}
    voyage_rows: list[dict[str, Any]] = []

    coarse_values = sorted({int(c) for c in od_labeled[C.COL_COARSE_CLUSTER_ID].unique()})

    for c in coarse_values:
        if c == -1:
            continue
        sub_od = od_labeled[od_labeled[C.COL_COARSE_CLUSTER_ID] == c]
        vids = sub_od[C.COL_VOYAGE_ID].tolist()
        trajs: list[np.ndarray] = []
        for v in vids:
            g = df[df[C.COL_VOYAGE_ID] == v]
            trajs.append(trajectory_array_from_df(g, max_points=max_pts))

        n = len(trajs)
        sel = np.arange(n, dtype=np.intp)
        if n > max_traj:
            logger.warning(
                "Coarse cluster %s: %s trajectories exceed max_trajectories_per_coarse_cluster=%s; subsampling.",
                c,
                n,
                max_traj,
            )
            sel = np.sort(rng.choice(n, size=max_traj, replace=False))

        trajs_sub = [trajs[i] for i in sel]
        fine_sub = refine_cluster_by_dtw(trajs_sub, ref_cfg, weights=weights)
        fine_full = np.zeros(n, dtype=np.intp)
        sel_set = set(int(x) for x in sel.tolist())
        for j, orig in enumerate(sel):
            fine_full[int(orig)] = int(fine_sub[j])
        for i in range(n):
            if i not in sel_set:
                fine_full[i] = 0

        for i, v in enumerate(vids):
            fl = int(fine_full[i])
            key = (c, fl)
            fine_groups.setdefault(key, []).append(trajs[i])
            voyage_rows.append(
                {
                    C.COL_VOYAGE_ID: v,
                    C.COL_COARSE_CLUSTER_ID: c,
                    C.COL_FINE_CLUSTER_ID: fl,
                }
            )

    # noise coarse
    for _, row in od_labeled[od_labeled[C.COL_COARSE_CLUSTER_ID] == -1].iterrows():
        v = row[C.COL_VOYAGE_ID]
        voyage_rows.append(
            {
                C.COL_VOYAGE_ID: v,
                C.COL_COARSE_CLUSTER_ID: -1,
                C.COL_FINE_CLUSTER_ID: -1,
            }
        )

    # Feature per fine key (coarse, fine)
    sorted_keys = sorted(fine_groups.keys())
    features: list[np.ndarray] = []
    feature_meta: list[dict[str, Any]] = []
    for key in sorted_keys:
        trs = fine_groups[key]
        _idx, feat = select_feature_trajectory(trs, weights=weights)
        features.append(feat)
        rep_vid = None
        # representative voyage: first in od order for this key
        subv = [r[C.COL_VOYAGE_ID] for r in voyage_rows if r[C.COL_COARSE_CLUSTER_ID] == key[0] and r[C.COL_FINE_CLUSTER_ID] == key[1]]
        if subv:
            rep_vid = subv[0]
        feature_meta.append(
            {
                "coarse_cluster_id": key[0],
                "fine_cluster_id": key[1],
                "n_member_trajectories": len(trs),
                "n_points_in_feature": len(feat),
                "representative_voyage_id": rep_vid,
            }
        )

    key_to_merge_idx = {k: i for i, k in enumerate(sorted_keys)}
    if features:
        merge_lab_arr = merge_similar_feature_clusters(features, merge_cfg, weights=weights)
        uniq_vals = sorted({int(x) for x in np.unique(merge_lab_arr)})
        remap = {u: j for j, u in enumerate(uniq_vals)}
    else:
        merge_lab_arr = np.array([], dtype=np.intp)
        remap = {}

    assign_list: list[dict[str, Any]] = []
    for r in voyage_rows:
        cc, fc = int(r[C.COL_COARSE_CLUSTER_ID]), int(r[C.COL_FINE_CLUSTER_ID])
        if cc == -1:
            cid = -1
        else:
            ki = key_to_merge_idx.get((cc, fc))
            if ki is None or ki >= len(merge_lab_arr):
                cid = -1
            else:
                mr = int(merge_lab_arr[ki])
                cid = int(remap[mr]) if remap else mr
        r2 = dict(r)
        r2[C.COL_CLUSTER_ID] = cid
        assign_list.append(r2)

    assignments = pd.DataFrame(assign_list)
    if C.COL_MMSI in df.columns and not assignments.empty:
        mmsi_map = df.groupby(C.COL_VOYAGE_ID)[C.COL_MMSI].first()
        assignments[C.COL_MMSI] = assignments[C.COL_VOYAGE_ID].map(mmsi_map)

    for i, meta in enumerate(feature_meta):
        if len(merge_lab_arr):
            meta["cluster_id"] = int(remap[int(merge_lab_arr[i])])
        else:
            meta["cluster_id"] = -1
    feature_library = pd.DataFrame(feature_meta)

    clusters_for_eval = list(fine_groups.values())
    compact = evaluate_cluster_compactness(clusters_for_eval, weights=weights)
    eval_report = build_eval_report(
        compact,
        extra={
            "n_coarse_clusters": len([x for x in coarse_values if x != -1]),
            "n_fine_groups": len(sorted_keys),
            "n_final_clusters": len(remap),
            "random_seed": random_seed,
        },
    )

    return CDDTWResult(
        assignments=assignments,
        feature_library=feature_library,
        eval_report=eval_report,
        scan_report=scan_df,
    )


def write_cddtw_artifacts(
    store: ArtifactStore,
    region_id: str,
    day: date,
    result: CDDTWResult,
) -> dict[str, Path]:
    """Persist CDDTW outputs under Round 2 artifact layout."""
    part = date_to_dataframe_partition_str(day)
    paths: dict[str, Path] = {}
    paths["assignments"] = store.write_parquet(
        result.assignments, ArtifactKind.CLUSTERS, region_id, part, "assignments.parquet"
    )
    store.write_json(
        {"rows": len(result.assignments)}, ArtifactKind.CLUSTERS, region_id, part, "manifest.json"
    )
    paths["features"] = store.write_parquet(
        result.feature_library, ArtifactKind.FEATURE_TRAJECTORIES, region_id, part, "library.parquet"
    )
    store.write_json(
        {"rows": len(result.feature_library)},
        ArtifactKind.FEATURE_TRAJECTORIES,
        region_id,
        part,
        "manifest.json",
    )
    paths["eval"] = store.write_json(
        result.eval_report, ArtifactKind.CLUSTER_EVAL, region_id, part, "report.json"
    )
    if result.scan_report is not None and not result.scan_report.empty:
        paths["scan"] = store.write_parquet(
            result.scan_report, ArtifactKind.CLUSTER_EVAL, region_id, part, "od_scan.parquet"
        )
    return paths


def write_cddtw_artifacts_region_level(
    store: ArtifactStore,
    region_id: str,
    result: CDDTWResult,
) -> dict[str, Path]:
    """
    Persist CDDTW under ``{kind}/{region_id}/`` (正式方案 §5.3: 无日期分区的簇库).
    """
    paths: dict[str, Path] = {}
    paths["assignments"] = store.write_region_level_parquet(
        result.assignments, ArtifactKind.CLUSTERS, region_id, "assignments.parquet"
    )
    store.write_region_level_json(
        {"rows": len(result.assignments), "layout": "region_level"},
        ArtifactKind.CLUSTERS,
        region_id,
        "manifest.json",
    )
    paths["features"] = store.write_region_level_parquet(
        result.feature_library, ArtifactKind.FEATURE_TRAJECTORIES, region_id, "library.parquet"
    )
    store.write_region_level_json(
        {"rows": len(result.feature_library), "layout": "region_level"},
        ArtifactKind.FEATURE_TRAJECTORIES,
        region_id,
        "manifest.json",
    )
    paths["eval"] = store.write_region_level_json(
        result.eval_report, ArtifactKind.CLUSTER_EVAL, region_id, "report.json"
    )
    if result.scan_report is not None and not result.scan_report.empty:
        paths["scan"] = store.write_region_level_parquet(
            result.scan_report, ArtifactKind.CLUSTER_EVAL, region_id, "od_scan.parquet"
        )
    return paths


def filter_resampled_for_clustering_train_year(df: pd.DataFrame, cfg: Mapping[str, Any]) -> pd.DataFrame:
    """
    Keep only voyages that have at least one point in ``clustering_train_year`` (正式方案 §20.3).
    """
    year = clustering_train_year(cfg)
    ts = pd.to_datetime(df[C.COL_TIMESTAMP], utc=False)
    in_year = ts.dt.year == year
    if not bool(in_year.any()):
        logger.warning("No rows in clustering train year %s; returning empty filter.", year)
        return df.iloc[0:0].copy()
    vids = df.loc[in_year, C.COL_VOYAGE_ID].unique()
    return df[df[C.COL_VOYAGE_ID].isin(vids)].copy()


def load_resampled_merged(store: ArtifactStore, region_id: str) -> pd.DataFrame:
    """Load ``all_voyages.parquet`` (跨日合并重采样轨迹)."""
    return store.read_region_level_parquet(
        ArtifactKind.RESAMPLED_TRAJECTORIES, region_id, MERGED_RESAMPLED_FILENAME
    )


def load_resampled_day(
    store: ArtifactStore,
    region_id: str,
    day: date,
) -> pd.DataFrame:
    """Load Round 1 resampled parquet for one partition."""
    part = date_to_dataframe_partition_str(day)
    return store.read_parquet(
        ArtifactKind.RESAMPLED_TRAJECTORIES, region_id, part, "resampled.parquet"
    )
