"""Build per-cluster scaled datasets from resampled trajectories + cluster assignments."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.domain.enums import ArtifactKind
from rstpm.io.artifact_store import ArtifactStore
from rstpm.datasets.indexes import build_window_index_table, reindex_windows_sequential
from rstpm.datasets.scalers import ClusterScaler, fit_scalers_per_cluster
from rstpm.clustering.cddtw_pipeline import load_resampled_merged
from rstpm.io.artifact_layout import static_artifact_partition
from rstpm.datasets.window_builder import (
    build_windows_for_cluster_voyages_with_meta,
    split_voyage_ids_by_eval_config,
)
from rstpm.utils.time_utils import date_to_dataframe_partition_str


@dataclass
class DatasetBuildResult:
    """Paths written and summary stats."""

    paths: dict[str, Path]
    summary: dict[str, Any]


def _dataset_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("dataset") or {})


def build_datasets_from_artifacts(
    store: ArtifactStore,
    region_id: str,
    day: date,
    cfg: Mapping[str, Any],
    random_seed: int | None = None,
) -> DatasetBuildResult:
    """
    Load assignments + resampled data, split voyages, fit scalers on train, write npz + indexes.

    Does not mix clusters: each cluster_id >= 0 processed separately.
    """
    part = date_to_dataframe_partition_str(day)
    assign = store.read_parquet(ArtifactKind.CLUSTERS, region_id, part, "assignments.parquet")
    df = store.read_parquet(ArtifactKind.RESAMPLED_TRAJECTORIES, region_id, part, "resampled.parquet")
    return _build_datasets_core(store, region_id, part, assign, df, cfg, random_seed)


def build_datasets_from_merged_artifacts(
    store: ArtifactStore,
    region_id: str,
    cfg: Mapping[str, Any],
    random_seed: int | None = None,
) -> DatasetBuildResult:
    """
    Use region-level ``assignments.parquet`` + ``all_voyages.parquet`` (正式方案 §5.3, §20.1).
    """
    assign = store.read_region_level_parquet(ArtifactKind.CLUSTERS, region_id, "assignments.parquet")
    df = load_resampled_merged(store, region_id)
    part = static_artifact_partition(cfg)
    return _build_datasets_core(store, region_id, part, assign, df, cfg, random_seed)


def _build_datasets_core(
    store: ArtifactStore,
    region_id: str,
    part: str,
    assign: pd.DataFrame,
    df: pd.DataFrame,
    cfg: Mapping[str, Any],
    random_seed: int | None = None,
) -> DatasetBuildResult:
    dcfg = _dataset_cfg(cfg)
    if random_seed is None:
        random_seed = int(dcfg.get("random_seed", 42))
    window_length = int(dcfg.get("window_length", 12))
    stride = int(dcfg.get("window_stride", 1))

    paths: dict[str, Path] = {}
    index_records: list[dict[str, Any]] = []
    summary_clusters: dict[str, Any] = {}

    cluster_ids = sorted(int(x) for x in assign[C.COL_CLUSTER_ID].unique() if int(x) >= 0)

    for cid in cluster_ids:
        sub_a = assign[assign[C.COL_CLUSTER_ID] == cid]
        vids_all = sub_a[C.COL_VOYAGE_ID].tolist()
        train_s, val_s, test_s = split_voyage_ids_by_eval_config(df, vids_all, cfg)

        def collect_flat(vid_set: set[Any]) -> np.ndarray:
            rows: list[np.ndarray] = []
            for v in vid_set:
                g = df[df[C.COL_VOYAGE_ID] == v]
                arr = g.sort_values(C.COL_TIMESTAMP)[list(C.CANONICAL_STATE_COLUMNS)].to_numpy(
                    dtype=np.float64
                )
                if len(arr):
                    rows.append(arr)
            if not rows:
                return np.zeros((0, len(C.CANONICAL_STATE_COLUMNS)))
            return np.vstack(rows)

        Xtr, ytr, meta_tr = build_windows_for_cluster_voyages_with_meta(
            df, list(train_s), window_length, stride
        )
        Xva, yva, meta_va = build_windows_for_cluster_voyages_with_meta(
            df, list(val_s), window_length, stride
        )
        Xte, yte, meta_te = build_windows_for_cluster_voyages_with_meta(
            df, list(test_s), window_length, stride
        )

        train_flat = collect_flat(train_s)
        if train_flat.shape[0] == 0:
            summary_clusters[str(cid)] = {"skipped": True, "reason": "no_train_points"}
            continue
        scalers = fit_scalers_per_cluster({cid: train_flat})
        scaler = scalers[cid]

        def scale_xy(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if len(X) == 0:
                return X, y
            ns, nw, nf = X.shape
            Xf = X.reshape(-1, nf)
            Xs = scaler.transform(Xf).reshape(ns, nw, nf)
            ys = scaler.transform(y)
            return Xs, ys

        Xtr_s, ytr_s = scale_xy(Xtr, ytr)
        Xva_s, yva_s = scale_xy(Xva, yva)
        Xte_s, yte_s = scale_xy(Xte, yte)

        scaler_path = store.partition_dir(ArtifactKind.SCALERS, region_id, part) / f"cluster_{cid}.json"
        scaler.save_json(scaler_path)
        paths[f"scaler_{cid}"] = scaler_path

        base = store.partition_dir(ArtifactKind.DATASETS, region_id, part)
        base.mkdir(parents=True, exist_ok=True)
        for split_name, Xs, ys, metas in (
            ("train", Xtr_s, ytr_s, meta_tr),
            ("val", Xva_s, yva_s, meta_va),
            ("test", Xte_s, yte_s, meta_te),
        ):
            fp = base / f"cluster_{cid}_{split_name}.npz"
            np.savez_compressed(fp, X=Xs, y=ys)
            paths[f"{split_name}_{cid}"] = fp
            for i, m in enumerate(metas):
                index_records.append(
                    {
                        "cluster_id": cid,
                        "voyage_id": m["voyage_id"],
                        "split": split_name,
                        "window_index": i,
                        "t_start_idx": m["t_start_idx"],
                        "t_end_idx": m["t_end_idx"],
                    }
                )

        summary_clusters[str(cid)] = {
            "n_train_windows": int(len(Xtr_s)),
            "n_val_windows": int(len(Xva_s)),
            "n_test_windows": int(len(Xte_s)),
        }

    idx_df = reindex_windows_sequential(build_window_index_table(index_records))
    paths["indexes"] = store.write_parquet(idx_df, ArtifactKind.DATASETS, region_id, part, "indexes.parquet")
    store.write_json(
        {"clusters": summary_clusters, "window_length": window_length, "stride": stride},
        ArtifactKind.DATASETS,
        region_id,
        part,
        "manifest.json",
    )

    return DatasetBuildResult(paths=paths, summary={"clusters": summary_clusters})
