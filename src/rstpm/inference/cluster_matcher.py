"""Online cluster assignment by improved DTW to per-cluster feature trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import numpy.typing as npt
import pandas as pd

from rstpm.clustering.dtw_improved import compute_improved_dtw, trajectory_array_from_df
from rstpm.datasets.scalers import ClusterScaler
from rstpm.domain import constants as C
from rstpm.domain.enums import ArtifactKind
from rstpm.io.artifact_store import ArtifactStore


def _read_feature_library_df(store: ArtifactStore, region_id: str, partition: str) -> pd.DataFrame:
    """Prefer dated partition; fall back to region-level ``library.parquet`` (CDDTW 合并产物)."""
    p_part = store.parquet_path(ArtifactKind.FEATURE_TRAJECTORIES, region_id, partition, "library.parquet")
    if p_part.is_file():
        return pd.read_parquet(p_part)
    p_reg = store.region_level_path(ArtifactKind.FEATURE_TRAJECTORIES, region_id, "library.parquet")
    return pd.read_parquet(p_reg)


def _dtw_weights_from_cfg(cfg: Mapping[str, Any]) -> npt.NDArray[np.float64]:
    w = (cfg.get("clustering") or {}).get("dtw") or {}
    fw = w.get("feature_weights") or {}
    return np.array(
        [
            float(fw.get("lon", 1.0)),
            float(fw.get("lat", 1.0)),
            float(fw.get("sog", 0.01)),
            float(fw.get("cog", 0.01)),
        ],
        dtype=np.float64,
    )


def build_feature_trajectory_by_cluster(
    store: ArtifactStore,
    region_id: str,
    partition: str,
    resampled_df: pd.DataFrame,
    max_points: int | None = 500,
) -> dict[int, npt.NDArray[np.float64]]:
    """
    Reconstruct (T,4) feature path per final ``cluster_id`` from ``library.parquet``.

    Uses first row per ``cluster_id`` and ``representative_voyage_id``.
    """
    lib = _read_feature_library_df(store, region_id, partition)
    out: dict[int, npt.NDArray[np.float64]] = {}
    for cid in sorted(lib["cluster_id"].unique()):
        if int(cid) < 0:
            continue
        sub = lib[lib["cluster_id"] == cid]
        if sub.empty:
            continue
        row = sub.iloc[0]
        vid = row.get("representative_voyage_id")
        if vid is None or (isinstance(vid, float) and np.isnan(vid)):
            continue
        g = resampled_df[resampled_df[C.COL_VOYAGE_ID] == vid]
        if g.empty:
            continue
        arr = trajectory_array_from_df(g, max_points=max_points)
        out[int(cid)] = arr
    return out


@dataclass
class ClusterMatch:
    cluster_id: int
    distance: float


class ClusterMatcher:
    """
    Score each cluster by improved DTW between **normalized** window and **normalized** feature traj.

    Policy: for candidate cluster ``k``, transform both sequences with scaler ``k`` so the
    distance lives in the same space as offline CDDTW feature comparison (weighted Euclidean).
    """

    def __init__(
        self,
        _project_root: Path,
        cfg: dict[str, Any],
        store: ArtifactStore,
        region_id: str,
        partition: str,
        resampled_df: pd.DataFrame,
        max_points_feature: int | None = 500,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.region_id = region_id
        self.partition = partition
        self.weights = _dtw_weights_from_cfg(cfg)
        self.features_raw = build_feature_trajectory_by_cluster(
            store, region_id, partition, resampled_df, max_points=max_points_feature
        )
        self._scalers: dict[int, ClusterScaler] = {}
        for cid in self.features_raw:
            p = store.partition_dir(ArtifactKind.SCALERS, region_id, partition) / f"cluster_{cid}.json"
            if p.is_file():
                self._scalers[cid] = ClusterScaler.load_json(p)

    def match(self, window_raw: npt.NDArray[np.float64], top_k: int = 3) -> list[ClusterMatch]:
        """
        ``window_raw`` shape ``(T, 4)`` in physical units (same as resampled).

        Returns up to ``top_k`` clusters by ascending DTW distance.
        """
        scores: list[ClusterMatch] = []
        for cid, feat_raw in self.features_raw.items():
            sc = self._scalers.get(cid)
            if sc is None:
                continue
            w_n = sc.transform(window_raw.reshape(-1, 4)).reshape(window_raw.shape[0], 4)
            # resample feature to window length for stability: simple linspace indices
            T = w_n.shape[0]
            if len(feat_raw) == 0:
                continue
            if len(feat_raw) != T:
                idx = np.linspace(0, len(feat_raw) - 1, num=T, dtype=int)
                feat_s = feat_raw[idx]
            else:
                feat_s = feat_raw
            f_n = sc.transform(feat_s.reshape(-1, 4)).reshape(T, 4)
            d = compute_improved_dtw(w_n, f_n, weights=self.weights)
            scores.append(ClusterMatch(cluster_id=cid, distance=float(d)))
        scores.sort(key=lambda x: x.distance)
        return scores[: max(1, top_k)]
