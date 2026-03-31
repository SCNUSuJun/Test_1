"""Intra-coarse-cluster splitting using pairwise improved DTW."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import numpy.typing as npt

from rstpm.clustering.dtw_improved import compute_pairwise_dtw_matrix


def connected_components_from_threshold(D: npt.NDArray[np.floating[Any]], threshold: float) -> npt.NDArray[np.intp]:
    """
    Build graph where edge (i,j) exists if D[i,j] <= threshold (i!=j); return component labels 0..k-1.
    """
    n = D.shape[0]
    if n == 0:
        return np.array([], dtype=np.intp)
    parent = np.arange(n, dtype=np.intp)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return int(x)

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if np.isfinite(D[i, j]) and D[i, j] <= threshold:
                union(i, j)

    roots = np.array([find(i) for i in range(n)], dtype=np.intp)
    uniq, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.intp)


def refinement_threshold_from_matrix(
    D: npt.NDArray[np.floating[Any]],
    cfg: Mapping[str, Any],
) -> float:
    """Pick distance threshold from config or quantile of finite upper-triangle distances."""
    thr = cfg.get("distance_threshold")
    if thr is not None:
        return float(thr)
    q = float(cfg.get("distance_quantile", 0.35))
    tri = D[np.triu_indices_from(D, k=1)]
    tri = tri[np.isfinite(tri)]
    if tri.size == 0:
        return 0.0
    return float(np.quantile(tri, q))


def refine_cluster_by_dtw(
    trajectories: list[npt.NDArray[np.floating[Any]]],
    refinement_cfg: Mapping[str, Any],
    weights: npt.NDArray[np.floating[Any]] | None = None,
) -> npt.NDArray[np.intp]:
    """
    Return local fine labels (length n) for one coarse cluster's trajectories.
    """
    n = len(trajectories)
    if n == 0:
        return np.array([], dtype=np.intp)
    if n == 1:
        return np.zeros(1, dtype=np.intp)
    D = compute_pairwise_dtw_matrix(trajectories, weights=weights)
    thr = refinement_threshold_from_matrix(D, refinement_cfg)
    return connected_components_from_threshold(D, thr)


def refine_all_coarse_groups(
    coarse_ids: list[Any],
    trajectory_lists: list[list[npt.NDArray[np.floating[Any]]]],
    refinement_cfg: Mapping[str, Any],
    weights: npt.NDArray[np.floating[Any]] | None = None,
) -> list[npt.NDArray[np.intp]]:
    """For each coarse cluster group, run ``refine_cluster_by_dtw``."""
    out: list[npt.NDArray[np.intp]] = []
    for trajs in trajectory_lists:
        out.append(refine_cluster_by_dtw(trajs, refinement_cfg, weights=weights))
    return out
