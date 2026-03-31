"""Clustering quality metrics (intra-cluster distance, compactness)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from rstpm.clustering.dtw_improved import compute_pairwise_dtw_matrix


def mean_intra_cluster_distance(
    trajectories: list[npt.NDArray[np.floating[Any]]],
    weights: npt.NDArray[np.floating[Any]] | None = None,
) -> float:
    """
    Mean pairwise improved DTW over all unordered pairs (excluding diagonal).

    Returns 0 for |cluster| < 2.
    """
    n = len(trajectories)
    if n < 2:
        return 0.0
    D = compute_pairwise_dtw_matrix(trajectories, weights=weights)
    tri = D[np.triu_indices_from(D, k=1)]
    tri = tri[np.isfinite(tri)]
    return float(np.mean(tri)) if tri.size else 0.0


def evaluate_cluster_compactness(
    clusters: list[list[npt.NDArray[np.floating[Any]]]],
    weights: npt.NDArray[np.floating[Any]] | None = None,
) -> dict[str, Any]:
    """
    Per-cluster and global summary: mean intra-cluster distance S(C_i) style.
    """
    per: dict[str, float] = {}
    vals: list[float] = []
    for i, trajs in enumerate(clusters):
        m = mean_intra_cluster_distance(trajs, weights=weights)
        per[f"cluster_{i}"] = m
        if len(trajs) >= 2:
            vals.append(m)
    return {
        "per_cluster_mean_intra_dtw": per,
        "global_mean_intra_dtw": float(np.mean(vals)) if vals else 0.0,
        "n_clusters_evaluated": len(vals),
    }


def build_eval_report(
    compactness: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge compactness dict with optional pipeline metadata."""
    out = dict(compactness)
    if extra:
        out["meta"] = extra
    return out
