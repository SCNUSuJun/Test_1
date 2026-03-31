"""Merge fine clusters by improved DTW between feature trajectories (optional reverse)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import numpy.typing as npt

from rstpm.clustering.dtw_improved import compute_improved_dtw, reverse_trajectory_sequence


def feature_pair_distance(
    f1: npt.NDArray[np.floating[Any]],
    f2: npt.NDArray[np.floating[Any]],
    weights: npt.NDArray[np.floating[Any]] | None,
    merge_reverse_direction: bool,
) -> float:
    """Minimum improved DTW between features, optionally vs reversed ``f2``."""
    d0 = compute_improved_dtw(f1, f2, weights=weights)
    if not merge_reverse_direction:
        return d0
    f2r = reverse_trajectory_sequence(f2)
    d1 = compute_improved_dtw(f1, f2r, weights=weights)
    return float(min(d0, d1))


def merge_similar_feature_clusters(
    features: list[npt.NDArray[np.floating[Any]]],
    merge_cfg: Mapping[str, Any],
    weights: npt.NDArray[np.floating[Any]] | None = None,
) -> npt.NDArray[np.intp]:
    """
    Union clusters whose pairwise feature distance falls below threshold.

    Returns label per input feature index (same length as ``features``), merged 0..K-1.
    """
    n = len(features)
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

    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = feature_pair_distance(
                features[i],
                features[j],
                weights,
                bool(merge_cfg.get("merge_reverse_direction", True)),
            )
            D[i, j] = D[j, i] = d

    thr = merge_cfg.get("feature_distance_threshold")
    if thr is None:
        q = float(merge_cfg.get("feature_distance_quantile", 0.4))
        tri = D[np.triu_indices_from(D, k=1)]
        tri = tri[np.isfinite(tri)]
        thr = float(np.quantile(tri, q)) if tri.size else float("inf")
    else:
        thr = float(thr)

    for i in range(n):
        for j in range(i + 1, n):
            if np.isfinite(D[i, j]) and D[i, j] <= thr:
                union(i, j)

    roots = np.array([find(i) for i in range(n)], dtype=np.intp)
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.intp)


def merge_reverse_direction_enabled(merge_cfg: Mapping[str, Any]) -> bool:
    """Read merge_reverse_direction flag."""
    return bool(merge_cfg.get("merge_reverse_direction", True))
