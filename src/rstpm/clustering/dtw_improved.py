"""Improved DTW with paper recurrence (not standard DTW)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray

from rstpm.domain import constants as C

INF = float("inf")


def point_distance(
    a: NDArray[np.floating[Any]],
    b: NDArray[np.floating[Any]],
    weights: NDArray[np.floating[Any]] | None = None,
) -> float:
    """
    Weighted Euclidean distance between two state vectors (e.g. LON,LAT,SOG,COG).

    NaN components are ignored in the sum; if none valid, returns ``inf``.
    """
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        mask = np.isfinite(diff) & np.isfinite(w) & (w > 0)
        if not np.any(mask):
            return INF
        v = diff[mask] * w[mask]
        return float(np.sqrt(np.sum(v * v)))
    mask = np.isfinite(diff)
    if not np.any(mask):
        return INF
    v = diff[mask]
    return float(np.sqrt(np.sum(v * v)))


def compute_improved_dtw(
    seq_a: NDArray[np.floating[Any]],
    seq_b: NDArray[np.floating[Any]],
    weights: NDArray[np.floating[Any]] | None = None,
    dist_fn: Callable[[Any, Any], float] | None = None,
) -> float:
    """
    Paper improved DTW with recurrence::

        DTW(m,n) = d(m,n) + min(DTW(m-1,n-1), DTW(m-2,n-1), DTW(m-1,n-2))

    Indices ``m,n`` are 1-based in the paper; here ``seq_a`` has length M, ``seq_b`` has length N.
    ``DP[i,j]`` aligns prefix ``seq_a[:i]`` with ``seq_b[:j]`` (i,j from 0..M and 0..N).

    This is **not** standard DTW (which uses a different triple min).
    """
    if dist_fn is None:

        def _default_dist(u: Any, v: Any) -> float:
            return point_distance(np.asarray(u), np.asarray(v), weights)

        dist_fn = _default_dist

    a = np.asarray(seq_a, dtype=np.float64)
    b = np.asarray(seq_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("seq_a and seq_b must be 2-D (T, F)")
    m, n = a.shape[0], b.shape[0]
    if m == 0 or n == 0:
        return INF

    dp = np.full((m + 1, n + 1), INF, dtype=np.float64)
    dp[0, 0] = 0.0

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            d = dist_fn(a[i - 1], b[j - 1])
            cands: list[float] = [dp[i - 1, j - 1]]
            if i >= 2:
                cands.append(dp[i - 2, j - 1])
            if j >= 2:
                cands.append(dp[i - 1, j - 2])
            best = min(cands)
            if best < INF:
                dp[i, j] = d + best

    return float(dp[m, n])


def compute_pairwise_dtw_matrix(
    trajectories: list[NDArray[np.floating[Any]]],
    weights: NDArray[np.floating[Any]] | None = None,
) -> NDArray[np.floating[Any]]:
    """Symmetric pairwise improved DTW matrix (n × n)."""
    n = len(trajectories)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        mat[i, i] = 0.0
        for j in range(i + 1, n):
            d = compute_improved_dtw(trajectories[i], trajectories[j], weights=weights)
            mat[i, j] = mat[j, i] = d
    return mat


def trajectory_array_from_df(df, max_points: int | None = None) -> NDArray[np.floating[Any]]:
    """Extract (T, 4) array of LON,LAT,SOG,COG sorted by time."""
    import pandas as pd

    sub = df.sort_values(C.COL_TIMESTAMP)
    cols = [C.COL_LON, C.COL_LAT, C.COL_SOG, C.COL_COG]
    arr = sub[cols].to_numpy(dtype=np.float64)
    if max_points is not None and len(arr) > max_points:
        idx = np.linspace(0, len(arr) - 1, num=max_points, dtype=int)
        arr = arr[idx]
    return arr


def reverse_trajectory_sequence(seq: NDArray[np.floating[Any]]) -> NDArray[np.floating[Any]]:
    """Reverse row order (for opposite-direction feature comparison)."""
    return np.flipud(np.asarray(seq, dtype=np.float64).copy())
