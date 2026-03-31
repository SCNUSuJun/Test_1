"""Improved DTW recurrence (paper) vs standard DTW."""

from __future__ import annotations

import numpy as np

from rstpm.clustering.cluster_merge import feature_pair_distance
from rstpm.clustering.dtw_improved import compute_improved_dtw, point_distance


def _standard_dtw_cost(a: np.ndarray, b: np.ndarray) -> float:
    """Classic DTW: D[i,j] = d + min(D[i-1,j], D[i,j-1], D[i-1,j-1])."""
    m, n = len(a), len(b)
    inf = float("inf")
    dp = np.full((m + 1, n + 1), inf)
    dp[0, 0] = 0.0
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            d = point_distance(a[i - 1], b[j - 1])
            dp[i, j] = d + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[m, n])


def test_improved_differs_from_standard_on_toy() -> None:
    # Length mismatch tends to separate paper recurrence from classic DTW min triple
    a = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    b = np.array([[0.0], [3.0]], dtype=np.float64)
    imp = compute_improved_dtw(a, b, weights=None)
    std = _standard_dtw_cost(a, b)
    assert np.isfinite(imp)
    assert abs(imp - std) > 1e-6


def test_improved_symmetric_nonnegative() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 2))
    b = rng.normal(size=(6, 2))
    d1 = compute_improved_dtw(a, b)
    d2 = compute_improved_dtw(b, a)
    assert d1 >= 0 and d2 >= 0
    assert abs(d1 - d2) < 1e-5


def test_feature_pair_distance_merge_reverse_prefers_aligned_direction() -> None:
    f1 = np.array([[0.0], [1.0], [2.0]], dtype=np.float64)
    f2 = np.flip(f1, axis=0)
    d_forward_only = feature_pair_distance(f1, f2, None, merge_reverse_direction=False)
    d_with_reverse = feature_pair_distance(f1, f2, None, merge_reverse_direction=True)
    assert d_with_reverse <= d_forward_only
    assert d_with_reverse < 1e-6
