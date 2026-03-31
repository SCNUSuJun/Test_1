"""Select medoid-style feature trajectory: minimum sum of improved DTW to others."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from rstpm.clustering.dtw_improved import compute_pairwise_dtw_matrix


def total_distance_to_others(D: npt.NDArray[np.floating[Any]], i: int) -> float:
    """Sum of distances from trajectory i to all others (row sum minus diagonal)."""
    row = D[i].copy()
    row[i] = 0.0
    s = float(np.nansum(row))
    return s


def select_feature_trajectory_index(
    trajectories: list[npt.NDArray[np.floating[Any]]],
    weights: npt.NDArray[np.floating[Any]] | None = None,
) -> int:
    """Index of trajectory minimizing total pairwise improved DTW to cluster members."""
    n = len(trajectories)
    if n == 0:
        raise ValueError("empty cluster")
    if n == 1:
        return 0
    D = compute_pairwise_dtw_matrix(trajectories, weights=weights)
    totals = [total_distance_to_others(D, i) for i in range(n)]
    return int(np.argmin(totals))


def select_feature_trajectory(
    trajectories: list[npt.NDArray[np.floating[Any]]],
    weights: npt.NDArray[np.floating[Any]] | None = None,
) -> tuple[int, npt.NDArray[np.floating[Any]]]:
    """Return (index, feature array)."""
    idx = select_feature_trajectory_index(trajectories, weights=weights)
    return idx, np.asarray(trajectories[idx], dtype=np.float64)
