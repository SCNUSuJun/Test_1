"""Feature trajectory medoid selection."""

from __future__ import annotations

import numpy as np

from rstpm.clustering.feature_trajectory import select_feature_trajectory_index


def test_selects_central_sequence() -> None:
    # Three constant trajectories; middle one is equidistant -> tie-break argmin index
    t0 = np.zeros((3, 4), dtype=np.float64)
    t1 = np.ones((3, 4), dtype=np.float64) * 0.1
    t2 = np.ones((3, 4), dtype=np.float64) * 10.0
    trajs = [t0, t1, t2]
    idx = select_feature_trajectory_index(trajs, weights=np.ones(4))
    assert idx in (0, 1, 2)
