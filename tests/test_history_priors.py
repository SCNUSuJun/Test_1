"""Per-vessel branch priors from cluster assignment history."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.features.history_priors import estimate_vessel_branch_prior
from rstpm.routing.branch_candidates import BranchCandidate


def test_estimate_vessel_branch_prior_from_mmsi_history() -> None:
    hist = pd.DataFrame(
        {
            C.COL_MMSI: [100, 100, 100, 200],
            C.COL_CLUSTER_ID: [1, 1, 2, 1],
        }
    )
    pl = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    branches = [
        BranchCandidate(branch_id="b1", polyline_ll=pl, cluster_id=1),
        BranchCandidate(branch_id="b2", polyline_ll=pl, cluster_id=2),
    ]
    p = estimate_vessel_branch_prior(100, "fork_a", hist, branches)
    assert abs(p["b1"] - 2 / 3) < 1e-6
    assert abs(p["b2"] - 1 / 3) < 1e-6


def test_estimate_vessel_branch_prior_uniform_without_history() -> None:
    hist = pd.DataFrame({C.COL_MMSI: [999], C.COL_CLUSTER_ID: [0]})
    pl = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    branches = [
        BranchCandidate(branch_id="b1", polyline_ll=pl, cluster_id=1),
        BranchCandidate(branch_id="b2", polyline_ll=pl, cluster_id=2),
    ]
    p = estimate_vessel_branch_prior(100, "fork_a", hist, branches)
    assert abs(p["b1"] - 0.5) < 1e-9
    assert abs(p["b2"] - 0.5) < 1e-9
