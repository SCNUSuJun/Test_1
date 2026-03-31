"""Per-branch rolling prediction uses distinct cluster predictors."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from rstpm.routing.branch_candidates import BranchCandidate
from rstpm.routing.branch_prediction import predict_paths_for_branches_from_raw


def test_predict_paths_calls_get_predictor_per_branch() -> None:
    used: list[int] = []

    def make_pred(cid: int) -> MagicMock:
        m = MagicMock()
        m.window_length = 2
        m.window_raw_to_norm = lambda x: x  # noqa: ARG005
        m.predict_recursive_normalized = MagicMock(
            return_value=np.zeros((3, 4), dtype=np.float64)
        )
        m.cluster_id = cid
        return m

    predictors = {1: make_pred(1), 2: make_pred(2)}

    def get_predictor(cid: int) -> MagicMock:
        used.append(cid)
        return predictors[cid]

    pl = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    branches = [
        BranchCandidate(branch_id="a", polyline_ll=pl, cluster_id=1),
        BranchCandidate(branch_id="b", polyline_ll=pl, cluster_id=2),
    ]
    w_raw = np.zeros((4, 4), dtype=np.float64)
    out = predict_paths_for_branches_from_raw(get_predictor, branches, w_raw, horizon=3)
    assert set(out.keys()) == {"a", "b"}
    assert set(used) == {1, 2}
    predictors[1].predict_recursive_normalized.assert_called_once()
    predictors[2].predict_recursive_normalized.assert_called_once()
