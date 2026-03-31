"""Multifork branch scoring structure."""

from __future__ import annotations

import numpy as np

from rstpm.routing.branch_candidates import BranchCandidate, candidates_from_channel_graph
from rstpm.routing.branch_scoring import score_branches


def test_score_branches_orders_by_prior_and_geometry() -> None:
    cands = [
        BranchCandidate("a", np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)),
        BranchCandidate("b", np.array([[10.0, 10.0], [11.0, 10.0]], dtype=np.float64)),
    ]
    paths = {
        "a": np.array([[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0]], dtype=np.float64),
        "b": np.array([[10.0, 10.0, 0.0, 0.0], [20.0, 20.0, 0.0, 0.0]], dtype=np.float64),
    }
    prior = {"a": 0.9, "b": 0.1}
    scores = score_branches(cands, prior, paths, w_prior=1.0, w_geom=0.01)
    assert scores[0].branch_id == "a"


def test_candidates_default_without_graph() -> None:
    ctx = candidates_from_channel_graph(None, (114.0, 30.0), top_k=3)
    assert len(ctx.candidates) == 1
    assert ctx.candidates[0].branch_id == "default"
