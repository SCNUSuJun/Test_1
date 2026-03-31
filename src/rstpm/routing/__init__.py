"""Multifork branch candidates, predictions, and scoring."""

from __future__ import annotations

from typing import Any

from rstpm.routing.branch_candidates import BranchCandidate, ForkContext, candidates_from_channel_graph
from rstpm.routing.branch_scoring import BranchScore, score_branches


def __getattr__(name: str) -> Any:
    """Lazy import: ``branch_prediction`` pulls in ``torch`` via ``RollingPredictor``."""
    if name == "predict_paths_for_branches_from_raw":
        from rstpm.routing.branch_prediction import predict_paths_for_branches_from_raw

        return predict_paths_for_branches_from_raw
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BranchCandidate",
    "ForkContext",
    "candidates_from_channel_graph",
    "predict_paths_for_branches_from_raw",
    "BranchScore",
    "score_branches",
]
