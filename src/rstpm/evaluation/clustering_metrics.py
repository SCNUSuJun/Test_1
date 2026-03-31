"""Evaluation-stage clustering quality helpers (wraps offline CDDTW metrics)."""

from __future__ import annotations

from typing import Any

from rstpm.clustering.metrics import evaluate_cluster_compactness


def cluster_compactness_summary(
    clusters: list[list[Any]],
    weights: Any = None,
) -> dict[str, Any]:
    """Delegate to ``evaluate_cluster_compactness`` for reports."""
    return evaluate_cluster_compactness(clusters, weights=weights)
