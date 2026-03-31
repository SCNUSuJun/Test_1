"""Metrics, baseline comparison, optional plots."""

from __future__ import annotations

from typing import Any

__all__ = ["summarize_trajectory_errors", "evaluate_checkpoint_on_npz", "compare_rstpm_vs_gru"]


def __getattr__(name: str) -> Any:
    if name == "summarize_trajectory_errors":
        from rstpm.evaluation.trajectory_metrics import summarize_trajectory_errors

        return summarize_trajectory_errors
    if name == "evaluate_checkpoint_on_npz":
        from rstpm.evaluation.baseline_compare import evaluate_checkpoint_on_npz

        return evaluate_checkpoint_on_npz
    if name == "compare_rstpm_vs_gru":
        from rstpm.evaluation.baseline_compare import compare_rstpm_vs_gru

        return compare_rstpm_vs_gru
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
