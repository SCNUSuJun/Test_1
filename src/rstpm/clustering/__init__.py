"""CDDTW clustering: OD DBSCAN, improved DTW, refinement, feature trajectories, merge."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__: list[str] = ["run_cddtw_from_resampled_df"]


def __getattr__(name: str) -> Any:
    """Lazy export so ``import rstpm.clustering.balltree_index`` does not pull pandas-heavy pipeline."""
    if name == "run_cddtw_from_resampled_df":
        return import_module("rstpm.clustering.cddtw_pipeline").run_cddtw_from_resampled_df
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
