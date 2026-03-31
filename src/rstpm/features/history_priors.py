"""Frequency priors from cluster sizes and per-vessel (MMSI) historical cluster counts."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.routing.branch_candidates import BranchCandidate


def prior_from_cluster_counts(counts: Mapping[int, int]) -> dict[str, Any]:
    """
    Normalize cluster sizes to a probability table ``cluster_id -> p``.

    Uniform if total is zero.
    """
    if not counts:
        return {"prior": {}, "type": "uniform_empty"}
    keys = sorted(counts.keys())
    arr = np.array([counts[k] for k in keys], dtype=np.float64)
    s = arr.sum()
    if s <= 0:
        p = np.ones_like(arr) / len(arr)
    else:
        p = arr / s
    return {"prior": {int(k): float(v) for k, v in zip(keys, p)}, "type": "count_based"}


def prior_from_assignments(assignments: pd.DataFrame, cluster_col: str = "cluster_id") -> dict[str, Any]:
    """Derive priors from ``assignments`` parquet column."""
    vc = assignments[cluster_col].value_counts()
    counts = {int(k): int(v) for k, v in vc.items() if int(k) >= 0}
    return prior_from_cluster_counts(counts)


def estimate_vessel_branch_prior(
    mmsi: Any,
    fork_id: str,
    history_assignments: pd.DataFrame,
    branches: list[BranchCandidate],
    cluster_col: str = C.COL_CLUSTER_ID,
) -> dict[str, float]:
    """
    Per-vessel prior over ``branch_id`` from historical voyage cluster labels.

    For each branch with ``cluster_id``, probability is the fraction of this MMSI's historical
    rows whose ``cluster_col`` matches that cluster. ``fork_id`` is reserved for future
    fork-specific conditioning. If the vessel has no history rows, returns a uniform distribution
    over branches that have a non-null ``cluster_id``.
    """
    del fork_id  # reserved for fork-conditioned histories
    keyed = [b for b in branches if b.cluster_id is not None]
    if not keyed:
        return {}
    if history_assignments.empty or C.COL_MMSI not in history_assignments.columns:
        u = 1.0 / len(keyed)
        return {b.branch_id: u for b in keyed}
    if cluster_col not in history_assignments.columns:
        u = 1.0 / len(keyed)
        return {b.branch_id: u for b in keyed}

    sub = history_assignments[history_assignments[C.COL_MMSI] == mmsi]
    if sub.empty:
        u = 1.0 / len(keyed)
        return {b.branch_id: u for b in keyed}

    total = int(len(sub))
    if total <= 0:
        u = 1.0 / len(keyed)
        return {b.branch_id: u for b in keyed}

    cl = pd.to_numeric(sub[cluster_col], errors="coerce").fillna(-1).astype(np.int64)
    out: dict[str, float] = {}
    for b in keyed:
        cid = int(b.cluster_id)  # type: ignore[arg-type]
        cnt = int((cl == cid).sum())
        out[b.branch_id] = float(cnt) / float(total)
    s = sum(out.values())
    if s <= 0:
        u = 1.0 / len(keyed)
        return {b.branch_id: u for b in keyed}
    return {k: v / s for k, v in out.items()}
