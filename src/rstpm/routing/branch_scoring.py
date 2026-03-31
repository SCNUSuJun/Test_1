"""Fuse historical priors with centerline deviation for branch ranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import numpy.typing as npt

from rstpm.routing.branch_candidates import BranchCandidate
from rstpm.trajectory.geometry import haversine_meters


def mean_distance_to_polyline_meters(path_ll: npt.NDArray[np.float64], poly_ll: npt.NDArray[np.float64]) -> float:
    """Mean haversine distance from each path point to nearest segment sample on polyline."""
    if len(path_ll) == 0 or len(poly_ll) == 0:
        return float("inf")
    dtot = 0.0
    for i in range(len(path_ll)):
        p = path_ll[i]
        best = float("inf")
        for j in range(len(poly_ll)):
            q = poly_ll[j]
            best = min(best, haversine_meters(float(p[0]), float(p[1]), float(q[0]), float(q[1])))
        dtot += best
    return float(dtot / len(path_ll))


@dataclass
class BranchScore:
    branch_id: str
    prior_log: float
    geom_score: float
    total_score: float
    path_ll: npt.NDArray[np.float64]


def score_branches(
    candidates: list[BranchCandidate],
    prior_map: Mapping[str, float] | None,
    predicted_paths_ll: dict[str, npt.NDArray[np.float64]],
    w_prior: float = 1.0,
    w_geom: float = 0.01,
) -> list[BranchScore]:
    """
    Higher ``total_score`` is better.

    ``prior_map`` branch_id -> probability; missing keys use uniform.
    ``geom_score`` uses negative mean distance (meters) so closer centerlines win.
    """
    n = len(candidates)
    if n == 0:
        return []
    if prior_map:
        s = sum(max(float(prior_map.get(c.branch_id, 0.0)), 1e-12) for c in candidates)
        pri = {c.branch_id: max(float(prior_map.get(c.branch_id, 1e-12)), 1e-12) / s for c in candidates}
    else:
        pri = {c.branch_id: 1.0 / n for c in candidates}

    out: list[BranchScore] = []
    for c in candidates:
        p = pri.get(c.branch_id, 1.0 / n)
        logp = float(np.log(p))
        path = predicted_paths_ll.get(c.branch_id)
        if path is None or len(path) == 0:
            geom = -1e6
        else:
            geom = -mean_distance_to_polyline_meters(path[:, :2], c.polyline_ll)
        tot = w_prior * logp + w_geom * geom
        out.append(
            BranchScore(
                branch_id=c.branch_id,
                prior_log=logp,
                geom_score=geom,
                total_score=tot,
                path_ll=path if path is not None else np.zeros((0, 4)),
            )
        )
    out.sort(key=lambda x: x.total_score, reverse=True)
    return out
