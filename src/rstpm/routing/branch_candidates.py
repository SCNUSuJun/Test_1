"""Enumerate multifork candidate branches from channel graph (top-k)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import numpy.typing as npt


@dataclass
class BranchCandidate:
    """One downstream branch at a fork."""

    branch_id: str
    polyline_ll: npt.NDArray[np.float64]  # (N, 2) LON, LAT
    # If set, online multifork uses the per-cluster RSTPM bundle for this branch.
    cluster_id: int | None = None


@dataclass
class ForkContext:
    """Nearest fork and its candidate branches for the current vessel position."""

    fork_id: str
    fork_position_lonlat: tuple[float, float]
    candidates: list[BranchCandidate]


def candidates_from_channel_graph(
    graph: Mapping[str, Any] | None,
    vessel_position_ll: tuple[float, float],
    top_k: int = 3,
    max_candidates: int = 16,
) -> ForkContext:
    """
    If ``graph`` defines ``forks`` with ``branches`` polylines, pick nearest fork and return branches.

    Each branch may include ``cluster_id`` (int) for per-cluster prediction. Otherwise returns a
    single synthetic branch ``default`` (multifork scoring disabled upstream when |candidates|<2).
    """
    lon, lat = vessel_position_ll
    if not graph:
        return ForkContext(
            fork_id="none",
            fork_position_lonlat=(lon, lat),
            candidates=[
                BranchCandidate(
                    branch_id="default",
                    polyline_ll=np.array([vessel_position_ll, vessel_position_ll], dtype=np.float64),
                    cluster_id=None,
                )
            ],
        )

    forks = graph.get("forks") or []
    if not forks:
        return ForkContext(
            fork_id="none",
            fork_position_lonlat=(lon, lat),
            candidates=[
                BranchCandidate(
                    branch_id="default",
                    polyline_ll=np.array([vessel_position_ll, vessel_position_ll], dtype=np.float64),
                    cluster_id=None,
                )
            ],
        )

    best_fork: dict[str, Any] | None = None
    best_d = float("inf")
    for fk in forks:
        pos = fk.get("position") or [lon, lat]
        flon, flat = float(pos[0]), float(pos[1])
        d = (flon - lon) ** 2 + (flat - lat) ** 2
        if d < best_d:
            best_d = d
            best_fork = fk

    if best_fork is None:
        return ForkContext(fork_id="none", fork_position_lonlat=(lon, lat), candidates=[])

    fork_id = str(best_fork.get("fork_id", "unknown"))
    pos = best_fork.get("position") or [lon, lat]
    flon, flat = float(pos[0]), float(pos[1])

    branches_raw = best_fork.get("branches") or []
    cands: list[BranchCandidate] = []
    for br in branches_raw[:max_candidates]:
        bid = str(br.get("branch_id", "unknown"))
        pl = br.get("polyline") or []
        cid = br.get("cluster_id")
        cluster_id = int(cid) if cid is not None and not (isinstance(cid, float) and np.isnan(cid)) else None
        if len(pl) < 2:
            continue
        arr = np.array([[float(p[0]), float(p[1])] for p in pl], dtype=np.float64)
        cands.append(BranchCandidate(branch_id=bid, polyline_ll=arr, cluster_id=cluster_id))
    if not cands:
        return ForkContext(
            fork_id=fork_id,
            fork_position_lonlat=(flon, flat),
            candidates=[
                BranchCandidate(
                    branch_id="default",
                    polyline_ll=np.array([vessel_position_ll, vessel_position_ll], dtype=np.float64),
                    cluster_id=None,
                )
            ],
        )
    return ForkContext(fork_id=fork_id, fork_position_lonlat=(flon, flat), candidates=cands[:top_k])
