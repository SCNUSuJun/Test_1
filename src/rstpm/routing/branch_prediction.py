"""Per-branch prediction using each branch's cluster RSTPM bundle."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from rstpm.routing.branch_candidates import BranchCandidate


def predict_paths_for_branches_from_raw(
    get_predictor: Callable[[int], Any],
    branches: list[BranchCandidate],
    window_raw: npt.NDArray[np.floating[Any]],
    horizon: int,
) -> dict[str, npt.NDArray[np.float64]]:
    """
    For each branch with ``cluster_id``, use that cluster's window length and scaler on a tail of
    ``window_raw``, then roll out in normalized space.

    Branches without ``cluster_id``, missing registry entries, or insufficient raw history are omitted.

    ``get_predictor`` returns a ``RollingPredictor``-like object (``window_length``,
    ``window_raw_to_norm``, ``predict_recursive_normalized``); kept untyped here to avoid importing
    ``torch`` at module import time.
    """
    out: dict[str, npt.NDArray[np.float64]] = {}
    for br in branches:
        if br.cluster_id is None:
            continue
        try:
            pred = get_predictor(int(br.cluster_id))
        except KeyError:
            continue
        wl = int(pred.window_length)
        if window_raw.shape[0] < wl:
            continue
        tail = np.asarray(window_raw[-wl:], dtype=np.float64)
        wn = pred.window_raw_to_norm(tail)
        out[br.branch_id] = pred.predict_recursive_normalized(wn, horizon)
    return out
