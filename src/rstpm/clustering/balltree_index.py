"""Ball-Tree wrapper for radius neighbor queries (DBSCAN acceleration, spatial filters)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.neighbors import BallTree


def build_balltree(
    points: NDArray[np.floating[Any]],
    leaf_size: int = 40,
    metric: str = "euclidean",
    **metric_kw: Any,
) -> BallTree:
    """
    Build a ``sklearn.neighbors.BallTree`` on ``points`` (n_samples, n_features).

    Parameters
    ----------
    points:
        Observation matrix.
    leaf_size:
        BallTree leaf size.
    metric:
        Distance metric accepted by ``BallTree``.
    **metric_kw:
        Extra metric parameters (e.g. ``p`` for Minkowski).
    """
    if points.ndim != 2:
        raise ValueError("points must be 2-D")
    return BallTree(points, leaf_size=leaf_size, metric=metric, **metric_kw)


def query_radius(
    tree: BallTree,
    point: NDArray[np.floating[Any]],
    radius: float,
    sort_results: bool = True,
) -> tuple[NDArray[np.intp], NDArray[np.floating[Any]]]:
    """
    Return indices and distances of neighbors within ``radius`` of a single point.

    Shapes: indices (1, k), distances (1, k) per sklearn API.
    """
    p = np.asarray(point, dtype=np.float64)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    return tree.query_radius(p, r=radius, return_distance=True, sort_results=sort_results)


def query_radius_batch(
    tree: BallTree,
    points: NDArray[np.floating[Any]],
    radius: float,
    sort_results: bool = True,
) -> tuple[list[NDArray[np.intp]], list[NDArray[np.floating[Any]]]]:
    """
    Batch radius query for each row of ``points``.

    Returns lists of length n_queries; each entry is 1-D indices / distances.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError("points must be 2-D")
    ind, dist = tree.query_radius(pts, r=radius, return_distance=True, sort_results=sort_results)
    return [np.asarray(i, dtype=np.intp) for i in ind], [np.asarray(d, dtype=np.float64) for d in dist]
