"""Ball-Tree radius queries."""

from __future__ import annotations

import numpy as np

from rstpm.clustering.balltree_index import build_balltree, query_radius, query_radius_batch


def test_radius_matches_bruteforce() -> None:
    pts = np.array([[0.0, 0.0], [0.0005, 0.0], [10.0, 10.0]], dtype=np.float64)
    tree = build_balltree(pts, leaf_size=10, metric="euclidean")
    inds, dists = query_radius_batch(tree, pts, radius=0.002)
    bf0 = np.linalg.norm(pts - pts[0], axis=1) <= 0.002
    assert set(inds[0].tolist()) == set(np.nonzero(bf0)[0].tolist())


def test_query_radius_single_matches_batch_first_row() -> None:
    pts = np.array([[0.0, 0.0], [0.0005, 0.0], [10.0, 10.0]], dtype=np.float64)
    tree = build_balltree(pts, leaf_size=10, metric="euclidean")
    ind1, dist1 = query_radius(tree, pts[0], radius=0.002)
    indb, distb = query_radius_batch(tree, pts[:1], radius=0.002)
    assert np.array_equal(ind1[0], indb[0])
    assert np.allclose(dist1[0], distb[0])
