"""OD feature table and DBSCAN."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.clustering.cluster_refinement import connected_components_from_threshold
from rstpm.clustering.dbscan_od import (
    assign_coarse_cluster_labels,
    build_od_feature_table,
    cluster_od_points,
)
from rstpm.clustering.metrics import mean_intra_cluster_distance


def test_build_od_and_cluster() -> None:
    ts = pd.date_range("2020-01-01", periods=3, freq="h", tz="UTC").tz_localize(None)
    df = pd.DataFrame(
        {
            C.COL_VOYAGE_ID: ["a", "a", "a", "b", "b", "b"],
            C.COL_MMSI: [1, 1, 1, 2, 2, 2],
            C.COL_TIMESTAMP: list(ts) + list(ts),
            C.COL_LON: [114.0, 114.01, 114.02, 114.5, 114.51, 114.52],
            C.COL_LAT: [30.0, 30.0, 30.0, 30.5, 30.5, 30.5],
            C.COL_SOG: [5.0] * 6,
            C.COL_COG: [1.0] * 6,
        }
    )
    od = build_od_feature_table(df)
    assert len(od) == 2
    lab = cluster_od_points(od, eps=0.01, min_samples=2, metric="euclidean")
    out = assign_coarse_cluster_labels(od, lab)
    assert C.COL_COARSE_CLUSTER_ID in out.columns


def test_connected_components_threshold_merges_close_pairs() -> None:
    D = np.array(
        [
            [0.0, 0.5, 10.0],
            [0.5, 0.0, 10.0],
            [10.0, 10.0, 0.0],
        ],
        dtype=np.float64,
    )
    lab = connected_components_from_threshold(D, threshold=1.0)
    assert lab[0] == lab[1]
    assert lab[2] != lab[0]


def test_mean_intra_single_trajectory_zero() -> None:
    t = [np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)]
    assert mean_intra_cluster_distance(t) == 0.0
