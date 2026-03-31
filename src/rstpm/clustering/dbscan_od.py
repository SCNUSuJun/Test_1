"""Origin–destination (start/end) feature extraction and DBSCAN coarse clustering."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.cluster import DBSCAN

from rstpm.domain import constants as C
from rstpm.clustering.balltree_index import build_balltree, query_radius_batch


def build_od_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per ``voyage_id``: start LON/LAT, end LON/LAT (first/last by timestamp).
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                C.COL_VOYAGE_ID,
                C.COL_MMSI,
                "start_lon",
                "start_lat",
                "end_lon",
                "end_lat",
            ]
        )
    need = {C.COL_VOYAGE_ID, C.COL_TIMESTAMP, C.COL_LON, C.COL_LAT}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"build_od_feature_table missing columns: {missing}")

    rows: list[dict[str, Any]] = []
    for vid, g in df.groupby(C.COL_VOYAGE_ID, sort=False):
        g = g.sort_values(C.COL_TIMESTAMP)
        first = g.iloc[0]
        last = g.iloc[-1]
        mmsi = first[C.COL_MMSI] if C.COL_MMSI in g.columns else None
        rows.append(
            {
                C.COL_VOYAGE_ID: vid,
                C.COL_MMSI: mmsi,
                "start_lon": float(first[C.COL_LON]),
                "start_lat": float(first[C.COL_LAT]),
                "end_lon": float(last[C.COL_LON]),
                "end_lat": float(last[C.COL_LAT]),
            }
        )
    return pd.DataFrame(rows)


def cluster_od_points(
    od_table: pd.DataFrame,
    eps: float,
    min_samples: int,
    metric: str = "euclidean",
    ball_tree_leaf_size: int = 40,
) -> NDArray[np.intp]:
    """
    Run DBSCAN on 4D features [start_lon, start_lat, end_lon, end_lat].

    Uses ``algorithm='ball_tree'`` when supported for the metric.
    """
    if od_table.empty:
        return np.array([], dtype=np.intp)
    X = od_table[["start_lon", "start_lat", "end_lon", "end_lat"]].to_numpy(dtype=np.float64)
    algo = "ball_tree" if metric in ("euclidean", "minkowski") else "auto"
    db = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric=metric,
        algorithm=algo,
        leaf_size=ball_tree_leaf_size,
    )
    return db.fit_predict(X).astype(np.intp)


def assign_coarse_cluster_labels(od_table: pd.DataFrame, labels: NDArray[np.intp]) -> pd.DataFrame:
    """Attach ``coarse_cluster_id`` column (noise = -1)."""
    out = od_table.copy()
    out[C.COL_COARSE_CLUSTER_ID] = labels
    return out


def scan_dbscan_parameter_grid(
    od_table: pd.DataFrame,
    eps_candidates: list[float],
    min_samples_candidates: list[int],
    metric: str = "euclidean",
    ball_tree_leaf_size: int = 40,
) -> pd.DataFrame:
    """
    Grid scan reporting n_clusters (excluding noise), n_noise for each parameter pair.

    Skeleton for paper-style transition-interval search.
    """
    records: list[dict[str, Any]] = []
    if od_table.empty:
        return pd.DataFrame(records)
    for eps in eps_candidates:
        for ms in min_samples_candidates:
            lab = cluster_od_points(od_table, eps, ms, metric=metric, ball_tree_leaf_size=ball_tree_leaf_size)
            n_noise = int(np.sum(lab == -1))
            uniq = set(int(x) for x in lab if x != -1)
            records.append(
                {
                    "eps": eps,
                    "min_samples": ms,
                    "n_clusters": len(uniq),
                    "n_noise": n_noise,
                }
            )
    return pd.DataFrame(records)


def balltree_radius_neighbors_count(
    od_table: pd.DataFrame,
    radius: float,
    leaf_size: int = 40,
) -> list[int]:
    """
    For each OD point, count neighbors within ``radius`` (euclidean on 4D); sanity vs DBSCAN eps.
    """
    if od_table.empty:
        return []
    X = od_table[["start_lon", "start_lat", "end_lon", "end_lat"]].to_numpy(dtype=np.float64)
    tree = build_balltree(X, leaf_size=leaf_size, metric="euclidean")
    inds, _ = query_radius_batch(tree, X, radius=radius)
    return [len(i) for i in inds]