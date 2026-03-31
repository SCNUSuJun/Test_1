"""Voyage-level splits and sliding windows."""

from __future__ import annotations

import pandas as pd

from rstpm.domain import constants as C
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sklearn.preprocessing import StandardScaler

from rstpm.datasets.scalers import ClusterScaler
from rstpm.datasets.window_builder import (
    build_windows_for_cluster_voyages,
    build_windows_for_cluster_voyages_with_meta,
    sliding_windows_for_voyage,
    split_voyage_ids,
)


def test_split_voyage_ids_disjoint() -> None:
    ids = [f"v{i}" for i in range(20)]
    tr, va, te = split_voyage_ids(
        ids,
        {"train_fraction": 0.6, "val_fraction": 0.2, "test_fraction": 0.2},
        random_seed=1,
    )
    assert tr.isdisjoint(va)
    assert tr.isdisjoint(te)
    assert va.isdisjoint(te)
    assert tr | va | te == set(ids)


def test_sliding_window_length_and_no_short_voyage() -> None:
    ts = pd.date_range("2020-01-01", periods=20, freq="min", tz="UTC").tz_localize(None)
    df = pd.DataFrame(
        {
            C.COL_TIMESTAMP: ts,
            C.COL_LON: np.linspace(114.0, 114.1, 20),
            C.COL_LAT: [30.0] * 20,
            C.COL_SOG: [5.0] * 20,
            C.COL_COG: [90.0] * 20,
        }
    )
    X, y = sliding_windows_for_voyage(df, window_length=5, stride=1)
    assert X.shape[0] == y.shape[0]
    assert X.shape[1] == 5 and X.shape[2] == 4
    assert y.shape[1] == 4


def test_build_windows_with_meta_aligns_indices_and_voyage() -> None:
    ts = pd.date_range("2020-01-01", periods=10, freq="min", tz="UTC").tz_localize(None)
    df_a = pd.DataFrame(
        {
            C.COL_VOYAGE_ID: ["a"] * 10,
            C.COL_TIMESTAMP: ts,
            C.COL_LON: np.arange(10, dtype=np.float64),
            C.COL_LAT: [30.0] * 10,
            C.COL_SOG: [1.0] * 10,
            C.COL_COG: [0.0] * 10,
        }
    )
    ts2 = pd.date_range("2020-02-01", periods=8, freq="min", tz="UTC").tz_localize(None)
    df_b = pd.DataFrame(
        {
            C.COL_VOYAGE_ID: ["b"] * 8,
            C.COL_TIMESTAMP: ts2,
            C.COL_LON: np.arange(100, 108, dtype=np.float64),
            C.COL_LAT: [31.0] * 8,
            C.COL_SOG: [2.0] * 8,
            C.COL_COG: [1.0] * 8,
        }
    )
    df = pd.concat([df_a, df_b], ignore_index=True)
    X1, y1 = build_windows_for_cluster_voyages(df, ["a", "b"], window_length=3, stride=2)
    X2, y2, meta = build_windows_for_cluster_voyages_with_meta(
        df, ["a", "b"], window_length=3, stride=2
    )
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)
    assert len(meta) == X2.shape[0]
    # First windows: voyage a, start 0 -> target row index 3 in sorted voyage a
    assert meta[0]["voyage_id"] == "a"
    assert meta[0]["t_start_idx"] == 0 and meta[0]["t_end_idx"] == 3
    g = df[df[C.COL_VOYAGE_ID] == "a"].sort_values(C.COL_TIMESTAMP)
    arr = g[list(C.CANONICAL_STATE_COLUMNS)].to_numpy(dtype=np.float64)
    assert np.allclose(X2[0], arr[0:3])
    assert np.allclose(y2[0], arr[3])


def test_cluster_scaler_json_roundtrip() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 4))
    cs = ClusterScaler(cluster_id=7, scaler=StandardScaler())
    cs.fit(X)
    with TemporaryDirectory() as td:
        p = Path(td) / "s.json"
        cs.save_json(p)
        cs2 = ClusterScaler.load_json(p)
    assert cs2.cluster_id == 7
    assert np.allclose(cs2.inverse_transform(cs2.transform(X)), X)
