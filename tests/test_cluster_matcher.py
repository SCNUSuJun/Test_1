"""Cluster matcher DTW ranking on toy artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.domain.enums import ArtifactKind
from rstpm.io.artifact_store import ArtifactStore
from rstpm.inference.cluster_matcher import ClusterMatcher


def test_matcher_prefers_matching_cluster(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    store = ArtifactStore(artifacts_root=art)
    region, part = "r1", "2020-01-01"
    vid0, vid1 = "v0", "v1"
    ts = pd.date_range("2020-01-01", periods=8, freq="min", tz="UTC").tz_localize(None)
    rows = []
    for i in range(8):
        rows.append(
            {
                C.COL_VOYAGE_ID: vid0,
                C.COL_TIMESTAMP: ts[i],
                C.COL_LON: 114.0 + i * 0.001,
                C.COL_LAT: 30.0,
                C.COL_SOG: 5.0,
                C.COL_COG: 90.0,
            }
        )
    for i in range(8):
        rows.append(
            {
                C.COL_VOYAGE_ID: vid1,
                C.COL_TIMESTAMP: ts[i],
                C.COL_LON: 120.0 + i * 0.1,
                C.COL_LAT: 35.0,
                C.COL_SOG: 1.0,
                C.COL_COG: 0.0,
            }
        )
    resampled = pd.DataFrame(rows)
    lib = pd.DataFrame(
        [
            {"cluster_id": 0, "representative_voyage_id": vid0},
            {"cluster_id": 1, "representative_voyage_id": vid1},
        ]
    )
    store.write_parquet(lib, ArtifactKind.FEATURE_TRAJECTORIES, region, part, "library.parquet")
    for cid, vid in [(0, vid0), (1, vid1)]:
        sub = resampled[resampled[C.COL_VOYAGE_ID] == vid][list(C.CANONICAL_STATE_COLUMNS)].to_numpy()
        from rstpm.datasets.scalers import ClusterScaler
        from sklearn.preprocessing import StandardScaler

        cs = ClusterScaler(cluster_id=cid, scaler=StandardScaler())
        cs.fit(sub)
        p = store.partition_dir(ArtifactKind.SCALERS, region, part)
        p.mkdir(parents=True, exist_ok=True)
        cs.save_json(p / f"cluster_{cid}.json")

    cfg = {"clustering": {"dtw": {"feature_weights": {"lon": 1, "lat": 1, "sog": 0.01, "cog": 0.01}}}}
    m = ClusterMatcher(tmp_path, cfg, store, region, part, resampled, max_points_feature=50)
    win = resampled[resampled[C.COL_VOYAGE_ID] == vid0].sort_values(C.COL_TIMESTAMP)[
        list(C.CANONICAL_STATE_COLUMNS)
    ].to_numpy()[:8]
    if len(win) < 8:
        win = np.vstack([win, np.repeat(win[-1:], 8 - len(win), axis=0)])
    matches = m.match(win[:8], top_k=2)
    assert matches[0].cluster_id == 0
