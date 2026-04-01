"""Config merge and YAML loading."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from rstpm.domain.enums import ArtifactKind
from rstpm.io.artifact_layout import CLEAN_POINTS_FILENAME
from rstpm.io.artifact_store import ArtifactStore
from rstpm.io.raw_loader import raw_csv_usecols_from_config
from rstpm.utils.io_utils import deep_merge, load_merged_config, load_yaml_file
from rstpm.utils.time_utils import date_to_dataframe_partition_str


def test_deep_merge_nested() -> None:
    base = {"paths": {"a": 1, "b": 2}, "x": 0}
    over = {"paths": {"b": 3, "c": 4}}
    deep_merge(base, over)
    assert base["paths"]["a"] == 1
    assert base["paths"]["b"] == 3
    assert base["paths"]["c"] == 4
    assert base["x"] == 0


def test_load_merged_config_repo_configs() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg_dir = root / "configs"
    cfg = load_merged_config(cfg_dir)
    assert "paths" in cfg
    assert "artifacts_root" in cfg["paths"]
    assert "quality" in cfg
    assert cfg["regions"]["la_lb_port"]["max_lon"] == -117.90
    assert cfg["regions"]["la_lb_port_bbox"]["min_lon"] == -118.35
    assert cfg["regions"]["la_lb_main_routes"]["max_lat"] == 33.78
    assert cfg["eval"]["train_test_split_strategy"] == "annual"


def test_load_yaml_missing_returns_empty() -> None:
    assert load_yaml_file(Path("/nonexistent/nope.yaml")) == {}


def test_raw_csv_usecols_from_config_sorted_unique() -> None:
    read_cfg = {
        "raw_column_map": {"longitude": "LON", "mmsi": "MMSI"},
        "raw_column_aliases": {"LON": ["lon", "longitude"]},
    }
    cols = raw_csv_usecols_from_config(read_cfg)
    assert cols is not None
    assert set(cols) >= {"longitude", "mmsi", "lon"}


def test_artifact_store_parquet_json_roundtrip(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    store = ArtifactStore(artifacts_root=root)
    part = date_to_dataframe_partition_str(date(2020, 1, 1))
    df = pd.DataFrame({"a": [1, 2]})
    pq = store.write_parquet(df, ArtifactKind.CLEAN_POINTS, "r1", part, CLEAN_POINTS_FILENAME)
    assert pq.exists()
    loaded = store.read_parquet(ArtifactKind.CLEAN_POINTS, "r1", part, CLEAN_POINTS_FILENAME)
    assert len(loaded) == 2
    meta = {"rows": 2}
    jp = store.write_json(meta, ArtifactKind.CLEAN_POINTS, "r1", part, "manifest.json")
    assert jp.exists()
    assert store.read_json(ArtifactKind.CLEAN_POINTS, "r1", part, "manifest.json") == meta
