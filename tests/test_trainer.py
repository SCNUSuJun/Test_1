"""Minimal per-cluster training on synthetic npz."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from rstpm.datasets.scalers import ClusterScaler
from rstpm.domain.enums import ArtifactKind
from rstpm.io.artifact_store import ArtifactStore
from rstpm.models.model_registry import ModelRegistry
from rstpm.training.hyperparam_search import basic_grid_search
from rstpm.training.param_initializer import DEFAULT_BATCH_SIZE, suggest_training_hyperparams
from rstpm.training.trainer import TrainResult, train_one_cluster


def _layout_store(art: Path, region: str, part: str) -> ArtifactStore:
    store = ArtifactStore(artifacts_root=art)
    ds = store.partition_dir(ArtifactKind.DATASETS, region, part)
    ds.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 5, 4)).astype(np.float64)
    y = rng.normal(size=(24, 4)).astype(np.float64)
    np.savez_compressed(ds / "cluster_0_train.npz", X=X, y=y)
    np.savez_compressed(ds / "cluster_0_val.npz", X=X[:8], y=y[:8])
    sc_dir = store.partition_dir(ArtifactKind.SCALERS, region, part)
    sc_dir.mkdir(parents=True, exist_ok=True)
    cs = ClusterScaler(cluster_id=0, scaler=StandardScaler())
    cs.fit(rng.normal(size=(50, 4)))
    cs.save_json(sc_dir / "cluster_0.json")
    ft_dir = store.partition_dir(ArtifactKind.FEATURE_TRAJECTORIES, region, part)
    ft_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"cluster_id": 0, "representative_voyage_id": "v0", "n_points_in_feature": 3}]).to_parquet(
        ft_dir / "library.parquet", index=False
    )
    with (ds / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump({"window_length": 5, "stride": 1}, f)
    return store


def test_train_one_cluster_writes_checkpoint_and_registry(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    store = _layout_store(art, "demo", "2020-01-01")
    cfg = {
        "paths": {"artifacts_root": "artifacts"},
        "training": {
            "max_epochs": 2,
            "batch_size": 8,
            "early_stopping_patience": 5,
            "device": "cpu",
            "seed": 0,
        },
        "rstpm": {"hidden_size": 16, "dropout": 0.0},
    }
    train_one_cluster(tmp_path, cfg, store, "demo", "2020-01-01", 0, "rstpm_lstm")
    mb = store.partition_dir(ArtifactKind.MODEL_BUNDLES, "demo", "2020-01-01")
    assert (mb / "cluster_0_rstpm_best.pt").is_file()
    reg_path = store.artifacts_root / ArtifactKind.MODEL_REGISTRY.value / "demo" / "registry.json"
    reg = ModelRegistry.load(reg_path)
    ent = reg.get(0)
    assert ent is not None
    assert ent.window_length == 5
    assert ent.feature_library_row is not None
    assert int(ent.feature_library_row["cluster_id"]) == 0
    assert "datasets_manifest" in (ent.training_config_snapshot or {})


def test_suggest_training_hyperparams_default_batch_128() -> None:
    cfg = {
        "training": {},
        "dataset": {"default_window_length": 10, "default_hidden_size": 55},
        "rstpm": {"hidden_size": 44},
        "sinuosity_priors": {"low_threshold": 1.05, "high_threshold": 1.35, "low_window": 8, "high_window": 16},
    }
    s = suggest_training_hyperparams(1.06, cfg)
    assert s["batch_size"] == DEFAULT_BATCH_SIZE
    assert s["window_length"] >= 2


def test_basic_grid_search_with_stub_train_fn(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    store = _layout_store(art, "demo", "2020-01-01")

    def stub_train(*_a: object, **_k: object) -> TrainResult:
        return TrainResult(0, 0.1, tmp_path / "w.pt", None)

    trials = basic_grid_search(
        tmp_path,
        {"paths": {"artifacts_root": "artifacts"}},
        store,
        "demo",
        "2020-01-01",
        0,
        "rstpm_lstm",
        batch_sizes=[8],
        hidden_sizes=[16],
        train_fn=stub_train,
    )
    assert len(trials) == 1
    assert trials[0].result is not None
    assert trials[0].batch_size == 8

    bad = basic_grid_search(
        tmp_path,
        {"paths": {"artifacts_root": "artifacts"}},
        store,
        "demo",
        "2020-01-01",
        0,
        "rstpm_lstm",
        batch_sizes=[8],
        hidden_sizes=[16],
        window_lengths=[99],
        train_fn=stub_train,
    )
    assert len(bad) == 1
    assert bad[0].error is not None
    assert bad[0].batch_size == -1
