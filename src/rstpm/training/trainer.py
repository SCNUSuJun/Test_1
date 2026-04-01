"""Train one or many clusters; save best checkpoints and update registry."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from rstpm.datasets.scalers import ClusterScaler
from rstpm.domain import constants as C
from rstpm.domain.enums import ArtifactKind
from rstpm.io.artifact_store import ArtifactStore
from rstpm.models.gru_baseline import GruBaseline
from rstpm.models.model_registry import ModelRegistry, RegistryEntry
from rstpm.models.rstpm_lstm import RstpmLstm
from rstpm.training.losses import multi_output_mse

logger = logging.getLogger(__name__)

ModelType = Literal["rstpm_lstm", "gru"]


def _training_block(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("training") or {})


def build_model(model_type: ModelType, hidden_size: int, cfg: dict[str, Any]) -> nn.Module:
    """Instantiate RSTPM LSTM or GRU with shared hyperparameters."""
    mcfg = dict(cfg.get("model") or {})
    if model_type == "rstpm_lstm":
        rcfg = {**mcfg, **dict(cfg.get("rstpm") or {})}
        rcfg["hidden_size"] = hidden_size
        return RstpmLstm(
            input_dim=int(rcfg.get("input_dim", 4)),
            hidden_size=int(rcfg["hidden_size"]),
            num_layers=int(rcfg.get("num_layers", 1)),
            dropout=float(rcfg.get("dropout", 0.2)),
        )
    rcfg = {**mcfg, **dict(cfg.get("gru") or {})}
    rcfg["hidden_size"] = hidden_size
    return GruBaseline(
        input_dim=int(rcfg.get("input_dim", 4)),
        hidden_size=int(rcfg["hidden_size"]),
        num_layers=int(rcfg.get("num_layers", 1)),
        dropout=float(rcfg.get("dropout", 0.2)),
    )


def load_npz_xy(path: Path) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(path)
    return z["X"], z["y"]


def _json_safe_feature_library_row(
    store: ArtifactStore,
    region_id: str,
    partition: str,
    cluster_id: int,
) -> dict[str, Any] | None:
    """First ``library.parquet`` row for ``cluster_id`` (JSON-serializable)."""
    path = store.parquet_path(
        ArtifactKind.FEATURE_TRAJECTORIES, region_id, partition, "library.parquet"
    )
    if not path.is_file():
        path = store.region_level_path(ArtifactKind.FEATURE_TRAJECTORIES, region_id, "library.parquet")
    if not path.is_file():
        return None
    lib = pd.read_parquet(path)
    if "cluster_id" not in lib.columns or lib.empty:
        return None
    sub = lib[lib["cluster_id"] == int(cluster_id)]
    if sub.empty:
        return None
    row = sub.iloc[0]
    out: dict[str, Any] = {}
    for k in row.index:
        v = row.at[k]
        if pd.isna(v):
            out[str(k)] = None
        elif isinstance(v, (np.integer, np.floating)):
            out[str(k)] = v.item()
        else:
            out[str(k)] = v
    return out


def _datasets_manifest_dict(store: ArtifactStore, region_id: str, partition: str) -> dict[str, Any]:
    p = store.partition_dir(ArtifactKind.DATASETS, region_id, partition) / "manifest.json"
    if not p.is_file():
        return {}
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


@dataclass
class TrainResult:
    cluster_id: int
    best_val_loss: float
    best_weights_path: Path
    last_weights_path: Path | None


def train_one_cluster(
    project_root: Path,
    cfg: dict[str, Any],
    store: ArtifactStore,
    region_id: str,
    partition: str,
    cluster_id: int,
    model_type: ModelType,
    hidden_size: int | None = None,
    batch_size: int | None = None,
    registry_filename: str = "registry.json",
) -> TrainResult:
    """
    Train a single cluster from ``cluster_{id}_{train,val}.npz`` under datasets partition.

    Writes ``cluster_{id}_{model}_best.pt`` (+ optional last) under ``model_bundles`` and
    updates ``registry.json``.
    """
    tcfg = _training_block(cfg)
    if hidden_size is None:
        hidden_size = int((cfg.get("rstpm") if model_type == "rstpm_lstm" else cfg.get("gru") or {}).get("hidden_size") or cfg.get("model", {}).get("hidden_size", 64))
    if batch_size is None:
        batch_size = int(tcfg.get("batch_size", 128))
    device_s = str(tcfg.get("device", "cpu"))
    device = torch.device(device_s)
    lr = float(tcfg.get("learning_rate", 1e-3))
    wd = float(tcfg.get("weight_decay", 0.0))
    max_epochs = int(tcfg.get("max_epochs", 50))
    patience = int(tcfg.get("early_stopping_patience", 8))
    seed = int(tcfg.get("seed", 42))
    save_last = bool(tcfg.get("save_last", True))

    torch.manual_seed(seed)
    np.random.seed(seed)

    ds_dir = store.partition_dir(ArtifactKind.DATASETS, region_id, partition)
    train_p = ds_dir / f"cluster_{cluster_id}_train.npz"
    val_p = ds_dir / f"cluster_{cluster_id}_val.npz"
    if not train_p.is_file():
        raise FileNotFoundError(f"missing training npz: {train_p}")
    Xtr, ytr = load_npz_xy(train_p)
    Xva, yva = load_npz_xy(val_p) if val_p.is_file() else (np.zeros((0, Xtr.shape[1], Xtr.shape[2])), np.zeros((0, ytr.shape[1])))
    if len(Xtr) == 0:
        raise ValueError(f"empty training set for cluster {cluster_id}")

    window_length = int(Xtr.shape[1])
    input_dim = int(Xtr.shape[2])
    if window_length < 1:
        raise ValueError("window_length must be >= 1")
    if input_dim != len(C.CANONICAL_STATE_COLUMNS):
        raise ValueError(f"expected {len(C.CANONICAL_STATE_COLUMNS)} features, got {input_dim}")

    model = build_model(model_type, hidden_size, cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    tr_ds = TensorDataset(
        torch.from_numpy(Xtr).float(),
        torch.from_numpy(ytr).float(),
    )
    tr_loader = DataLoader(
        tr_ds,
        batch_size=min(batch_size, len(tr_ds)),
        shuffle=True,
        num_workers=int(tcfg.get("num_workers", 0)),
    )
    if len(Xva) > 0:
        va_ds = TensorDataset(
            torch.from_numpy(Xva).float(),
            torch.from_numpy(yva).float(),
        )
        va_loader = DataLoader(
            va_ds,
            batch_size=min(batch_size, len(va_ds)),
            shuffle=False,
            num_workers=int(tcfg.get("num_workers", 0)),
        )
    else:
        va_loader = None

    best_val = float("inf")
    best_state: dict[str, Any] | None = None
    stale = 0
    last_state: dict[str, Any] | None = None

    epoch = -1
    for epoch in range(max_epochs):
        model.train()
        tr_loss = 0.0
        n_tr = 0
        for xb, yb in tr_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = multi_output_mse(pred, yb)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(xb)
            n_tr += len(xb)
        tr_loss /= max(n_tr, 1)

        if va_loader is not None:
            model.eval()
            va_loss = 0.0
            n_va = 0
            with torch.no_grad():
                for xb, yb in va_loader:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    pred = model(xb)
                    loss = multi_output_mse(pred, yb)
                    va_loss += float(loss.item()) * len(xb)
                    n_va += len(xb)
            va_loss /= max(n_va, 1)
            metric = va_loss
        else:
            metric = tr_loss

        logger.info("cluster %s epoch %s train_loss=%.6f val_metric=%.6f", cluster_id, epoch, tr_loss, metric)

        if metric < best_val:
            best_val = metric
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        last_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if stale >= patience:
            logger.info("early stopping cluster %s at epoch %s", cluster_id, epoch)
            break

    if best_state is None:
        best_state = last_state or model.state_dict()

    out_dir = store.partition_dir(ArtifactKind.MODEL_BUNDLES, region_id, partition)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "rstpm" if model_type == "rstpm_lstm" else "gru"
    best_path = out_dir / f"cluster_{cluster_id}_{tag}_best.pt"
    payload: dict[str, Any] = {
        "state_dict": best_state,
        "model_type": model_type,
        "cluster_id": cluster_id,
        "window_length": window_length,
        "hidden_size": hidden_size,
        "input_dim": input_dim,
        "best_val_loss": best_val,
    }
    torch.save(payload, best_path)

    last_path: Path | None = None
    if save_last and last_state is not None:
        last_path = out_dir / f"cluster_{cluster_id}_{tag}_last.pt"
        torch.save({**payload, "state_dict": last_state}, last_path)

    scaler_p = store.partition_dir(ArtifactKind.SCALERS, region_id, partition) / f"cluster_{cluster_id}.json"
    root = project_root.resolve()
    try:
        rel_best = str(best_path.resolve().relative_to(root))
    except ValueError:
        rel_best = str(best_path.resolve())
    try:
        rel_sc = str(scaler_p.resolve().relative_to(root))
    except ValueError:
        rel_sc = str(scaler_p.resolve())

    reg_path = ModelRegistry.default_registry_path(store, region_id, partition, registry_filename)
    reg = ModelRegistry.load(reg_path) if reg_path.is_file() else ModelRegistry({})
    feat_row = _json_safe_feature_library_row(store, region_id, partition, cluster_id)
    ds_man = _datasets_manifest_dict(store, region_id, partition)
    entry = RegistryEntry(
        cluster_id=cluster_id,
        model_type=model_type,
        weights_path=rel_best,
        scaler_path=rel_sc,
        window_length=window_length,
        hidden_size=hidden_size,
        input_dim=input_dim,
        feature_library_row=feat_row,
        training_config_snapshot={
            "training": tcfg,
            "epochs_ran": int(epoch) + 1,
            "datasets_manifest": ds_man,
        },
        best_val_loss=float(best_val),
    )
    reg.upsert(entry)
    reg.save(reg_path)

    manifest = {
        "region_id": region_id,
        "partition": partition,
        "updated_cluster": cluster_id,
        "model_type": model_type,
    }
    store.write_json(manifest, ArtifactKind.MODEL_BUNDLES, region_id, partition, "manifest.json")

    return TrainResult(
        cluster_id=cluster_id,
        best_val_loss=float(best_val),
        best_weights_path=best_path,
        last_weights_path=last_path,
    )


def iter_trainable_cluster_ids(store: ArtifactStore, region_id: str, partition: str) -> list[int]:
    """List cluster ids that have a train npz on disk."""
    ds_dir = store.partition_dir(ArtifactKind.DATASETS, region_id, partition)
    if not ds_dir.is_dir():
        return []
    ids: list[int] = []
    for p in ds_dir.glob("cluster_*_train.npz"):
        try:
            part = p.stem.replace("cluster_", "").replace("_train", "")
            ids.append(int(part))
        except ValueError:
            continue
    return sorted(set(ids))


def train_all_clusters(
    project_root: Path,
    cfg: dict[str, Any],
    store: ArtifactStore,
    region_id: str,
    partition: str,
    model_type: ModelType,
    cluster_ids: list[int] | None = None,
    registry_filename: str = "registry.json",
) -> list[TrainResult]:
    """Train every cluster (or a subset) sequentially."""
    cids = cluster_ids if cluster_ids is not None else iter_trainable_cluster_ids(store, region_id, partition)
    results: list[TrainResult] = []
    for cid in cids:
        try:
            r = train_one_cluster(
                project_root,
                cfg,
                store,
                region_id,
                partition,
                cid,
                model_type=model_type,
                registry_filename=registry_filename,
            )
            results.append(r)
        except (FileNotFoundError, ValueError) as e:
            logger.warning("skip cluster %s: %s", cid, e)
    return results
