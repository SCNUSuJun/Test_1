"""Compare RSTPM vs GRU metrics on the same test tensors."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

from rstpm.datasets.scalers import ClusterScaler
from rstpm.domain import constants as C
from rstpm.evaluation.trajectory_metrics import summarize_trajectory_errors
from rstpm.models.model_registry import ModelRegistry, RegistryEntry, resolve_artifact_path
from rstpm.training.trainer import build_model

ModelType = Literal["rstpm_lstm", "gru"]


def load_model_from_checkpoint(
    path: Path,
    device: torch.device,
    cfg: dict[str, Any],
) -> tuple[nn.Module, dict[str, Any]]:
    """Load ``nn.Module`` and payload from ``trainer`` checkpoint."""
    try:
        payload = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=device)
    mt = str(payload["model_type"])
    hidden = int(payload["hidden_size"])
    model = build_model(mt, hidden, cfg)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


def predict_tensor(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """One-step predictions for window batch ``X`` (N, T, 4)."""
    outs: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).float().to(device)
            pred = model(xb)
            outs.append(pred.cpu().numpy())
    return np.concatenate(outs, axis=0) if outs else np.zeros((0, 4))


def evaluate_checkpoint_on_npz(
    project_root: Path,
    cfg: dict[str, Any],
    entry: RegistryEntry,
    test_npz: Path,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """
    Load scaler + weights, run one-step prediction on test windows, report physical metrics.

    ``y`` in npz is normalized; metrics are computed after inverse transform to raw space.
    """
    device = device or torch.device("cpu")
    ckpt = resolve_artifact_path(project_root, entry.weights_path)
    scp = resolve_artifact_path(project_root, entry.scaler_path)
    scaler = ClusterScaler.load_json(scp)

    z = np.load(test_npz)
    X, y = z["X"], z["y"]
    if len(X) == 0:
        return {"error": "empty_test", "metrics": {}}

    model, _payload = load_model_from_checkpoint(ckpt, device, cfg)
    y_hat_n = predict_tensor(model, X, device)
    y_true_raw = scaler.inverse_transform(y)
    y_hat_raw = scaler.inverse_transform(y_hat_n)
    metrics = summarize_trajectory_errors(y_true_raw, y_hat_raw)
    return {
        "cluster_id": entry.cluster_id,
        "model_type": entry.model_type,
        "metrics": metrics,
    }


def compare_rstpm_vs_gru(
    project_root: Path,
    cfg: dict[str, Any],
    region_id: str,
    partition: str,
    cluster_id: int,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Load ``registry.json`` and ``registry_gru.json`` for one cluster and compare."""
    from rstpm.domain.enums import ArtifactKind
    from rstpm.io.artifact_store import ArtifactStore
    from rstpm.utils.io_utils import resolve_path

    device = device or torch.device("cpu")
    root = resolve_path(project_root, cfg["paths"]["artifacts_root"])
    store = ArtifactStore(artifacts_root=root)
    ds_dir = store.partition_dir(ArtifactKind.DATASETS, region_id, partition)
    test_npz = ds_dir / f"cluster_{cluster_id}_test.npz"

    mb_dir = store.partition_dir(ArtifactKind.MODEL_BUNDLES, region_id, partition)
    reg_rstpm = mb_dir / "registry.json"
    reg_gru = mb_dir / "registry_gru.json"

    out: dict[str, Any] = {"cluster_id": cluster_id, "rstpm": None, "gru": None}
    if reg_rstpm.is_file():
        r = ModelRegistry.load(reg_rstpm).get(cluster_id)
        if r is not None and test_npz.is_file():
            out["rstpm"] = evaluate_checkpoint_on_npz(project_root, cfg, r, test_npz, device)
    if reg_gru.is_file():
        r = ModelRegistry.load(reg_gru).get(cluster_id)
        if r is not None and test_npz.is_file():
            out["gru"] = evaluate_checkpoint_on_npz(project_root, cfg, r, test_npz, device)
    return out
