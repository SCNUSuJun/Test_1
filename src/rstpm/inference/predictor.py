"""Single-step and recursive rolling multi-step prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

from rstpm.datasets.scalers import ClusterScaler
from rstpm.training.trainer import build_model


def load_checkpoint_model(path: Path, device: torch.device, cfg: dict[str, Any]) -> tuple[nn.Module, dict[str, Any]]:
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


class RollingPredictor:
    """Wraps loaded bundle for one cluster."""

    def __init__(
        self,
        model: nn.Module,
        scaler: ClusterScaler,
        window_length: int,
        device: torch.device,
    ) -> None:
        self.model = model
        self.scaler = scaler
        self.window_length = int(window_length)
        self.device = device

    @classmethod
    def from_checkpoint(
        cls,
        project_root: Path,
        cfg: dict[str, Any],
        weights_path: str,
        scaler_path: str,
        window_length: int,
        device: torch.device | None = None,
    ) -> RollingPredictor:
        from rstpm.models.model_registry import resolve_artifact_path

        device = device or torch.device("cpu")
        ckpt = resolve_artifact_path(project_root, weights_path)
        scp = resolve_artifact_path(project_root, scaler_path)
        model, payload = load_checkpoint_model(ckpt, device, cfg)
        wl = int(payload.get("window_length", window_length))
        scaler = ClusterScaler.load_json(scp)
        return cls(model, scaler, wl, device)

    def predict_one_step_normalized(self, window_norm: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.float64]:
        """``window_norm`` shape ``(T, 4)`` -> next state ``(4,)`` normalized."""
        if window_norm.shape[0] != self.window_length:
            raise ValueError(f"expected window_length {self.window_length}, got {window_norm.shape[0]}")
        x = torch.from_numpy(window_norm).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            y = self.model(x)
        return y.squeeze(0).cpu().numpy().astype(np.float64)

    def predict_recursive_normalized(
        self,
        window_norm: npt.NDArray[np.floating[Any]],
        horizon: int,
    ) -> npt.NDArray[np.float64]:
        """
        Roll forward ``horizon`` steps; each step feeds predicted state back into the window.

        Returns array ``(horizon, 4)`` in normalized space.
        """
        cur = np.asarray(window_norm, dtype=np.float64).copy()
        out = np.zeros((horizon, 4), dtype=np.float64)
        for h in range(horizon):
            step = self.predict_one_step_normalized(cur)
            out[h] = step
            cur = np.vstack([cur[1:], step.reshape(1, -1)])
        return out

    def window_raw_to_norm(self, window_raw: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.float64]:
        return self.scaler.transform(window_raw.reshape(-1, 4)).reshape(window_raw.shape[0], 4)
