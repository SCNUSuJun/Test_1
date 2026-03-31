"""Rolling predictor recursion depth."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from rstpm.datasets.scalers import ClusterScaler
from rstpm.inference.predictor import RollingPredictor
from rstpm.models.rstpm_lstm import RstpmLstm


def test_recursive_horizon_length() -> None:
    model = RstpmLstm(hidden_size=16, dropout=0.0)
    scaler = ClusterScaler(cluster_id=0, scaler=StandardScaler())
    scaler.fit(np.random.randn(30, 4))
    pred = RollingPredictor(model, scaler, window_length=4, device=torch.device("cpu"))
    wn = np.random.randn(4, 4).astype(np.float64)
    out = pred.predict_recursive_normalized(wn, horizon=5)
    assert out.shape == (5, 4)
