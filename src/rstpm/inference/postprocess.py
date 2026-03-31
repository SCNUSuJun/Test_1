"""Inverse normalization and future timestamp construction."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from rstpm.datasets.scalers import ClusterScaler


def inverse_state(
    scaler: ClusterScaler,
    state_norm: npt.NDArray[np.floating[Any]],
) -> npt.NDArray[np.float64]:
    """``(4,)`` or ``(N,4)`` normalized -> raw canonical space."""
    arr = np.asarray(state_norm, dtype=np.float64)
    if arr.ndim == 1:
        return scaler.inverse_transform(arr.reshape(1, -1)).reshape(-1)
    return scaler.inverse_transform(arr)


def future_timestamps(
    last_time: pd.Timestamp,
    horizon: int,
    interval_seconds: float,
) -> list[pd.Timestamp]:
    """Exclusive future grid: last_time + k * dt for k=1..horizon."""
    dt = timedelta(seconds=float(interval_seconds))
    out: list[pd.Timestamp] = []
    t = pd.Timestamp(last_time)
    for k in range(1, horizon + 1):
        out.append(t + k * dt)
    return out


def resample_interval_seconds(cfg: dict[str, Any]) -> float:
    """Read preprocess resample interval."""
    return float((cfg.get("resample") or {}).get("interval_seconds", 60))
