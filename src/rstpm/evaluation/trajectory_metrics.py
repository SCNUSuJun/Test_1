"""Position, speed, and course errors for predicted vs true canonical state."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

from rstpm.trajectory.geometry import haversine_meters


def circular_angle_diff_deg(a: npt.NDArray[np.floating[Any]], b: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.floating[Any]]:
    """Elementwise minimal absolute difference in degrees (handles wrap)."""
    d = np.abs(a - b) % 360.0
    return np.minimum(d, 360.0 - d)


def mean_haversine_error_meters(
    true_xy: npt.NDArray[np.floating[Any]],
    pred_xy: npt.NDArray[np.floating[Any]],
) -> float:
    """
    Mean great-circle error in meters for columns LON,LAT (indices 0,1).

    Shapes ``(n, >=2)``.
    """
    if len(true_xy) == 0:
        return 0.0
    s = 0.0
    for i in range(len(true_xy)):
        s += haversine_meters(
            float(true_xy[i, 0]),
            float(true_xy[i, 1]),
            float(pred_xy[i, 0]),
            float(pred_xy[i, 1]),
        )
    return float(s / len(true_xy))


def mean_abs_sog_error(
    true_state: npt.NDArray[np.floating[Any]],
    pred_state: npt.NDArray[np.floating[Any]],
) -> float:
    """Mean absolute error on SOG (column index 2)."""
    if len(true_state) == 0:
        return 0.0
    return float(np.mean(np.abs(true_state[:, 2] - pred_state[:, 2])))


def mean_cog_error_deg(
    true_state: npt.NDArray[np.floating[Any]],
    pred_state: npt.NDArray[np.floating[Any]],
) -> float:
    """Mean absolute circular error on COG (column index 3), degrees."""
    if len(true_state) == 0:
        return 0.0
    d = circular_angle_diff_deg(true_state[:, 3], pred_state[:, 3])
    return float(np.mean(d))


def summarize_trajectory_errors(
    true_state: npt.NDArray[np.floating[Any]],
    pred_state: npt.NDArray[np.floating[Any]],
) -> dict[str, float]:
    """Bundle metrics for logging / JSON reports."""
    return {
        "mean_position_error_m": mean_haversine_error_meters(true_state, pred_state),
        "mean_sog_abs_error": mean_abs_sog_error(true_state, pred_state),
        "mean_cog_error_deg": mean_cog_error_deg(true_state, pred_state),
        "n_samples": float(len(true_state)),
    }


def rmse_normalized(
    y_true: npt.NDArray[np.floating[Any]],
    y_pred: npt.NDArray[np.floating[Any]],
) -> float:
    """RMSE in normalized (scaled) space, all 4 channels."""
    if len(y_true) == 0:
        return 0.0
    return float(math.sqrt(np.mean((y_true - y_pred) ** 2)))
