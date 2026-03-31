"""Evaluation trajectory metrics."""

from __future__ import annotations

import numpy as np

from rstpm.evaluation.trajectory_metrics import circular_angle_diff_deg, summarize_trajectory_errors


def test_circular_cog_wrap() -> None:
    a = np.array([359.0, 10.0])
    b = np.array([1.0, 370.0])
    d = circular_angle_diff_deg(a, b)
    assert d[0] < 3.0
    assert d[1] < 3.0


def test_summarize_errors_zero_on_identical() -> None:
    t = np.array([[114.0, 30.0, 5.0, 90.0]], dtype=np.float64)
    m = summarize_trajectory_errors(t, t)
    assert m["mean_position_error_m"] < 1.0
    assert m["mean_sog_abs_error"] == 0.0
    assert m["mean_cog_error_deg"] == 0.0
