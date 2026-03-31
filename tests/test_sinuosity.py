"""Sinuosity and priors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.features.sinuosity import river_sinuosity, suggest_window_and_hidden


def test_sinuosity_straight_line_about_one() -> None:
    ts = pd.date_range("2020-01-01", periods=5, freq="min", tz="UTC").tz_localize(None)
    df = pd.DataFrame(
        {
            C.COL_TIMESTAMP: ts,
            C.COL_LON: np.linspace(114.0, 114.1, 5),
            C.COL_LAT: [30.0] * 5,
        }
    )
    c = river_sinuosity(df)
    assert 0.99 < c < 1.15


def test_sinuosity_bent_greater_than_one() -> None:
    ts = pd.date_range("2020-01-01", periods=5, freq="min", tz="UTC").tz_localize(None)
    # Open polyline: chord shorter than path (not a closed loop)
    df = pd.DataFrame(
        {
            C.COL_TIMESTAMP: ts,
            C.COL_LON: [114.0, 114.05, 114.1, 114.08, 114.12],
            C.COL_LAT: [30.0, 30.02, 30.0, 30.03, 30.05],
        }
    )
    c = river_sinuosity(df)
    assert c > 1.0


def test_suggest_window_returns_ints() -> None:
    cfg = {
        "sinuosity_priors": {
            "low_threshold": 1.0,
            "high_threshold": 2.0,
            "low_window": 16,
            "high_window": 8,
            "low_hidden": 32,
            "high_hidden": 64,
        },
        "dataset": {"default_window_length": 10, "default_hidden_size": 50},
    }
    low = suggest_window_and_hidden(1.0, cfg)
    high = suggest_window_and_hidden(2.0, cfg)
    assert low["window_length"] >= high["window_length"]
    assert high["hidden_size"] >= low["hidden_size"]
