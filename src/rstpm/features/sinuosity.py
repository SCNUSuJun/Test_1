"""River sinuosity C = L / L' and priors for window length / hidden size."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from rstpm.domain import constants as C
from rstpm.trajectory.geometry import haversine_meters


def path_length_meters(df: pd.DataFrame) -> float:
    """Sum of great-circle segment lengths along sorted timestamps."""
    if len(df) < 2:
        return 0.0
    g = df.sort_values(C.COL_TIMESTAMP)
    lon = g[C.COL_LON].to_numpy(dtype=float)
    lat = g[C.COL_LAT].to_numpy(dtype=float)
    total = 0.0
    for i in range(1, len(lon)):
        total += haversine_meters(lon[i - 1], lat[i - 1], lon[i], lat[i])
    return total


def chord_length_meters(df: pd.DataFrame) -> float:
    """Straight-line distance from first to last point."""
    if df.empty:
        return 0.0
    g = df.sort_values(C.COL_TIMESTAMP)
    a, b = g.iloc[0], g.iloc[-1]
    return haversine_meters(
        float(a[C.COL_LON]),
        float(a[C.COL_LAT]),
        float(b[C.COL_LON]),
        float(b[C.COL_LAT]),
    )


def river_sinuosity(df: pd.DataFrame) -> float:
    """
    Sinuosity C = L / L' with L path length and L' chord length (meters).

    Returns 1.0 when chord length is ~0.
    """
    Lp = chord_length_meters(df)
    if Lp < 1e-6:
        return 1.0
    L = path_length_meters(df)
    return float(L / Lp)


def suggest_window_and_hidden(
    sinuosity_value: float,
    model_cfg: Mapping[str, Any],
) -> dict[str, int]:
    """
    Map sinuosity to suggested ``window_length`` and ``hidden_size`` (priors only).

    Uses ``model.yaml`` blocks ``sinuosity_priors`` and ``dataset`` defaults.
    """
    sp = model_cfg.get("sinuosity_priors") or {}
    ds = model_cfg.get("dataset") or {}
    low_c = float(sp.get("low_threshold", 1.05))
    high_c = float(sp.get("high_threshold", 1.35))
    low_w = int(sp.get("low_window", ds.get("default_window_length", 8)))
    high_w = int(sp.get("high_window", ds.get("default_window_length", 16)))
    low_h = int(sp.get("low_hidden", 48))
    high_h = int(sp.get("high_hidden", 96))
    def_w = int(ds.get("default_window_length", 12))
    def_h = int(ds.get("default_hidden_size", 64))

    if sinuosity_value <= low_c:
        return {"window_length": low_w, "hidden_size": low_h}
    if sinuosity_value >= high_c:
        return {"window_length": high_w, "hidden_size": high_h}
    # linear blend
    t = (sinuosity_value - low_c) / max(high_c - low_c, 1e-9)
    w = int(round(low_w + t * (high_w - low_w)))
    h = int(round(low_h + t * (high_h - low_h)))
    return {"window_length": max(2, w), "hidden_size": max(8, h)}
