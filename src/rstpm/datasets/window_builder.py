"""Sliding windows per voyage; train/val/test split by voyage_id only."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import numpy.typing as npt
import pandas as pd

from rstpm.domain import constants as C


def split_voyage_ids(
    voyage_ids: list[Any],
    fractions: Mapping[str, float],
    random_seed: int,
) -> tuple[set[Any], set[Any], set[Any]]:
    """
    Split unique ``voyage_id`` into train/val/test sets (disjoint).

    Fractions ``train_fraction``, ``val_fraction``, ``test_fraction`` should sum to ~1.
    """
    rng = np.random.default_rng(random_seed)
    ids = list(dict.fromkeys(voyage_ids))
    rng.shuffle(ids)
    n = len(ids)
    if n == 0:
        return set(), set(), set()
    if n == 1:
        return {ids[0]}, set(), set()
    if n == 2:
        return {ids[0]}, {ids[1]}, set()
    ft = float(fractions.get("train_fraction", 0.7))
    fv = float(fractions.get("val_fraction", 0.15))
    fte = float(fractions.get("test_fraction", 0.15))
    s = ft + fv + fte
    if s <= 0:
        ft, fv, fte = 0.7, 0.15, 0.15
        s = 1.0
    ft, fv, fte = ft / s, fv / s, fte / s
    n_tr = max(1, int(round(n * ft)))
    n_va = max(0, int(round(n * fv)))
    n_te = max(0, n - n_tr - n_va)
    if n_tr + n_va + n_te > n:
        n_te = n - n_tr - n_va
    if n_te < 0:
        n_te = 0
        n_va = max(0, n - n_tr)
    train_ids = set(ids[:n_tr])
    val_ids = set(ids[n_tr : n_tr + n_va])
    test_ids = set(ids[n_tr + n_va :])
    return train_ids, val_ids, test_ids


def sliding_windows_for_voyage(
    traj: pd.DataFrame,
    window_length: int,
    stride: int,
    feature_cols: tuple[str, ...] = C.CANONICAL_STATE_COLUMNS,
) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]:
    """
    Build (X, y) for one voyage: X (n_win, window_len, F), y (n_win, F) next state.

    Windows never cross voyage boundaries.
    """
    g = traj.sort_values(C.COL_TIMESTAMP)
    arr = g[list(feature_cols)].to_numpy(dtype=np.float64)
    T = len(arr)
    if T < window_length + 1:
        return np.zeros((0, window_length, len(feature_cols))), np.zeros((0, len(feature_cols)))
    xs: list[npt.NDArray[np.floating[Any]]] = []
    ys: list[npt.NDArray[np.floating[Any]]] = []
    for start in range(0, T - window_length, max(stride, 1)):
        end = start + window_length
        if end >= T:
            break
        xs.append(arr[start:end])
        ys.append(arr[end])
    if not xs:
        return np.zeros((0, window_length, len(feature_cols))), np.zeros((0, len(feature_cols)))
    X = np.stack(xs, axis=0)
    y = np.stack(ys, axis=0)
    return X, y


def build_windows_for_cluster_voyages(
    df: pd.DataFrame,
    voyage_ids: list[Any],
    window_length: int,
    stride: int,
) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]:
    """Concatenate windows from multiple voyages."""
    X, y, _ = build_windows_for_cluster_voyages_with_meta(
        df, voyage_ids, window_length, stride
    )
    return X, y


def build_windows_for_cluster_voyages_with_meta(
    df: pd.DataFrame,
    voyage_ids: list[Any],
    window_length: int,
    stride: int,
    feature_cols: tuple[str, ...] = C.CANONICAL_STATE_COLUMNS,
) -> tuple[
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.floating[Any]],
    list[dict[str, Any]],
]:
    """
    Same as ``build_windows_for_cluster_voyages`` plus per-row metadata.

    ``t_start_idx`` / ``t_end_idx`` are row indices into the **sorted** single-voyage
    table (half-open window ``[t_start_idx, t_end_idx)``); the prediction row is
    ``t_end_idx`` in that table.
    """
    Xs: list[npt.NDArray[np.floating[Any]]] = []
    Ys: list[npt.NDArray[np.floating[Any]]] = []
    meta: list[dict[str, Any]] = []
    st = max(stride, 1)
    zf = len(feature_cols)
    for v in voyage_ids:
        sub = df[df[C.COL_VOYAGE_ID] == v]
        g = sub.sort_values(C.COL_TIMESTAMP)
        arr = g[list(feature_cols)].to_numpy(dtype=np.float64)
        T = len(arr)
        if T < window_length + 1:
            continue
        for start in range(0, T - window_length, st):
            end = start + window_length
            if end >= T:
                break
            Xs.append(arr[start:end])
            Ys.append(arr[end])
            meta.append(
                {
                    "voyage_id": v,
                    "t_start_idx": int(start),
                    "t_end_idx": int(end),
                }
            )
    if not Xs:
        return (
            np.zeros((0, window_length, zf)),
            np.zeros((0, zf)),
            [],
        )
    return np.stack(Xs, axis=0), np.stack(Ys, axis=0), meta
