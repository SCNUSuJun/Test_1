"""Tabular index of constructed samples (cluster, voyage, split, window position)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def build_window_index_table(
    records: list[dict[str, Any]],
) -> pd.DataFrame:
    """
    Each record should include: cluster_id, voyage_id, split, window_index, t_start_idx, t_end_idx.
    """
    if not records:
        return pd.DataFrame(
            columns=[
                "cluster_id",
                "voyage_id",
                "split",
                "window_index",
                "t_start_idx",
                "t_end_idx",
            ]
        )
    return pd.DataFrame(records)


def reindex_windows_sequential(df: pd.DataFrame) -> pd.DataFrame:
    """Assign ``sample_id`` 0..n-1 within each (cluster_id, split) group."""
    if df.empty:
        df = df.copy()
        df["sample_id"] = []
        return df
    out = df.copy()
    out["sample_id"] = 0
    for key, sub in out.groupby(["cluster_id", "split"], sort=False):
        out.loc[sub.index, "sample_id"] = np.arange(len(sub))
    return out
