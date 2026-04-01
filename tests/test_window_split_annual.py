"""Annual voyage split vs random fractions."""

from __future__ import annotations

import pandas as pd

from rstpm.domain import constants as C
from rstpm.datasets.window_builder import split_voyage_ids_by_eval_config


def test_annual_split_by_voyage_start_month() -> None:
    cfg = {
        "eval": {
            "train_test_split_strategy": "annual",
            "train_year": 2023,
            "val_year_months": ["2024-01", "2024-02"],
            "test_year_months": ["2024-10"],
        }
    }
    rows = []
    for vid, ym in [
        ("a", "2023-06-15"),
        ("b", "2024-01-10"),
        ("c", "2024-10-05"),
    ]:
        rows.append({C.COL_VOYAGE_ID: vid, C.COL_TIMESTAMP: pd.Timestamp(ym), C.COL_LON: 0.0, C.COL_LAT: 0.0})
    df = pd.DataFrame(rows)
    tr, va, te = split_voyage_ids_by_eval_config(df, ["a", "b", "c"], cfg)
    assert tr == {"a"}
    assert va == {"b"}
    assert te == {"c"}


def test_random_strategy_uses_fractions() -> None:
    cfg = {
        "eval": {"train_test_split_strategy": "random_fractions"},
        "dataset": {"train_fraction": 0.7, "val_fraction": 0.15, "test_fraction": 0.15, "random_seed": 0},
    }
    df = pd.DataFrame(
        {
            C.COL_VOYAGE_ID: ["x"] * 3,
            C.COL_TIMESTAMP: pd.date_range("2023-01-01", periods=3, freq="h"),
            C.COL_LON: [0.0, 1.0, 2.0],
            C.COL_LAT: [0.0, 1.0, 2.0],
        }
    )
    tr, va, te = split_voyage_ids_by_eval_config(df, ["x"], cfg)
    assert tr | va | te == {"x"}
