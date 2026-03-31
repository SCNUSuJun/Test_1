"""RSTPM LSTM and GRU baseline shapes."""

from __future__ import annotations

import torch

from rstpm.models.gru_baseline import GruBaseline
from rstpm.models.rstpm_lstm import RstpmLstm


def test_rstpm_lstm_forward_shape() -> None:
    m = RstpmLstm(hidden_size=32, dropout=0.0)
    x = torch.randn(5, 10, 4)
    y = m(x)
    assert y.shape == (5, 4)


def test_gru_baseline_forward_shape() -> None:
    m = GruBaseline(hidden_size=32, dropout=0.0)
    x = torch.randn(3, 8, 4)
    y = m(x)
    assert y.shape == (3, 4)


def test_input_dim_must_be_four() -> None:
    try:
        RstpmLstm(input_dim=3)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
