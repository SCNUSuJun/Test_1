"""Canonical RSTPM: Input -> LSTM -> Dropout -> Dense -> next state (LON,LAT,SOG,COG)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class RstpmLstm(nn.Module):
    """
    Paper-faithful stacked structure on canonical 4-D state sequences.

    Expects input shape ``(batch, seq_len, 4)`` with features
    ``(LON, LAT, SOG, COG)`` in the same order as ``CANONICAL_STATE_COLUMNS``.
    """

    def __init__(
        self,
        input_dim: int = 4,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if input_dim != 4:
            raise ValueError("RSTPM canonical input_dim must be 4 (LON,LAT,SOG,COG)")
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(float(dropout))
        self.fc = nn.Linear(hidden_size, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return next-state prediction ``(batch, 4)`` from past window ``x``."""
        # x: (B, T, 4)
        _, (h_n, _) = self.lstm(x)
        last = h_n[-1]
        z = self.dropout(last)
        return self.fc(z)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> RstpmLstm:
        """Build from ``training.rstpm`` or top-level ``rstpm`` subsection."""
        block = cfg.get("rstpm") or cfg.get("model", {}).get("rstpm") or {}
        return cls(
            input_dim=int(block.get("input_dim", 4)),
            hidden_size=int(block.get("hidden_size", 64)),
            num_layers=int(block.get("num_layers", 1)),
            dropout=float(block.get("dropout", 0.2)),
        )
