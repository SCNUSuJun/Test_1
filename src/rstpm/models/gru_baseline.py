"""GRU baseline for paper-style comparison (same IO as RSTPM LSTM)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class GruBaseline(nn.Module):
    """``(batch, T, 4) -> (batch, 4)`` next state."""

    def __init__(
        self,
        input_dim: int = 4,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if input_dim != 4:
            raise ValueError("canonical input_dim must be 4 (LON,LAT,SOG,COG)")
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(float(dropout))
        self.fc = nn.Linear(hidden_size, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(x)
        last = h_n[-1]
        z = self.dropout(last)
        return self.fc(z)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> GruBaseline:
        block = cfg.get("gru") or cfg.get("model", {}).get("gru") or {}
        return cls(
            input_dim=int(block.get("input_dim", 4)),
            hidden_size=int(block.get("hidden_size", 64)),
            num_layers=int(block.get("num_layers", 1)),
            dropout=float(block.get("dropout", 0.2)),
        )
