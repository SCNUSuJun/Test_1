"""RSTPM LSTM, GRU baseline, and model registry."""

from __future__ import annotations

from typing import Any

__all__ = ["RstpmLstm", "GruBaseline", "ModelRegistry", "RegistryEntry"]


def __getattr__(name: str) -> Any:
    if name == "RstpmLstm":
        from rstpm.models.rstpm_lstm import RstpmLstm

        return RstpmLstm
    if name == "GruBaseline":
        from rstpm.models.gru_baseline import GruBaseline

        return GruBaseline
    if name == "ModelRegistry":
        from rstpm.models.model_registry import ModelRegistry

        return ModelRegistry
    if name == "RegistryEntry":
        from rstpm.models.model_registry import RegistryEntry

        return RegistryEntry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
