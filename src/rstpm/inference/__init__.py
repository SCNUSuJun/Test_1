"""Online buffer, cluster matching, rolling prediction, service entrypoints."""

from __future__ import annotations

from typing import Any

__all__ = ["OnlineBuffer", "RollingPredictor"]


def __getattr__(name: str) -> Any:
    if name == "OnlineBuffer":
        from rstpm.inference.online_buffer import OnlineBuffer

        return OnlineBuffer
    if name == "RollingPredictor":
        from rstpm.inference.predictor import RollingPredictor

        return RollingPredictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
