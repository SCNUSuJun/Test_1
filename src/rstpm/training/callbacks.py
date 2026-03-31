"""Lightweight training hooks (best checkpoint tracking lives mainly in ``trainer``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class MetricLogger:
    """Append epoch metrics for optional downstream reporting."""

    history: list[dict[str, Any]] = field(default_factory=list)

    def log(self, epoch: int, **kwargs: Any) -> None:
        row = {"epoch": epoch, **kwargs}
        self.history.append(row)


Callback = Callable[[int, dict[str, Any]], None]
