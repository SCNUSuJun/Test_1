"""Logging setup aligned with configs/base.yaml."""

from __future__ import annotations

import logging
import sys
from typing import Any, Mapping


def setup_logging(level: str | int = "INFO") -> None:
    """Configure root logger once (idempotent-friendly): stream to stderr."""
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stderr,
    )


def logging_level_from_config(cfg: Mapping[str, Any]) -> str:
    """Return logging level string from merged project config."""
    try:
        return str(cfg["logging"]["level"])
    except (KeyError, TypeError):
        return "INFO"
