"""Incremental retraining skeleton (explicitly incomplete — no silent fake-complete)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class RetrainPlan:
    """Inputs required for a future incremental retrain round."""

    project_root: Path
    region_id: str
    day: date
    cfg: dict[str, Any]


def plan_incremental_retrain(
    project_root: Path,
    cfg: dict[str, Any],
    region_id: str,
    day: date,
) -> RetrainPlan:
    """
    Record intent and configuration for incremental retrain.

    Full implementation (new voyages -> optional re-cluster subset -> finetune) is **deferred**.
    """
    logger.info(
        "incremental retrain planned for region=%s day=%s (skeleton only)",
        region_id,
        day.isoformat(),
    )
    return RetrainPlan(project_root=project_root, region_id=region_id, day=day, cfg=cfg)


def run_incremental_retrain(_plan: RetrainPlan) -> None:
    """
    Placeholder entry: raises ``NotImplementedError`` until retrain policy is specified.

    Do not replace with silent no-op.
    """
    raise NotImplementedError(
        "Incremental retrain is not implemented: define data selection, re-cluster scope, "
        "and finetune vs cold-start policy before enabling."
    )
