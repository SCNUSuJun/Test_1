"""Training losses for multi-output ship state."""

from __future__ import annotations

import torch
import torch.nn as nn


def multi_output_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Mean squared error averaged over batch and the 4 canonical outputs.

    ``pred`` and ``target`` shape ``(batch, 4)``.
    """
    return nn.functional.mse_loss(pred, target)
