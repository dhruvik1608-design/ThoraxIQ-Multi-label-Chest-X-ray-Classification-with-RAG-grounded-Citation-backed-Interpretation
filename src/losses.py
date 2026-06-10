"""Loss functions for imbalanced multi-label classification.

ChestX-ray14 is severely imbalanced (e.g. 'Hernia' is rare). Two remedies:
  * class-weighted BCE -- up-weight positive examples per class via pos_weight.
  * focal loss        -- down-weight easy negatives so the model focuses on the
                         hard, informative examples.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


class FocalLoss(nn.Module):
    """Multi-label focal loss operating on raw logits.

    FL = -alpha_t * (1 - p_t)^gamma * log(p_t), summed over the 14 labels.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = (1 - p_t).pow(self.gamma) * bce
        if self.alpha >= 0:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            loss = alpha_t * loss
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(cfg, pos_weight: Optional[torch.Tensor] = None) -> nn.Module:
    """Build the training criterion from config.

    ``pos_weight`` (already on the target device) is used only for BCE.
    """
    loss_type = cfg.loss.type.lower()
    if loss_type == "bce":
        weight = pos_weight if cfg.loss.use_pos_weight else None
        return nn.BCEWithLogitsLoss(pos_weight=weight)
    if loss_type == "focal":
        return FocalLoss(gamma=cfg.loss.focal_gamma, alpha=cfg.loss.focal_alpha)
    raise ValueError(f"Unknown loss.type '{cfg.loss.type}' (use 'bce' or 'focal').")
