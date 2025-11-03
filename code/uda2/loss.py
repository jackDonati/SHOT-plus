from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["entropy", "Entropy", "CrossEntropyLabelSmooth"]


def entropy(probas: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Compute the per-sample entropy given a probability tensor."""
    probas = probas.clamp_min(eps)
    return -(probas * probas.log()).sum(dim=1)


# Backwards compatibility helper for legacy name used across the repo.
Entropy = entropy


class CrossEntropyLabelSmooth(nn.Module):
    """
    Cross entropy loss with label smoothing regulariser.

    Reference:
        Szegedy et al. Rethinking the Inception Architecture for Computer Vision. CVPR 2016.
    """

    def __init__(
        self,
        num_classes: int,
        epsilon: float = 0.1,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")
        self.num_classes = num_classes
        self.epsilon = float(epsilon)
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError("Unsupported reduction mode.")
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(inputs, dim=1)
        target_probs = F.one_hot(targets, self.num_classes).to(log_probs.dtype)
        target_probs = (1 - self.epsilon) * target_probs + self.epsilon / self.num_classes
        loss = -(target_probs * log_probs).sum(dim=1)
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
