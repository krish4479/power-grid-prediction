"""Tests for the FocalLoss option in src/train.py."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from src.train import FocalLoss


def test_focal_loss_is_positive_scalar() -> None:
    """Focal loss must return a single non-negative scalar tensor."""
    loss_fn = FocalLoss(gamma=2.0, alpha=0.25)
    logits = torch.randn(16, requires_grad=True)
    targets = torch.randint(0, 2, (16,)).float()
    loss = loss_fn(logits, targets)
    assert loss.dim() == 0
    assert float(loss.item()) >= 0.0


def test_focal_loss_gamma_zero_approaches_weighted_bce() -> None:
    """With gamma=0 focal reduces to alpha-weighted BCE, so the two must
    agree up to the alpha/(1-alpha) term."""
    loss_fn = FocalLoss(gamma=0.0, alpha=0.5)   # alpha=0.5 = unweighted
    logits = torch.tensor([1.0, -1.0, 2.0, -2.0])
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0])
    focal = loss_fn(logits, targets)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="mean")
    # alpha=0.5 means each example is multiplied by 0.5 — the mean of
    # 0.5*x is 0.5*mean(x).
    assert abs(float(focal.item()) - 0.5 * float(bce.item())) < 1e-5


def test_focal_loss_gradients_flow() -> None:
    """Backprop through focal loss must populate grads on the inputs."""
    loss_fn = FocalLoss(gamma=2.0, alpha=0.25)
    logits = torch.randn(8, requires_grad=True)
    targets = torch.randint(0, 2, (8,)).float()
    loss = loss_fn(logits, targets)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_focal_loss_concentrates_on_hard_examples() -> None:
    """Higher gamma must make confident-correct examples contribute less."""
    # One confidently-correct example, one confidently-wrong example.
    logits = torch.tensor([5.0, -5.0])   # model says "positive", "negative"
    targets = torch.tensor([1.0, 1.0])   # ground truth: both positive
    # With gamma=0 both examples contribute roughly equally in BCE.
    # With gamma=5 the easy case (first) is heavily down-weighted,
    # so total loss should be LOWER than gamma=0 (easy case shrinks
    # far more than the hard case grows).
    l0 = FocalLoss(gamma=0.0, alpha=0.5)(logits, targets).item()
    l5 = FocalLoss(gamma=5.0, alpha=0.5)(logits, targets).item()
    assert l5 < l0
