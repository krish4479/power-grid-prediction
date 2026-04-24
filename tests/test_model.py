"""Shape / behaviour tests for the stacked-LSTM detector."""

from __future__ import annotations

import pytest
import torch

from src.model import StackedLSTMAnomalyDetector


def test_forward_output_shape() -> None:
    """Forward pass on (B, T, F) should return a (B,) logit tensor."""
    model = StackedLSTMAnomalyDetector(n_features=5)
    x = torch.randn(8, 24, 5)
    logits = model(x)
    assert tuple(logits.shape) == (8,)


def test_rejects_non_3d_input() -> None:
    """The model should raise ValueError for non-3D inputs."""
    model = StackedLSTMAnomalyDetector(n_features=3)
    with pytest.raises(ValueError):
        model(torch.randn(10, 3))


def test_predict_proba_in_unit_interval() -> None:
    """predict_proba must return values in [0, 1]."""
    model = StackedLSTMAnomalyDetector(n_features=4)
    x = torch.randn(16, 12, 4)
    probs = model.predict_proba(x)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_parameter_count_is_reasonable() -> None:
    """Model should have a sane parameter count (sanity, not strict)."""
    model = StackedLSTMAnomalyDetector(n_features=10)
    total, trainable = model.num_parameters()
    assert trainable == total
    assert 10_000 < trainable < 1_000_000


def test_gradients_flow() -> None:
    """Loss.backward() must produce non-None grads on every parameter."""
    model = StackedLSTMAnomalyDetector(n_features=3)
    x = torch.randn(4, 8, 3, requires_grad=False)
    y = torch.zeros(4)
    logits = model(x)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} has no gradient"


def test_attention_produces_valid_weights() -> None:
    """With use_attention=True, last_attention should be a valid softmax."""
    model = StackedLSTMAnomalyDetector(n_features=4, use_attention=True)
    x = torch.randn(3, 10, 4)
    _ = model(x)
    assert model.last_attention is not None
    # Shape (B, T) and each row sums to ~1.
    assert tuple(model.last_attention.shape) == (3, 10)
    sums = model.last_attention.sum(dim=-1)
    assert torch.allclose(sums, torch.ones(3), atol=1e-5)


def test_attention_off_leaves_last_attention_none() -> None:
    """Without attention, last_attention should stay None after forward."""
    model = StackedLSTMAnomalyDetector(n_features=4, use_attention=False)
    _ = model(torch.randn(2, 6, 4))
    assert model.last_attention is None


def test_building_embedding_accepts_ids_and_shapes_correctly() -> None:
    """With num_buildings > 0 the model should accept building_ids."""
    model = StackedLSTMAnomalyDetector(n_features=4, num_buildings=10)
    x = torch.randn(5, 8, 4)
    bids = torch.tensor([1, 2, 3, 4, 5])
    logits = model(x, bids)
    assert tuple(logits.shape) == (5,)


def test_building_embedding_handles_oov_ids() -> None:
    """Out-of-vocabulary building ids should be clamped to UNK (0), not crash."""
    model = StackedLSTMAnomalyDetector(n_features=3, num_buildings=5)
    x = torch.randn(3, 6, 3)
    # IDs outside [0, 5] — model should clamp.
    bids = torch.tensor([0, 99, -7])
    logits = model(x, bids)
    assert torch.isfinite(logits).all()


def test_building_embedding_off_ignores_ids() -> None:
    """With num_buildings=0 the model should ignore building_ids silently."""
    model = StackedLSTMAnomalyDetector(n_features=4, num_buildings=0)
    x = torch.randn(2, 6, 4)
    # Passing ids should not crash, even though they're unused.
    logits = model(x, torch.tensor([1, 2]))
    assert tuple(logits.shape) == (2,)


def test_bidirectional_variant_runs_end_to_end() -> None:
    """Bidirectional LSTMs must produce the same output shape."""
    model = StackedLSTMAnomalyDetector(
        n_features=5, num_buildings=4, bidirectional=True,
    )
    x = torch.randn(3, 10, 5)
    bids = torch.tensor([0, 1, 2])
    logits = model(x, bids)
    assert tuple(logits.shape) == (3,)
    # Bidirectional should have more params than the uni-directional variant.
    total, _ = model.num_parameters()
    uni = StackedLSTMAnomalyDetector(
        n_features=5, num_buildings=4, bidirectional=False,
    )
    assert total > uni.num_parameters()[0]
