"""Tests for src/train.py helpers."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from src.train import compute_pos_weight


@dataclass
class _StubDS:
    """Minimal dataset stub exposing only positive_count / negative_count."""
    positive_count: int
    negative_count: int


def test_pos_weight_raw_strategy() -> None:
    """raw strategy returns the full neg/pos ratio (no cap)."""
    ds = _StubDS(positive_count=10, negative_count=990)
    w = compute_pos_weight(ds, strategy="raw", cap=10.0)
    assert abs(float(w.item()) - 99.0) < 1e-4


def test_pos_weight_sqrt_strategy() -> None:
    """sqrt strategy applies a square-root compression."""
    ds = _StubDS(positive_count=10, negative_count=990)
    w = compute_pos_weight(ds, strategy="sqrt", cap=100.0)
    assert abs(float(w.item()) - 99.0 ** 0.5) < 1e-4


def test_pos_weight_sqrt_respects_cap() -> None:
    """sqrt with a low cap should clip at the cap."""
    ds = _StubDS(positive_count=1, negative_count=10_000)
    w = compute_pos_weight(ds, strategy="sqrt", cap=5.0)
    assert float(w.item()) == pytest.approx(5.0)


def test_pos_weight_capped_strategy() -> None:
    """capped strategy is just min(ratio, cap)."""
    ds = _StubDS(positive_count=10, negative_count=990)
    w = compute_pos_weight(ds, strategy="capped", cap=7.0)
    assert float(w.item()) == pytest.approx(7.0)


def test_pos_weight_handles_no_positives() -> None:
    """Degenerate (zero positives) must return 1.0 rather than exploding."""
    ds = _StubDS(positive_count=0, negative_count=100)
    w = compute_pos_weight(ds, strategy="sqrt")
    assert float(w.item()) == pytest.approx(1.0)


def test_pos_weight_rejects_unknown_strategy() -> None:
    """Unknown strategy raises ValueError rather than silently defaulting."""
    ds = _StubDS(positive_count=1, negative_count=10)
    with pytest.raises(ValueError):
        compute_pos_weight(ds, strategy="bogus")
