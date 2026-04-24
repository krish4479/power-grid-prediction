"""Tests for src/evaluate.py — threshold selection + metric math."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluate import _compute_metrics, select_threshold


def test_compute_metrics_perfect_ranker() -> None:
    """A perfectly separated problem should hit all metrics = 1.0."""
    y_true = np.array([0, 0, 1, 1], dtype=int)
    y_prob = np.array([0.1, 0.2, 0.9, 0.95], dtype=float)
    m = _compute_metrics(y_true, y_prob, threshold=0.5)
    assert m.accuracy == 1.0
    assert m.precision == 1.0
    assert m.recall == 1.0
    assert m.f1 == 1.0
    assert m.roc_auc == 1.0


def test_compute_metrics_all_zero_predictions() -> None:
    """Threshold of 1.0 means no positives predicted ⇒ zero precision/recall."""
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8])
    m = _compute_metrics(y_true, y_prob, threshold=1.0)
    assert m.n_predicted_positive == 0
    assert m.recall == 0.0


def test_select_threshold_picks_informative_cut() -> None:
    """The F1-optimal threshold should give F1 >= F1 at the naive 0.5 cut."""
    rng = np.random.default_rng(0)
    n = 500
    y_true = (rng.random(n) < 0.1).astype(int)
    # Probabilities weakly correlated with truth, plus noise.
    y_prob = np.clip(y_true * 0.6 + rng.normal(0.3, 0.2, size=n), 0.0, 1.0)

    best_thr, best_f1, precisions, recalls, thresholds = select_threshold(
        y_true, y_prob
    )
    m_default = _compute_metrics(y_true, y_prob, threshold=0.5)
    m_tuned = _compute_metrics(y_true, y_prob, threshold=best_thr)

    assert len(precisions) > 0
    assert 0.0 < best_thr < 1.0
    assert m_tuned.f1 >= m_default.f1 - 1e-6


def test_select_threshold_empty_input_returns_default() -> None:
    """Empty or single-class input must return the safe 0.5 default."""
    best_thr, best_f1, *_ = select_threshold(
        np.array([], dtype=int), np.array([], dtype=float)
    )
    assert best_thr == 0.5
    assert best_f1 == 0.0
