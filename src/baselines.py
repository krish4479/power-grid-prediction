"""Baseline models for comparison against the Stacked LSTM.

Having shallow baselines is how you know the deep model is earning its
complexity. If an IsolationForest or LogisticRegression on flat 24-hour
features reaches the same F1 as the LSTM, the LSTM doesn't deserve its
four-hour training time.

Usage::

    python -m src.baselines

Produces [outputs/baselines.txt](../outputs/baselines.txt) with metrics
side by side.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import Dataset

from .config import CFG
from .data_loader import load_and_merge
from .preprocessing import prepare_datasets


# ---------------------------------------------------------------------------
# Flattening — LSTM windows → tabular rows
# ---------------------------------------------------------------------------
def _flatten_dataset(ds: Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Collapse (N, T, F) sliding-window tensors to (N, T*F) tabular rows.

    Args:
        ds: A :class:`SlidingWindowDataset`.

    Returns:
        Tuple ``(X, y)`` where ``X.shape == (N, T*F)`` and ``y.shape == (N,)``.
    """
    if len(ds) == 0:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64)
    feats = ds._features       # (N, T, F)   (fine — both in-project use)
    labels = ds._labels        # (N,)
    X = feats.reshape(feats.shape[0], -1).astype(np.float32)
    return X, labels.astype(np.int64)


# ---------------------------------------------------------------------------
# Metric helper
# ---------------------------------------------------------------------------
@dataclass
class BaselineMetrics:
    """Metrics at a fixed 0.5 threshold, one per model."""

    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float


def _metrics(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> BaselineMetrics:
    """Build a :class:`BaselineMetrics` record from probabilities."""
    y_pred = (y_prob >= 0.5).astype(np.int64)
    try:
        auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    except ValueError:
        auc = float("nan")
    return BaselineMetrics(
        name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=auc,
    )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def fit_logistic(X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    """Fit a balanced L2-regularised logistic regression.

    Args:
        X_train: Flat feature matrix.
        y_train: Training labels.

    Returns:
        Fitted :class:`sklearn.linear_model.LogisticRegression`.
    """
    clf = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    return clf


def fit_isolation_forest(X_train: np.ndarray) -> IsolationForest:
    """Fit an unsupervised IsolationForest.

    Note: IsolationForest is *unsupervised*, so it only ever sees the
    feature matrix. It scores each sample with an anomaly probability
    inferred from tree-depth statistics.

    Args:
        X_train: Training feature matrix.

    Returns:
        Fitted :class:`sklearn.ensemble.IsolationForest`.
    """
    iso = IsolationForest(
        n_estimators=100,
        contamination="auto",
        random_state=CFG.seed,
        n_jobs=-1,
    )
    iso.fit(X_train)
    return iso


def _isoforest_probs(iso: IsolationForest, X: np.ndarray) -> np.ndarray:
    """Convert IsolationForest decision scores to pseudo-probabilities.

    Higher scores from ``decision_function`` mean *more normal*. We flip
    and min-max rescale into [0, 1] so that 1.0 ≈ anomalous.

    Args:
        iso: Fitted IsolationForest.
        X: Feature matrix to score.

    Returns:
        Array of anomaly-probability-like scores in [0, 1].
    """
    raw = -iso.decision_function(X)  # bigger = more anomalous
    lo, hi = raw.min(), raw.max()
    if hi - lo < 1e-9:
        return np.zeros_like(raw)
    return (raw - lo) / (hi - lo)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run_baselines() -> Dict[str, BaselineMetrics]:
    """Train + evaluate every baseline on the same splits used by the LSTM.

    Returns:
        Mapping ``model_name → BaselineMetrics``.
    """
    df = load_and_merge(CFG.data_dir)
    train_ds, _val_ds, test_ds, _split = prepare_datasets(df)
    X_train, y_train = _flatten_dataset(train_ds)
    X_test, y_test = _flatten_dataset(test_ds)
    print(f"[baselines] Train shape: {X_train.shape} | Test shape: {X_test.shape}")

    results: Dict[str, BaselineMetrics] = {}

    # --- Logistic Regression ---
    print("[baselines] Fitting LogisticRegression …")
    lr = fit_logistic(X_train, y_train)
    lr_probs = lr.predict_proba(X_test)[:, 1]
    results["LogisticRegression"] = _metrics("LogisticRegression", y_test, lr_probs)

    # --- IsolationForest ---
    print("[baselines] Fitting IsolationForest …")
    iso = fit_isolation_forest(X_train)
    iso_probs = _isoforest_probs(iso, X_test)
    results["IsolationForest"] = _metrics("IsolationForest", y_test, iso_probs)

    _write_report(results)
    return results


def _write_report(results: Dict[str, BaselineMetrics]) -> None:
    """Dump a side-by-side metric table for all baselines."""
    out_path = CFG.output_dir / "baselines.txt"
    lines = [
        "Baselines — 0.5 threshold, same LEAD splits as the LSTM",
        "=" * 60,
        f"{'Model':<22} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7}",
        "-" * 60,
    ]
    for name, m in results.items():
        lines.append(
            f"{name:<22} "
            f"{m.accuracy:>7.4f} {m.precision:>7.4f} "
            f"{m.recall:>7.4f} {m.f1:>7.4f} "
            f"{m.roc_auc if not np.isnan(m.roc_auc) else float('nan'):>7.4f}"
        )
    text = "\n".join(lines) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"[baselines] Report -> {out_path}")


if __name__ == "__main__":  # pragma: no cover
    try:
        run_baselines()
    except Exception as exc:  # noqa: BLE001
        print(f"Baseline run failed: {exc}", file=sys.stderr)
        sys.exit(1)
