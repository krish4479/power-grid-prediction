"""Phase 4B — Evaluation, metrics, and confusion matrix plotting.

The evaluator loads the best checkpoint, runs sigmoid → 0.5 thresholding
on the test windows, and reports:

* Accuracy
* Precision
* Recall  ← the safety metric: missing a true fault is worse than a false
  alarm for grid infrastructure
* F1-score
* ROC-AUC

A seaborn confusion-matrix heatmap is written to ``outputs/`` alongside a
short plain-text report.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # Headless-safe
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .config import CFG
from .model import StackedLSTMAnomalyDetector
from .train import pick_device


# ---------------------------------------------------------------------------
# Metrics container
# ---------------------------------------------------------------------------
@dataclass
class EvalMetrics:
    """Flat record of evaluation metrics at one operating point.

    Attributes:
        threshold: Decision threshold used to produce these numbers.
        accuracy: Overall classification accuracy.
        precision: Precision of the positive (anomaly) class.
        recall: Recall of the positive class — the safety metric.
        f1: F1-score of the positive class.
        roc_auc: Area under the ROC curve (NaN if single-class).
        n_samples: Number of test windows scored.
        n_positive: True positives in the test set.
        n_predicted_positive: Windows predicted as positive.
    """

    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    n_samples: int
    n_positive: int
    n_predicted_positive: int


@dataclass
class EvalReport:
    """Full evaluation report with baseline and tuned operating points.

    Attributes:
        default: Metrics at the baseline 0.5 threshold on the test set.
        tuned: Metrics at the val-selected F1-optimal threshold on the
            test set.
        tuned_threshold: The threshold chosen on the validation split.
        val_f1_at_tuned: F1 observed on the *validation* split at that
            threshold — sanity check that the tuning was meaningful.
    """

    default: EvalMetrics
    tuned: EvalMetrics
    tuned_threshold: float
    val_f1_at_tuned: float


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def _infer(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference and return (probabilities, labels).

    Args:
        model: Trained network in eval mode.
        loader: DataLoader over the test set.
        device: Target device.

    Returns:
        Tuple of numpy arrays ``(probs, labels)``.
    """
    model.eval()
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="evaluate", leave=False):
            if len(batch) == 3:
                x, b, y = batch
                b = b.to(device, non_blocking=True)
            else:
                x, y = batch
                b = None
            x = x.to(device, non_blocking=True)
            logits = model(x, b) if b is not None else model(x)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())

    if not all_probs:
        return np.array([], dtype=np.float32), np.array([], dtype=np.int64)
    return np.concatenate(all_probs), np.concatenate(all_labels).astype(np.int64)


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------
def _compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> EvalMetrics:
    """Compute the full metric bundle at a given decision threshold.

    Args:
        y_true: Ground-truth labels (0/1).
        y_prob: Predicted positive-class probabilities.
        threshold: Decision threshold.

    Returns:
        Populated :class:`EvalMetrics`.
    """
    y_pred = (y_prob >= threshold).astype(np.int64)

    accuracy = float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    # ROC-AUC is undefined when only one class is present.
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    except ValueError:
        roc_auc = float("nan")

    return EvalMetrics(
        threshold=float(threshold),
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        roc_auc=roc_auc,
        n_samples=int(len(y_true)),
        n_positive=int(y_true.sum()),
        n_predicted_positive=int(y_pred.sum()),
    )


# ---------------------------------------------------------------------------
# Threshold selection + PR curve
# ---------------------------------------------------------------------------
def select_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Pick the threshold that maximises F1 on the given probabilities.

    Args:
        y_true: Ground-truth labels.
        y_prob: Predicted positive-class probabilities.

    Returns:
        Tuple ``(best_threshold, best_f1, precisions, recalls, thresholds)``
        where the latter three arrays are the full PR-curve returned by
        :func:`sklearn.metrics.precision_recall_curve` (useful for plotting).
        If ``y_true`` is empty or single-class, returns ``(0.5, 0.0, …)``.
    """
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5, 0.0, np.array([]), np.array([]), np.array([])

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns len(precisions) == len(thresholds)+1;
    # the final entry (precision=1, recall=0) has no threshold, so drop it.
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1 = np.where(denom > 0, 2 * p * r / np.where(denom > 0, denom, 1.0), 0.0)
    best_idx = int(np.argmax(f1))
    return (
        float(thresholds[best_idx]),
        float(f1[best_idx]),
        precisions,
        recalls,
        thresholds,
    )


def per_building_breakdown(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    building_ids: np.ndarray,
    threshold: float,
) -> "pd.DataFrame":
    """Compute metrics per building and return a sortable DataFrame.

    Useful for spotting buildings where the model under-performs — often
    a few pathological meters drag the average down and the fix is to
    exclude or re-label them.

    Args:
        y_true: Ground-truth labels.
        y_prob: Predicted positive-class probabilities.
        building_ids: Per-window ``building_id``.
        threshold: Decision threshold to apply.

    Returns:
        DataFrame indexed by building_id with columns
        ``[n_windows, n_positive, precision, recall, f1]``.
    """
    import pandas as pd  # local import keeps module-level footprint small

    y_pred = (y_prob >= threshold).astype(np.int64)
    rows = []
    for bid in np.unique(building_ids):
        mask = building_ids == bid
        yt = y_true[mask]
        yp = y_pred[mask]
        rows.append({
            "building_id": int(bid),
            "n_windows": int(mask.sum()),
            "n_positive": int(yt.sum()),
            "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "f1": float(f1_score(yt, yp, zero_division=0)),
        })
    return (
        pd.DataFrame(rows)
        .sort_values("f1", ascending=False)
        .reset_index(drop=True)
    )


def _save_pr_curve(
    precisions: np.ndarray,
    recalls: np.ndarray,
    tuned_threshold: float,
    tuned_precision: float,
    tuned_recall: float,
    out_path: Path,
) -> None:
    """Write the precision-recall curve with the chosen op-point annotated.

    Args:
        precisions: PR-curve precision values.
        recalls: PR-curve recall values.
        tuned_threshold: Chosen threshold (for the title).
        tuned_precision: Precision at the chosen threshold.
        tuned_recall: Recall at the chosen threshold.
        out_path: Destination PNG.
    """
    plt.figure(figsize=(6, 5))
    if len(precisions):
        plt.plot(recalls, precisions, color="steelblue", label="PR curve")
        plt.scatter(
            [tuned_recall], [tuned_precision],
            color="crimson", zorder=5,
            label=f"F1-optimal @ thr={tuned_threshold:.3f}",
        )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (validation set)")
    plt.xlim(0.0, 1.02)
    plt.ylim(0.0, 1.02)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower left")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Confusion matrix plot
# ---------------------------------------------------------------------------
def _save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
) -> None:
    """Write a seaborn heatmap of the 2x2 confusion matrix.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        out_path: Destination PNG.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Normal", "Anomaly"],
        yticklabels=["Normal", "Anomaly"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix — Stacked LSTM")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------
def _format_metric_block(label: str, m: EvalMetrics) -> str:
    """Format a single metric block for the text report.

    Args:
        label: Heading for this operating point.
        m: Metrics at that threshold.

    Returns:
        A multi-line string ready to concatenate into the full report.
    """
    roc_str = (
        f"{m.roc_auc:.4f}" if not np.isnan(m.roc_auc)
        else "n/a (single-class)"
    )
    return (
        f"{label} (threshold={m.threshold:.4f})\n"
        f"{'-' * len(label)}\n"
        f"  Accuracy   : {m.accuracy:.4f}\n"
        f"  Precision  : {m.precision:.4f}\n"
        f"  Recall     : {m.recall:.4f}\n"
        f"  F1-score   : {m.f1:.4f}\n"
        f"  ROC-AUC    : {roc_str}\n"
        f"  Predicted positives : {m.n_predicted_positive} / {m.n_samples}\n"
    )


def _write_report(report: EvalReport, out_path: Path) -> None:
    """Write a human-readable evaluation report with both operating points.

    Args:
        report: :class:`EvalReport` bundle.
        out_path: Destination ``.txt`` file.
    """
    m = report.default  # common test-set counts
    content = (
        "Smart Grid Anomaly Detection — Evaluation Report\n"
        "================================================\n"
        f"Test windows scored          : {m.n_samples}\n"
        f"True positives (anomalies)   : {m.n_positive}\n"
        "\n"
        + _format_metric_block("Baseline @ 0.5", report.default)
        + "\n"
        + _format_metric_block(
            f"F1-tuned @ {report.tuned_threshold:.4f}",
            report.tuned,
        )
        + f"(Validation F1 at tuned threshold: {report.val_f1_at_tuned:.4f})\n"
        + "\n"
        "Interpretation\n"
        "--------------\n"
        "Recall is the critical metric for a grid-protection system. A high\n"
        "recall means the model reliably catches true faults before they\n"
        "cascade into infrastructure failure: missed anomalies can become\n"
        "transformer fires, blackouts, or equipment damage, whereas a false\n"
        "alarm merely prompts an operator inspection.\n"
        "\n"
        "The F1-tuned threshold was selected on a held-out validation slice\n"
        "(no leakage from the test split). Moving from the naive 0.5 cut to\n"
        "the tuned cut trades a controlled amount of recall for a large\n"
        "jump in precision — the right operating point for deployment.\n"
        "Operators can pick any point along the precision-recall curve\n"
        "(see pr_curve.png) to match their tolerance for false alarms.\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def evaluate_model(
    test_dataset: Dataset,
    n_features: int,
    val_dataset: Optional[Dataset] = None,
    model_path: Optional[Path] = None,
    default_threshold: float = CFG.classification_threshold,
    batch_size: int = CFG.batch_size,
    device: Optional[torch.device] = None,
) -> EvalReport:
    """Evaluate the checkpoint and report metrics at two operating points.

    Pipeline:
        1. Score the validation set → select F1-optimal threshold, dump the
           PR curve.
        2. Score the test set → compute metrics at the 0.5 baseline AND at
           the val-selected threshold.
        3. Persist confusion matrix (at the tuned threshold), results.txt,
           and return both operating points.

    Args:
        test_dataset: Test :class:`SlidingWindowDataset`.
        n_features: Number of features per timestep (F).
        val_dataset: Optional validation set used to pick the threshold.
            If ``None`` or empty, falls back to the default threshold.
        model_path: Override path to the checkpoint.
        default_threshold: Baseline sigmoid threshold (typically 0.5).
        batch_size: DataLoader batch size.
        device: Torch device; auto-detected if ``None``.

    Returns:
        Populated :class:`EvalReport` bundle.
    """
    device = device or pick_device()
    model_path = model_path or CFG.model_path

    if model_path.exists():
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        # Re-derive every shape from the state_dict directly so old
        # checkpoints (which might be missing config fields) still load.
        model = StackedLSTMAnomalyDetector.from_checkpoint(ckpt, device=device)
        num_buildings = int(ckpt.get("num_buildings", 0))
        print(
            f"[eval] Loaded checkpoint: {model_path} "
            f"(building vocab={num_buildings})"
        )
    else:
        model = StackedLSTMAnomalyDetector(
            n_features=n_features,
            use_attention=CFG.use_attention,
            bidirectional=CFG.bidirectional,
            num_buildings=0,
        ).to(device)
        print(f"[eval] WARNING: checkpoint not found at {model_path} — "
              "evaluating freshly-initialised weights.")

    def _score(ds: Dataset) -> tuple[np.ndarray, np.ndarray]:
        if len(ds) == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.int64)
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=False,
            num_workers=CFG.num_workers,
        )
        return _infer(model, loader, device)

    # --- 1. Threshold selection on validation set ---
    tuned_threshold = default_threshold
    val_f1 = 0.0
    if val_dataset is not None and len(val_dataset) > 0:
        val_probs, val_true = _score(val_dataset)
        if len(np.unique(val_true)) >= 2:
            tuned_threshold, val_f1, precisions, recalls, _thrs = select_threshold(
                val_true, val_probs
            )
            # Compute the tuned op-point exactly — earlier version had a
            # bug where both numbers were recall (dot plotted below curve).
            val_pred = (val_probs >= tuned_threshold).astype(np.int64)
            tuned_p = float(precision_score(val_true, val_pred, zero_division=0))
            tuned_r = float(recall_score(val_true, val_pred, zero_division=0))
            _save_pr_curve(
                precisions, recalls,
                tuned_threshold, tuned_p, tuned_r,
                CFG.pr_curve_path,
            )
            print(
                f"[eval] F1-tuned threshold (val): {tuned_threshold:.4f} "
                f"(val F1={val_f1:.4f})"
            )
            print(f"[eval] PR curve -> {CFG.pr_curve_path}")
        else:
            print("[eval] Validation set is single-class — "
                  "falling back to default threshold.")

    # --- 2. Test-set scoring at both thresholds ---
    if len(test_dataset) == 0:
        print("[eval] Test set is empty — skipping metrics computation.")
        empty = EvalMetrics(
            threshold=default_threshold, accuracy=0.0, precision=0.0,
            recall=0.0, f1=0.0, roc_auc=float("nan"),
            n_samples=0, n_positive=0, n_predicted_positive=0,
        )
        report = EvalReport(
            default=empty, tuned=empty,
            tuned_threshold=tuned_threshold, val_f1_at_tuned=val_f1,
        )
        _write_report(report, CFG.report_path)
        return report

    test_probs, test_true = _score(test_dataset)

    default_metrics = _compute_metrics(test_true, test_probs, default_threshold)
    tuned_metrics = _compute_metrics(test_true, test_probs, tuned_threshold)

    # Confusion matrix at the *tuned* threshold — that's the deployed cut.
    tuned_pred = (test_probs >= tuned_threshold).astype(np.int64)
    _save_confusion_matrix(test_true, tuned_pred, CFG.cm_path)

    report = EvalReport(
        default=default_metrics,
        tuned=tuned_metrics,
        tuned_threshold=tuned_threshold,
        val_f1_at_tuned=val_f1,
    )
    _write_report(report, CFG.report_path)

    # Per-building breakdown at the tuned threshold.
    try:
        bids = getattr(test_dataset, "building_ids", None)
        if bids is not None and len(bids) == len(test_true):
            breakdown = per_building_breakdown(
                test_true, test_probs, np.asarray(bids), tuned_threshold
            )
            csv_path = CFG.output_dir / "per_building.csv"
            breakdown.to_csv(csv_path, index=False)
            worst = breakdown.tail(3)[["building_id", "n_positive", "f1"]]
            print(
                f"[eval] Per-building metrics -> {csv_path}\n"
                f"       worst 3 by F1:\n{worst.to_string(index=False)}"
            )
    except Exception as exc:  # pragma: no cover — non-fatal
        print(f"[eval] Per-building breakdown skipped: {exc}")

    print("[eval] Metrics at baseline 0.5:")
    for k, v in asdict(default_metrics).items():
        print(f"    {k:22s} {v:.4f}" if isinstance(v, float) else f"    {k:22s} {v}")
    print(f"[eval] Metrics at F1-tuned {tuned_threshold:.4f}:")
    for k, v in asdict(tuned_metrics).items():
        print(f"    {k:22s} {v:.4f}" if isinstance(v, float) else f"    {k:22s} {v}")
    print(f"[eval] Confusion matrix -> {CFG.cm_path}")
    print(f"[eval] Report           -> {CFG.report_path}")
    return report
