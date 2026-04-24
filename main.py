"""Entry point — orchestrates the full Smart Grid Anomaly Detection pipeline.

Pipeline:
    1. Phase 1 — load + merge LEAD CSVs (or fall back to a synthetic sample).
    2. Phase 2 — kill NaNs, chronological split, RobustScaler, 24h windows.
    3. Phase 4A — train the stacked-LSTM with class-weighted BCE.
    4. Phase 4B — evaluate, print metrics, save confusion matrix + report.

Run:
    python main.py                                   # defaults from config
    python main.py --max-buildings 60                # smaller slice
    python main.py --max-buildings None --epochs 30  # full-scale benchmark
    python main.py --seed 1337 --bidirectional
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback

from src.config import CFG, seed_everything
from src.data_loader import load_and_merge
from src.evaluate import evaluate_model
from src.logging_setup import get_logger
from src.preprocessing import prepare_datasets
from src.train import train_model

logger = get_logger("pipeline")


def _parse_args() -> argparse.Namespace:
    """Parse CLI overrides for common config knobs.

    Returns:
        Parsed argparse namespace.
    """
    p = argparse.ArgumentParser(
        description="Smart Grid Anomaly Detection pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--max-buildings",
        default=None,
        help='Override CFG.max_buildings. Pass "None" for all buildings.',
    )
    p.add_argument("--epochs", type=int, default=None, help="Override CFG.epochs.")
    p.add_argument("--seed", type=int, default=None, help="Override CFG.seed.")
    p.add_argument(
        "--bidirectional", action="store_true",
        help="Enable bidirectional LSTMs (overrides CFG.bidirectional).",
    )
    p.add_argument(
        "--attention", action="store_true",
        help="Enable additive attention (overrides CFG.use_attention).",
    )
    return p.parse_args()


def _apply_cli_overrides(args: argparse.Namespace) -> None:
    """Mutate the CFG singleton with any supplied CLI overrides.

    Args:
        args: Parsed argparse namespace.
    """
    if args.max_buildings is not None:
        val = args.max_buildings.strip()
        CFG.max_buildings = None if val.lower() in ("none", "all", "") else int(val)
    if args.epochs is not None:
        CFG.epochs = int(args.epochs)
    if args.seed is not None:
        CFG.seed = int(args.seed)
    if args.bidirectional:
        CFG.bidirectional = True
    if args.attention:
        CFG.use_attention = True


def _banner(title: str) -> None:
    """Print a prominent banner for pipeline phases.

    Args:
        title: Banner title text.
    """
    bar = "=" * 72
    print(f"\n{bar}\n{title}\n{bar}")


def _print_metric_block(label: str, m) -> None:
    """Print one metrics block for the final summary.

    Args:
        label: Heading for this operating point.
        m: :class:`EvalMetrics` instance (duck-typed).
    """
    roc = f"{m.roc_auc:.4f}" if m.roc_auc == m.roc_auc else "n/a"  # NaN-safe
    print(f"  [{label}]  (threshold={m.threshold:.4f})")
    print(f"    Accuracy   : {m.accuracy:.4f}")
    print(f"    Precision  : {m.precision:.4f}")
    print(f"    Recall     : {m.recall:.4f}   (safety metric)")
    print(f"    F1-score   : {m.f1:.4f}")
    print(f"    ROC-AUC    : {roc}")


def _summary(report) -> None:
    """Print a final summary banner with baseline + tuned metrics.

    Args:
        report: :class:`EvalReport` bundle from ``evaluate_model``.
    """
    _banner("FINAL RESULTS — Smart Grid Anomaly Detection")
    _print_metric_block("baseline 0.5", report.default)
    print()
    _print_metric_block(
        f"F1-tuned {report.tuned_threshold:.4f}",
        report.tuned,
    )
    print(f"\nArtifacts written to: {CFG.output_dir}")
    print(f"  - {CFG.model_filename}")
    print(f"  - {CFG.loss_plot_filename}")
    print(f"  - {CFG.cm_filename}")
    print(f"  - {CFG.pr_curve_filename}")
    print(f"  - {CFG.report_filename}")


def main() -> int:
    """Run the complete pipeline end-to-end.

    Returns:
        Process exit code (0 on success, 1 on failure).
    """
    t0 = time.time()
    args = _parse_args()
    _apply_cli_overrides(args)
    seed_everything(CFG.seed)
    logger.info(
        "Pipeline start — seed=%s, max_buildings=%s, epochs=%s, "
        "bidirectional=%s, attention=%s",
        CFG.seed, CFG.max_buildings, CFG.epochs,
        CFG.bidirectional, CFG.use_attention,
    )

    _banner("PHASE 1 — Data acquisition (LEAD)")
    merged = load_and_merge(CFG.data_dir)

    _banner("PHASE 2 — Preprocessing + sliding windows")
    train_ds, val_ds, test_ds, split = prepare_datasets(merged)
    n_features = max(
        train_ds.n_features, val_ds.n_features, test_ds.n_features, 1
    )
    print(f"[main] Feature channels: {n_features}")

    if len(train_ds) == 0:
        print(
            "[main] No training windows produced — data is too short "
            f"for window_size={CFG.window_size}. Aborting."
        )
        return 1

    _banner("PHASE 4A — Training")
    _, _history = train_model(
        train_dataset=train_ds,
        val_dataset=val_ds if len(val_ds) else test_ds,
        n_features=n_features,
    )

    _banner("PHASE 4B — Evaluation")
    report = evaluate_model(
        test_dataset=test_ds,
        val_dataset=val_ds,
        n_features=n_features,
    )

    _summary(report)
    logger.info("Pipeline finished in %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
