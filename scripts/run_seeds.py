"""Multi-seed benchmark runner.

Runs the full pipeline N times with different RNG seeds and reports
mean ± std on every headline metric. Single-seed numbers mean little at
this sample size; this is what you quote in a paper or viva.

Usage::

    python scripts/run_seeds.py              # default 3 seeds
    python scripts/run_seeds.py 42 1337 2024 7
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from typing import List

# Make project root importable when running `python scripts/run_seeds.py`.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CFG, seed_everything  # noqa: E402
from src.data_loader import load_and_merge    # noqa: E402
from src.evaluate import evaluate_model       # noqa: E402
from src.preprocessing import prepare_datasets  # noqa: E402
from src.train import train_model             # noqa: E402


DEFAULT_SEEDS: List[int] = [42, 1337, 2024]


def _run_one(seed: int) -> dict:
    """Run the full pipeline once at a given seed and return tuned metrics.

    Args:
        seed: RNG seed to use for this run.

    Returns:
        Dict of the tuned-threshold metrics (same shape as asdict(EvalMetrics)).
    """
    print(f"\n{'=' * 60}\nSeed {seed}\n{'=' * 60}")
    seed_everything(seed)

    df = load_and_merge(CFG.data_dir)
    train_ds, val_ds, test_ds, _ = prepare_datasets(df)
    n_features = max(train_ds.n_features, test_ds.n_features, 1)

    train_model(
        train_dataset=train_ds,
        val_dataset=val_ds if len(val_ds) else test_ds,
        n_features=n_features,
    )
    report = evaluate_model(
        test_dataset=test_ds,
        val_dataset=val_ds,
        n_features=n_features,
    )
    return {"seed": seed, **asdict(report.tuned)}


def _summarise(records: List[dict]) -> dict:
    """Return a dict of mean/std for every float metric across seeds.

    Args:
        records: Per-seed metric dicts.

    Returns:
        Dict keyed by metric with nested ``{"mean": ..., "std": ...}``.
    """
    summary: dict = {}
    keys = [k for k, v in records[0].items() if isinstance(v, float)]
    for k in keys:
        vals = [r[k] for r in records]
        summary[k] = {
            "mean": round(mean(vals), 4),
            "std": round(stdev(vals), 4) if len(vals) > 1 else 0.0,
        }
    return summary


def main() -> int:
    """Entry point — parse seeds from argv, run each, emit summary."""
    args = sys.argv[1:]
    seeds = [int(a) for a in args] if args else DEFAULT_SEEDS
    print(f"[multiseed] Running seeds: {seeds}")

    records = [_run_one(s) for s in seeds]
    summary = _summarise(records)

    out = {"seeds": seeds, "runs": records, "summary": summary}
    out_path = CFG.output_dir / "multiseed_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\nMulti-seed summary (tuned threshold)")
    print("-" * 50)
    for k, v in summary.items():
        print(f"  {k:20s}  {v['mean']:.4f} ± {v['std']:.4f}")
    print(f"\nFull details -> {out_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
