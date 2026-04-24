"""Standalone inference utility.

Usage::

    python scripts/predict.py                          # scores the test split
    python scripts/predict.py --window path/to.json    # scores one window

The ``--window`` input is a JSON file shaped::

    {
      "features": [[...], [...], ..., [...]],   # 24 x F array
      "building_id": 12                         # optional, for embedding
    }

Use this to sanity-check deployment payloads without spinning up FastAPI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CFG                            # noqa: E402
from src.data_loader import load_and_merge            # noqa: E402
from src.evaluate import evaluate_model               # noqa: E402
from src.model import StackedLSTMAnomalyDetector      # noqa: E402
from src.preprocessing import prepare_datasets        # noqa: E402


def _load(device: torch.device) -> tuple[StackedLSTMAnomalyDetector, dict]:
    """Load the saved checkpoint and build the matching model.

    Args:
        device: Target device.

    Returns:
        Tuple ``(model, checkpoint_dict)``.
    """
    ckpt_path = CFG.model_path
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint at {ckpt_path}. Run `python main.py` first."
        )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    # Use shape-inference loader so it works on older checkpoints too.
    model = StackedLSTMAnomalyDetector.from_checkpoint(ckpt, device=device)
    return model, ckpt


def predict_window(window_path: Path) -> None:
    """Score a single JSON window file and print the probability.

    Args:
        window_path: Path to a JSON file with ``features`` (2D) and optional
            ``building_id`` (int).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = json.loads(window_path.read_text(encoding="utf-8"))

    x = np.asarray(payload["features"], dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("features must be a 2D array (T, F)")
    if x.shape[0] != CFG.window_size:
        raise ValueError(
            f"Expected {CFG.window_size} rows, got {x.shape[0]}"
        )

    model, ckpt = _load(device)
    if x.shape[1] != int(ckpt["n_features"]):
        raise ValueError(
            f"Feature count mismatch: got {x.shape[1]}, "
            f"model was trained with {ckpt['n_features']}."
        )

    bid = int(payload.get("building_id", 0))
    tensor = torch.from_numpy(x).unsqueeze(0).to(device)
    bid_tensor = torch.tensor([bid], dtype=torch.long, device=device)
    prob = float(model.predict_proba(tensor, bid_tensor)[0])
    flag = prob >= CFG.classification_threshold
    print(json.dumps({
        "probability": prob,
        "is_anomaly": flag,
        "threshold": CFG.classification_threshold,
    }, indent=2))


def predict_test_split() -> None:
    """Re-evaluate on the test split using the saved checkpoint.

    Mirrors what :func:`evaluate_model` does, but with no training phase —
    useful for re-scoring after changing only the threshold or post-hoc
    calibration.
    """
    df = load_and_merge(CFG.data_dir)
    _, val_ds, test_ds, _ = prepare_datasets(df)
    evaluate_model(
        test_dataset=test_ds,
        val_dataset=val_ds,
        n_features=test_ds.n_features,
    )


def main() -> int:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Inference helper.")
    p.add_argument(
        "--window", type=Path, default=None,
        help="Path to a JSON window payload. Omit to rescore the test split.",
    )
    args = p.parse_args()
    if args.window is None:
        predict_test_split()
    else:
        predict_window(args.window)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
