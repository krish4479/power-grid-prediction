"""Central configuration for the Smart Grid Anomaly Detection pipeline.

All hyperparameters and paths live here so that modules never hard-code magic
numbers. Import `Config` (or the singleton `CFG`) in any module that needs a
tunable setting.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"

# Ensure output directory exists regardless of whether it's committed.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    """Immutable configuration object carrying every tunable value.

    Attributes:
        seed: Global RNG seed for reproducibility.
        data_dir: Directory that holds train.csv / train_features.csv.
        output_dir: Where trained model, plots, and reports are written.
        model_filename: Filename of the best-checkpoint model state dict.
        loss_plot_filename: Filename of the training-loss plot.
        cm_filename: Filename of the confusion-matrix plot.
        report_filename: Filename of the text report.

        window_size: Number of timesteps per sliding window (hours).
        stride: Step size between consecutive windows.
        missing_drop_thresh: Drop a column if fraction of NaN > this.
        train_split: Fraction of each building's history used for training.

        lstm1_hidden: Hidden units in the first stacked LSTM layer.
        lstm2_hidden: Hidden units in the second stacked LSTM layer.
        fc_hidden: Units in the intermediate fully-connected layer.
        dropout: Dropout probability applied between stacked layers.

        batch_size: Mini-batch size for training and evaluation.
        epochs: Maximum number of training epochs.
        learning_rate: Adam learning rate.
        num_workers: DataLoader worker count.
        classification_threshold: Probability threshold for positive class.

        max_buildings_fallback: Hard cap on buildings when running on a tiny
            sample (e.g. the CI / smoke-test fallback).
    """

    # General ---------------------------------------------------------------
    seed: int = 42
    data_dir: Path = DATA_DIR
    output_dir: Path = OUTPUT_DIR
    model_filename: str = "best_model.pth"
    loss_plot_filename: str = "loss_curve.png"
    cm_filename: str = "confusion_matrix.png"
    pr_curve_filename: str = "pr_curve.png"
    report_filename: str = "results.txt"

    # Preprocessing ---------------------------------------------------------
    window_size: int = 24
    stride: int = 1
    missing_drop_thresh: float = 0.40
    # Chronological split fractions (per-building): train | val | test.
    # val is carved from the tail of train so we can pick a threshold
    # without touching the held-out test split.
    train_split: float = 0.65
    val_split: float = 0.15
    # test_split is implied: 1.0 - train_split - val_split = 0.20

    # Feature engineering toggle. When True, preprocessing adds cyclic
    # time features + per-building rolling statistics before scaling.
    enable_feature_engineering: bool = True

    # Model -----------------------------------------------------------------
    lstm1_hidden: int = 96
    lstm2_hidden: int = 48
    fc_hidden: int = 24
    dropout: float = 0.40
    use_attention: bool = False   # opt-in additive attention over timesteps
    bidirectional: bool = False   # opt-in bidirectional LSTMs (safe for the
                                  # labelling scheme because each window is a
                                  # complete 24h slice; we're not forecasting)
    # Building-id embedding width. Larger values give the model more
    # capacity per-building; scale up with the building vocab.
    building_embed_dim: int = 16

    # Training --------------------------------------------------------------
    batch_size: int = 64
    epochs: int = 20
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4   # L2 regularisation on Adam
    grad_clip_norm: float = 1.0  # clip gradients to this L2 norm (0 = off)
    num_workers: int = 0  # Windows-safe default
    classification_threshold: float = 0.50  # default/baseline cut

    # Checkpoint-selection metric. "loss" = lowest val loss (biased by
    # pos_weight); "f1" = highest val F1 at threshold 0.5 (tracks the
    # deployment objective more directly).
    checkpoint_metric: str = "f1"

    # Learning-rate schedule. "cosine" anneals to ~0 over ``epochs``;
    # "none" keeps the base LR constant.
    lr_schedule: str = "cosine"

    # Early stopping: halt training if val loss hasn't improved for
    # ``early_stopping_patience`` consecutive epochs. Set to 0 to disable.
    early_stopping_patience: int = 4

    # Loss function. "bce" uses BCEWithLogits + pos_weight; "focal" uses
    # the Lin et al. focal loss with gamma=2 (concentrates on hard cases,
    # often gives a better precision/recall balance on rare events).
    loss_type: str = "bce"
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25

    # Class-imbalance strategy for BCEWithLogitsLoss(pos_weight=...).
    # * "sqrt"   : pos_weight = sqrt(neg/pos), capped at pos_weight_cap
    # * "capped" : pos_weight = min(neg/pos, pos_weight_cap)
    # * "raw"    : pos_weight = neg/pos (original nuclear setting)
    pos_weight_strategy: str = "sqrt"
    pos_weight_cap: float = 10.0

    # Fallback / smoke test -------------------------------------------------
    max_buildings_fallback: int = 5

    # Optional building-subset cap for CPU-practical runs on the full LEAD
    # release. ``None`` = use every building. Set to e.g. 30 for a fast
    # end-to-end sanity check; set to ``None`` for a real benchmark.
    max_buildings: Optional[int] = None

    # Columns that should never be scaled or fed as features ---------------
    non_feature_columns: Tuple[str, ...] = field(
        default=("anomaly", "timestamp", "building_id")
    )

    # Helpers ---------------------------------------------------------------
    @property
    def model_path(self) -> Path:
        """Absolute path of the saved best-checkpoint."""
        return self.output_dir / self.model_filename

    @property
    def loss_plot_path(self) -> Path:
        """Absolute path of the training-loss PNG."""
        return self.output_dir / self.loss_plot_filename

    @property
    def cm_path(self) -> Path:
        """Absolute path of the confusion-matrix PNG."""
        return self.output_dir / self.cm_filename

    @property
    def pr_curve_path(self) -> Path:
        """Absolute path of the precision-recall curve PNG."""
        return self.output_dir / self.pr_curve_filename

    @property
    def report_path(self) -> Path:
        """Absolute path of the evaluation report."""
        return self.output_dir / self.report_filename


# Singleton imported everywhere else.
CFG: Config = Config()


def seed_everything(seed: int = CFG.seed) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility.

    Args:
        seed: Integer seed propagated to every RNG.
    """
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:  # torch is optional at import time (e.g. during doc generation)
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover
        pass
