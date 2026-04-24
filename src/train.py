"""Phase 4A — Training loop for the stacked-LSTM anomaly detector.

The loss function is :class:`nn.BCEWithLogitsLoss` configured with
``pos_weight = n_negatives / n_positives`` computed from the **training**
split only. This up-weights the rare anomaly class so the gradient pays
attention to true faults instead of collapsing onto the easy-majority
"normal" label.

We track validation loss each epoch and persist the checkpoint with the
lowest validation loss. A training-loss plot is written alongside.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # Headless-safe backend; must be set before pyplot.
import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .config import CFG
from .model import StackedLSTMAnomalyDetector


# ---------------------------------------------------------------------------
# Focal loss (Lin et al. 2017) — optional alternative to pos_weight BCE
# ---------------------------------------------------------------------------
class FocalLoss(nn.Module):
    """Binary focal loss with alpha balancing.

        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Where ``p_t`` is the predicted probability of the ground-truth class.
    ``gamma`` down-weights easy examples (``gamma=0`` → plain weighted
    BCE); ``alpha`` is the class-imbalance balance factor for the
    positive class (``alpha=0.25`` is the Lin et al. default for COCO).

    Unlike ``pos_weight``, focal loss concentrates gradient on *hard*
    examples regardless of class, which often yields a better
    precision/recall balance on rare events.

    Args:
        gamma: Focusing parameter (≥ 0). Higher = more focus on hard cases.
        alpha: Weight for the positive class in [0, 1]; the negative
            class gets ``1 - alpha``.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = float(alpha)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute the mean focal loss over the batch.

        Args:
            logits: Raw model output of shape ``(B,)``.
            targets: Binary labels of shape ``(B,)``.

        Returns:
            Scalar loss tensor.
        """
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal = alpha_t * (1.0 - p_t) ** self.gamma * bce
        return focal.mean()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def pick_device() -> torch.device:
    """Auto-select CUDA if available, else CPU.

    Returns:
        The selected :class:`torch.device`.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_pos_weight(
    dataset: Dataset,
    strategy: str = CFG.pos_weight_strategy,
    cap: float = CFG.pos_weight_cap,
) -> torch.Tensor:
    """Compute BCE ``pos_weight`` according to a named strategy.

    Strategies:
        * ``"raw"``    — ``pos_weight = neg / pos`` (original nuclear
          setting; recall-biased, crushes precision on rare-event data).
        * ``"sqrt"``   — ``min(sqrt(neg/pos), cap)`` — the sweet spot for
          ~1-5% imbalance: still penalises missed anomalies heavily but
          doesn't force the model to flag 5× over the positive rate.
        * ``"capped"`` — ``min(neg/pos, cap)`` — the raw ratio clipped
          at an operator-chosen ceiling.

    Args:
        dataset: Training :class:`SlidingWindowDataset`. Must expose
            ``positive_count`` / ``negative_count`` attributes.
        strategy: One of ``"raw"``, ``"sqrt"``, ``"capped"``.
        cap: Upper bound applied to the capped/sqrt strategies.

    Returns:
        Single-element tensor suitable for
        :class:`nn.BCEWithLogitsLoss(pos_weight=...)`.
    """
    pos = getattr(dataset, "positive_count", 0)
    neg = getattr(dataset, "negative_count", 0)
    if pos == 0:
        # Degenerate: no positives in train. pos_weight=1.0 keeps the loss
        # well-defined even though learning will be hopeless.
        return torch.tensor([1.0], dtype=torch.float32)

    ratio = max(1.0, float(neg) / float(pos))
    if strategy == "sqrt":
        value = min(ratio ** 0.5, cap)
    elif strategy == "capped":
        value = min(ratio, cap)
    elif strategy == "raw":
        value = ratio
    else:
        raise ValueError(
            f"Unknown pos_weight strategy: {strategy!r}. "
            "Expected one of: 'raw', 'sqrt', 'capped'."
        )
    return torch.tensor([float(value)], dtype=torch.float32)


# ---------------------------------------------------------------------------
# Loss-curve plot
# ---------------------------------------------------------------------------
def _save_loss_curve(
    train_losses: List[float],
    val_losses: List[float],
    out_path: Path,
    val_f1s: Optional[List[float]] = None,
) -> None:
    """Write a PNG with train / val loss (and val F1) over epochs.

    Args:
        train_losses: Per-epoch training loss values.
        val_losses: Per-epoch validation loss values.
        out_path: Destination PNG path.
        val_f1s: Optional per-epoch val F1. When provided, plotted on a
            second y-axis so the whole training story is one image.
    """
    epochs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, train_losses, marker="o", color="C0", label="Train loss")
    if val_losses:
        ax.plot(epochs, val_losses, marker="s", color="C1", label="Val loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (BCEWithLogits)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    if val_f1s:
        ax2 = ax.twinx()
        ax2.plot(epochs, val_f1s, marker="^", color="C2", label="Val F1")
        ax2.set_ylabel("Val F1 (threshold=0.5)")
        ax2.set_ylim(0.0, 1.0)
        ax2.legend(loc="upper right")
    plt.title("Training curve — Stacked LSTM Anomaly Detector")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
@dataclass
class TrainHistory:
    """Training history and final artefacts returned to the caller.

    Attributes:
        train_losses: Per-epoch mean train loss.
        val_losses: Per-epoch mean validation loss.
        val_f1s: Per-epoch val F1 at threshold 0.5.
        best_val_loss: Lowest validation loss observed.
        best_val_f1: Highest validation F1 observed.
        best_epoch: Epoch index (1-based) of the best checkpoint.
        model_path: Absolute path of the persisted best checkpoint.
        loss_plot_path: Absolute path of the loss curve PNG.
    """

    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    val_f1s: List[float] = field(default_factory=list)
    best_val_loss: float = float("inf")
    best_val_f1: float = -1.0
    best_epoch: int = 0
    model_path: Optional[Path] = None
    loss_plot_path: Optional[Path] = None


def _run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[optim.Optimizer],
    device: torch.device,
    desc: str,
    grad_clip_norm: float = 0.0,
) -> float:
    """Run a single train or eval pass and return mean loss.

    Args:
        model: The network.
        loader: DataLoader for this pass.
        criterion: Loss function.
        optimizer: Optimiser if in training mode, else ``None``.
        device: Target device.
        desc: tqdm description prefix.
        grad_clip_norm: If > 0 (training only), clip gradients to this
            L2 norm. Stabilises LSTM training.

    Returns:
        Mean loss across the dataset.
    """
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc=desc, leave=False)
    for batch in pbar:
        # Datasets return (x, building_id, y); handle 2-tuple for
        # backward-compat with any test stub that still yields (x, y).
        if len(batch) == 3:
            x, b, y = batch
            b = b.to(device, non_blocking=True)
        else:
            x, y = batch
            b = None
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float()

        with torch.set_grad_enabled(is_train):
            logits = model(x, b) if b is not None else model(x)
            loss = criterion(logits, y)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip_norm and grad_clip_norm > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / max(1, total_samples)


def _val_f1(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> float:
    """Compute val F1 at a fixed threshold without touching gradients.

    Used as the primary early-stopping / checkpoint-selection metric
    because ``val_loss`` is biased by ``pos_weight`` whereas F1 is the
    actual deployment objective.

    Args:
        model: Network in eval mode.
        loader: Validation DataLoader.
        device: Target device.
        threshold: Sigmoid threshold used to produce binary predictions.

    Returns:
        F1 of the positive class; 0.0 if val is empty or single-class.
    """
    # Import inside to keep the top-level import set small.
    from sklearn.metrics import f1_score

    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                x, b, y = batch
                b = b.to(device, non_blocking=True)
            else:
                x, y = batch
                b = None
            x = x.to(device, non_blocking=True)
            logits = model(x, b) if b is not None else model(x)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= threshold).astype("int64")
            all_preds.extend(preds.tolist())
            all_labels.extend(y.numpy().astype("int64").tolist())
    if not all_labels or len(set(all_labels)) < 2:
        return 0.0
    return float(f1_score(all_labels, all_preds, zero_division=0))


def train_model(
    train_dataset: Dataset,
    val_dataset: Dataset,
    n_features: int,
    epochs: int = CFG.epochs,
    batch_size: int = CFG.batch_size,
    learning_rate: float = CFG.learning_rate,
    device: Optional[torch.device] = None,
) -> Tuple[StackedLSTMAnomalyDetector, TrainHistory]:
    """Train the stacked-LSTM detector and persist the best checkpoint.

    Args:
        train_dataset: Training :class:`SlidingWindowDataset`.
        val_dataset: Validation :class:`SlidingWindowDataset` (may be empty).
        n_features: Number of input features (F).
        epochs: Number of training epochs.
        batch_size: Minibatch size.
        learning_rate: Adam learning rate.
        device: Torch device; auto-detected if ``None``.

    Returns:
        Tuple ``(trained_model, history)`` — the model has the best-epoch
        weights already re-loaded.
    """
    device = device or pick_device()
    print(f"[train] Device: {device}")

    # Infer the building-embedding vocab from the *training* dataset so
    # we match whatever encoder preprocessing built. Falls back to 0
    # (no embedding) when the dataset isn't building-aware.
    num_buildings = int(getattr(train_dataset, "building_id_map", None) and
                        len(train_dataset.building_id_map)) or 0
    model = StackedLSTMAnomalyDetector(
        n_features=n_features,
        use_attention=CFG.use_attention,
        bidirectional=CFG.bidirectional,
        num_buildings=num_buildings,
        building_embed_dim=CFG.building_embed_dim,
    ).to(device)
    if num_buildings > 0:
        print(f"[train] Building embedding enabled (vocab={num_buildings})")
    total, trainable = model.num_parameters()
    print(f"[train] Model parameters: {trainable:,} trainable / {total:,} total")

    criterion: nn.Module
    if CFG.loss_type == "focal":
        criterion = FocalLoss(gamma=CFG.focal_gamma, alpha=CFG.focal_alpha)
        print(
            f"[train] FocalLoss(gamma={CFG.focal_gamma}, alpha={CFG.focal_alpha})"
        )
    elif CFG.loss_type == "bce":
        pos_weight = compute_pos_weight(train_dataset).to(device)
        print(
            f"[train] BCEWithLogits pos_weight = {pos_weight.item():.4f} "
            f"(strategy={CFG.pos_weight_strategy}, cap={CFG.pos_weight_cap})"
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        raise ValueError(
            f"Unknown loss_type {CFG.loss_type!r}. Expected 'bce' or 'focal'."
        )

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=CFG.weight_decay,
    )

    scheduler: Optional[optim.lr_scheduler._LRScheduler]
    if CFG.lr_schedule == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1)
        )
        print(f"[train] Using CosineAnnealingLR over {epochs} epochs")
    else:
        scheduler = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,   # chronology already encoded in each window
        num_workers=CFG.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=CFG.num_workers,
        drop_last=False,
    ) if len(val_dataset) else None

    history = TrainHistory(
        model_path=CFG.model_path,
        loss_plot_path=CFG.loss_plot_path,
    )

    patience = int(CFG.early_stopping_patience)
    epochs_since_improvement = 0

    for epoch in range(1, epochs + 1):
        train_loss = _run_one_epoch(
            model, train_loader, criterion, optimizer, device,
            desc=f"Epoch {epoch}/{epochs} [train]",
            grad_clip_norm=CFG.grad_clip_norm,
        )
        history.train_losses.append(train_loss)

        if scheduler is not None:
            scheduler.step()

        val_loss: float
        val_f1: float
        if val_loader is not None:
            val_loss = _run_one_epoch(
                model, val_loader, criterion, optimizer=None, device=device,
                desc=f"Epoch {epoch}/{epochs} [val]",
            )
            val_f1 = _val_f1(model, val_loader, device,
                             threshold=CFG.classification_threshold)
        else:
            val_loss = train_loss
            val_f1 = 0.0
        history.val_losses.append(val_loss)
        history.val_f1s.append(val_f1)

        # Best-checkpoint criterion: F1 (default) or loss.
        if CFG.checkpoint_metric == "f1":
            improved = val_f1 > history.best_val_f1
        else:
            improved = val_loss < history.best_val_loss

        marker = "  <-- best" if improved else ""
        print(
            f"[epoch {epoch:02d}/{epochs}] "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"val_f1={val_f1:.4f}{marker}"
        )

        if improved:
            history.best_val_loss = min(history.best_val_loss, val_loss)
            history.best_val_f1 = max(history.best_val_f1, val_f1)
            history.best_epoch = epoch
            epochs_since_improvement = 0
            CFG.model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "n_features": n_features,
                    "num_buildings": num_buildings,
                    "building_embed_dim": CFG.building_embed_dim if num_buildings > 0 else 0,
                    # Preserve the training-time encoder so serving code
                    # can map raw building ids to embedding slots without
                    # re-deriving them from data.
                    "building_id_map": dict(
                        getattr(train_dataset, "building_id_map", {}) or {}
                    ),
                    "config": {
                        "lstm1_hidden": CFG.lstm1_hidden,
                        "lstm2_hidden": CFG.lstm2_hidden,
                        "fc_hidden": CFG.fc_hidden,
                        "dropout": CFG.dropout,
                        "use_attention": CFG.use_attention,
                        "bidirectional": CFG.bidirectional,
                    },
                },
                CFG.model_path,
            )
        else:
            epochs_since_improvement += 1
            if patience > 0 and epochs_since_improvement >= patience:
                print(
                    f"[train] Early stopping: "
                    f"{CFG.checkpoint_metric} hasn't improved for "
                    f"{patience} epochs (best was epoch {history.best_epoch})."
                )
                break

    _save_loss_curve(
        history.train_losses, history.val_losses, CFG.loss_plot_path,
        val_f1s=history.val_f1s,
    )
    print(
        f"[train] Best epoch={history.best_epoch} "
        f"(val_loss={history.best_val_loss:.4f}, "
        f"val_f1={history.best_val_f1:.4f}). Saved to {CFG.model_path}"
    )
    print(f"[train] Loss curve saved to {CFG.loss_plot_path}")

    # Reload best weights before handing the model back.
    if CFG.model_path.exists():
        ckpt = torch.load(CFG.model_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    return model, history
