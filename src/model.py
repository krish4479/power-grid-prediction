"""Phase 3 — Deep Stacked LSTM architecture for anomaly detection.

Why stack two LSTM layers instead of using a single wider one?

* **Layer 1 (128 units)** consumes the raw 24-hour multivariate sequence
  and learns *short-term cyclical patterns*: diurnal consumption swings,
  HVAC cycles, fast weather transients.
* **Dropout (0.3)** between layers acts as a temporal regulariser,
  preventing the second layer from memorising the hidden-state noise
  produced by the first.
* **Layer 2 (64 units)** receives the sequence of hidden activations from
  Layer 1 and learns *longer-range abstractions* — e.g. "this 24-hour
  trajectory looks like the onset of a transformer fault we saw last
  week". Compressing from 128 → 64 also acts as a bottleneck that forces
  the representation to be efficient.
* A final fully-connected head (64 → 32 → 1) maps the last timestep's
  hidden state to a single logit; :class:`nn.BCEWithLogitsLoss` applies
  the sigmoid numerically-stably during training.

Only the **last timestep's** hidden state is forwarded into the FC head —
this mirrors the Phase-2 labelling convention (the label of a window is
the anomaly flag at its final hour).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn

from .config import CFG


class _AdditiveAttention(nn.Module):
    """Single-head additive attention over a sequence of hidden states.

    Implements the Bahdanau-style scoring:
        score_t = v^T · tanh(W · h_t)
        alpha_t = softmax_t(score_t)
        context = sum_t alpha_t * h_t

    Keeping the attention module lightweight (one linear + one scalar
    projection) keeps parameter count low while giving us per-timestep
    weights for interpretability.

    Args:
        hidden_size: Dimensionality of the incoming hidden states.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.score = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Collapse a sequence to a single context vector.

        Args:
            h: Tensor of shape ``(B, T, H)``.

        Returns:
            Tuple ``(context, weights)`` with shapes ``(B, H)`` and
            ``(B, T)``. The weights sum to 1 per batch and are directly
            usable for visualisation.
        """
        e = self.score(torch.tanh(self.proj(h)))   # (B, T, 1)
        alpha = torch.softmax(e.squeeze(-1), dim=-1)  # (B, T)
        context = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)  # (B, H)
        return context, alpha


class StackedLSTMAnomalyDetector(nn.Module):
    """Two-layer stacked LSTM with an optional attention head.

    Architecture (default, ``use_attention=False``):
        Input (B, T, F) → LSTM(F→H1) → Dropout → LSTM(H1→H2) → Dropout
        → take last hidden state → Linear(H2→H_fc) → ReLU → Linear(H_fc→1)

    With ``use_attention=True`` the "take last hidden state" step is
    replaced by an additive attention that weighs every timestep. The
    attention weights are available on ``self.last_attention`` after a
    forward pass for interpretability.

    Args:
        n_features: Number of input channels (F).
        lstm1_hidden: Units in the first LSTM layer.
        lstm2_hidden: Units in the second LSTM layer.
        fc_hidden: Width of the hidden FC layer.
        dropout: Dropout probability applied between stacked layers.
        use_attention: If True, replace the final-timestep pick with an
            additive attention pool over all timesteps.
    """

    def __init__(
        self,
        n_features: int,
        lstm1_hidden: int = CFG.lstm1_hidden,
        lstm2_hidden: int = CFG.lstm2_hidden,
        fc_hidden: int = CFG.fc_hidden,
        dropout: float = CFG.dropout,
        use_attention: bool = False,
        bidirectional: bool = False,
        num_buildings: int = 0,
        building_embed_dim: int = 8,
    ) -> None:
        super().__init__()

        if n_features <= 0:
            raise ValueError("n_features must be positive")

        self.n_features = n_features
        self.lstm1_hidden = lstm1_hidden
        self.lstm2_hidden = lstm2_hidden
        self.use_attention = use_attention
        self.bidirectional = bool(bidirectional)
        self.num_buildings = int(num_buildings)
        self.building_embed_dim = int(building_embed_dim) if num_buildings > 0 else 0

        # When bidirectional, each LSTM's output dim is 2 * hidden_size.
        dir_mult = 2 if self.bidirectional else 1

        self.lstm1 = nn.LSTM(
            input_size=n_features,
            hidden_size=lstm1_hidden,
            batch_first=True,
            bidirectional=self.bidirectional,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.lstm2 = nn.LSTM(
            input_size=lstm1_hidden * dir_mult,
            hidden_size=lstm2_hidden,
            batch_first=True,
            bidirectional=self.bidirectional,
        )
        self.dropout2 = nn.Dropout(dropout)

        attn_dim = lstm2_hidden * dir_mult
        self.attention: Optional[_AdditiveAttention] = (
            _AdditiveAttention(attn_dim) if use_attention else None
        )

        # Optional building-id embedding. Index 0 is reserved for the
        # "unknown" building so inference on an unseen ID can't crash.
        self.building_embedding: Optional[nn.Embedding] = None
        if self.num_buildings > 0:
            # +1 for the unknown/UNK index at position 0.
            self.building_embedding = nn.Embedding(
                self.num_buildings + 1, self.building_embed_dim,
                padding_idx=0,
            )

        fc_in_dim = lstm2_hidden * dir_mult + self.building_embed_dim
        self.fc = nn.Sequential(
            nn.Linear(fc_in_dim, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(fc_hidden, 1),
        )

        # Populated by forward() when attention is enabled — useful for
        # post-hoc interpretability and dashboards.
        self.last_attention: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        building_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run a forward pass.

        Args:
            x: Input tensor of shape ``(batch, timesteps, n_features)``.
            building_ids: Optional tensor of shape ``(batch,)`` holding
                0-based building indices in ``[1, num_buildings]`` (0 is
                reserved for unknown). Required when the model was built
                with ``num_buildings > 0``.

        Returns:
            Raw logits of shape ``(batch,)``. Apply sigmoid externally if
            you need probabilities; otherwise pair with
            :class:`nn.BCEWithLogitsLoss` for numerically-stable training.
        """
        if x.dim() != 3:
            raise ValueError(
                f"Expected (B, T, F) tensor, got shape {tuple(x.shape)}"
            )

        out1, _ = self.lstm1(x)            # (B, T, H1)
        out1 = self.dropout1(out1)

        out2, _ = self.lstm2(out1)         # (B, T, H2)
        out2 = self.dropout2(out2)

        if self.attention is not None:
            pooled, weights = self.attention(out2)  # (B, H2), (B, T)
            self.last_attention = weights.detach()
        else:
            pooled = out2[:, -1, :]        # (B, H2) — final timestep only
            self.last_attention = None

        if self.building_embedding is not None:
            if building_ids is None:
                # Default to "unknown" index 0 if the caller forgot to
                # supply building ids — keeps inference robust.
                building_ids = torch.zeros(
                    pooled.size(0), dtype=torch.long, device=pooled.device,
                )
            # Clamp out-of-vocabulary ids to 0 (the UNK slot).
            safe_ids = building_ids.clamp(min=0, max=self.num_buildings)
            bemb = self.building_embedding(safe_ids)  # (B, E)
            pooled = torch.cat([pooled, bemb], dim=1)

        logits = self.fc(pooled).squeeze(-1)  # (B,)
        return logits

    # Convenience -----------------------------------------------------------
    def predict_proba(
        self,
        x: torch.Tensor,
        building_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return sigmoid probabilities (eval-mode safe).

        Args:
            x: Input tensor of shape ``(B, T, F)``.
            building_ids: Optional building ids; forwarded to ``forward``.

        Returns:
            Tensor of shape ``(B,)`` with values in [0, 1].
        """
        self.eval()
        with torch.no_grad():
            return torch.sigmoid(self.forward(x, building_ids))

    def num_parameters(self) -> Tuple[int, int]:
        """Return (total, trainable) parameter counts.

        Returns:
            Tuple of ``(total_params, trainable_params)``.
        """
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    @classmethod
    def from_checkpoint(
        cls,
        ckpt: dict,
        device: Optional[torch.device] = None,
    ) -> "StackedLSTMAnomalyDetector":
        """Rebuild a model matching the architecture saved in ``ckpt``.

        Infers every shape-bearing hyperparameter directly from the
        ``state_dict`` tensor shapes so the loader is immune to older
        checkpoints that may not have recorded all config fields.

        Args:
            ckpt: Dict returned by ``torch.load`` on a ``best_model.pth``
                saved by the training loop.
            device: Optional device; defaults to CPU.

        Returns:
            A model with the checkpoint weights already loaded and
            ``eval()`` enabled.
        """
        sd = ckpt["model_state_dict"]
        n_features = int(ckpt["n_features"])
        saved_cfg = ckpt.get("config", {})

        # lstm1.weight_ih_l0: (4*H1, F)  →  H1
        h1_ih = sd["lstm1.weight_ih_l0"].shape
        lstm1_hidden = h1_ih[0] // 4

        # bidirectional?  lstm1.weight_ih_l0_reverse is present when True.
        bidirectional = "lstm1.weight_ih_l0_reverse" in sd
        dir_mult = 2 if bidirectional else 1

        # lstm2.weight_ih_l0: (4*H2, H1*dir_mult)  →  H2
        h2_ih = sd["lstm2.weight_ih_l0"].shape
        lstm2_hidden = h2_ih[0] // 4

        # fc.0.weight: (fc_hidden, H2*dir_mult + embed_dim)
        fc0_w = sd["fc.0.weight"].shape
        fc_hidden = fc0_w[0]

        # Embedding (optional).
        if "building_embedding.weight" in sd:
            emb_shape = sd["building_embedding.weight"].shape
            num_buildings = int(emb_shape[0]) - 1  # 0 is UNK
            building_embed_dim = int(emb_shape[1])
        else:
            num_buildings = 0
            building_embed_dim = 0

        use_attention = "attention.proj.weight" in sd

        model_cls_kwargs = dict(
            n_features=n_features,
            lstm1_hidden=int(lstm1_hidden),
            lstm2_hidden=int(lstm2_hidden),
            fc_hidden=int(fc_hidden),
            dropout=float(saved_cfg.get("dropout", CFG.dropout)),
            use_attention=use_attention,
            bidirectional=bidirectional,
            num_buildings=num_buildings,
            building_embed_dim=building_embed_dim,
        )
        model = cls(**model_cls_kwargs)
        model.load_state_dict(sd)
        if device is not None:
            model.to(device)
        model.eval()
        return model
