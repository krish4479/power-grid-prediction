"""FastAPI inference service for the trained anomaly detector.

Endpoints:
    GET  /health           → liveness probe + model metadata
    POST /predict          → score a single 24h window
    POST /predict/batch    → score many windows in one request

Start with ``make serve`` (or ``python -m uvicorn serve.app:app
--host 0.0.0.0 --port 8000``). Requires ``fastapi`` and ``uvicorn`` —
uncomment them in ``requirements.txt`` first.

Expected payload shape for ``/predict``::

    {
        "window": [[0.1, 0.2, ...], [...], ...],   # 24 rows × F columns
        "threshold": 0.5                           # optional
    }
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional  # noqa: F401  (Optional used in Pydantic)

import numpy as np
import torch

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover — optional dependency
    raise ImportError(
        "FastAPI is an optional dependency. "
        "Install it with: pip install fastapi uvicorn"
    ) from exc

from src.config import CFG
from src.model import StackedLSTMAnomalyDetector


# ---------------------------------------------------------------------------
# Model loading (done once at startup)
# ---------------------------------------------------------------------------
_MODEL: Optional[StackedLSTMAnomalyDetector] = None
_N_FEATURES: Optional[int] = None
_DEVICE = torch.device("cpu")   # serving on CPU is nearly always right


def _load_model(model_path: Path = CFG.model_path) -> StackedLSTMAnomalyDetector:
    """Load the saved checkpoint and return an eval-mode model.

    Args:
        model_path: Path to ``best_model.pth``.

    Returns:
        The loaded model, ready for inference.
    """
    global _N_FEATURES
    if not model_path.exists():
        raise FileNotFoundError(
            f"No checkpoint at {model_path}. "
            "Run `python main.py` first to train the model."
        )
    ckpt = torch.load(model_path, map_location=_DEVICE, weights_only=False)
    _N_FEATURES = int(ckpt["n_features"])
    return StackedLSTMAnomalyDetector.from_checkpoint(ckpt, device=_DEVICE)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    """Single-window prediction request body."""

    window: List[List[float]] = Field(
        ...,
        description="2D array shaped (window_size, n_features). Must match "
                    "the training window_size and feature ordering.",
    )
    building_id: Optional[int] = Field(
        default=None,
        description="Encoded building id (1..N). 0 or omitted = UNK.",
    )
    threshold: float = Field(
        default=CFG.classification_threshold,
        ge=0.0, le=1.0,
        description="Decision threshold on the sigmoid probability.",
    )


class PredictResponse(BaseModel):
    """Single-window prediction response."""

    probability: float
    is_anomaly: bool
    threshold: float


class BatchPredictRequest(BaseModel):
    """Batch prediction request body."""

    windows: List[List[List[float]]] = Field(
        ...,
        description="3D array (batch, window_size, n_features).",
    )
    building_ids: Optional[List[int]] = Field(
        default=None,
        description="Optional per-window encoded building ids. 0 = UNK.",
    )
    threshold: float = Field(
        default=CFG.classification_threshold, ge=0.0, le=1.0,
    )


class BatchPredictResponse(BaseModel):
    """Batch prediction response."""

    probabilities: List[float]
    flags: List[bool]
    threshold: float


# ---------------------------------------------------------------------------
# App + routes
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Smart Grid Anomaly Detection API",
    description="Serve the stacked-LSTM LEAD anomaly detector over HTTP.",
    version="1.0.0",
)


@app.on_event("startup")
def _on_startup() -> None:
    """Load the model once at process start."""
    global _MODEL
    _MODEL = _load_model()


@app.get("/health")
def health() -> dict:
    """Liveness probe + model metadata.

    Returns:
        Dict with model-loaded flag, feature count, and window size.
    """
    return {
        "status": "ok" if _MODEL is not None else "no_model",
        "n_features": _N_FEATURES,
        "window_size": CFG.window_size,
        "threshold_default": CFG.classification_threshold,
        "use_attention": CFG.use_attention,
    }


def _score(
    x: np.ndarray,
    building_ids: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Run the model on a float32 ``(B, T, F)`` array and return probs.

    Args:
        x: numpy array shaped (batch, window, features).
        building_ids: Optional ``(batch,)`` array of encoded building ids;
            forwarded to the model's embedding layer if present.

    Returns:
        Array of shape (batch,) with sigmoid probabilities.
    """
    if _MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    tensor = torch.from_numpy(x).to(_DEVICE)
    bids = None
    if building_ids is not None and _MODEL.num_buildings > 0:
        bids = torch.from_numpy(
            np.asarray(building_ids, dtype=np.int64)
        ).to(_DEVICE)
    with torch.no_grad():
        logits = _MODEL(tensor, bids) if bids is not None else _MODEL(tensor)
        probs = torch.sigmoid(logits).cpu().numpy()
    return probs


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Score a single 24-hour window.

    Args:
        req: Validated request body.

    Returns:
        Probability + binary flag at the given threshold.
    """
    x = np.asarray(req.window, dtype=np.float32)
    if x.ndim != 2:
        raise HTTPException(400, "window must be a 2D array (T, F).")
    if x.shape[0] != CFG.window_size:
        raise HTTPException(
            400,
            f"window_size mismatch: expected {CFG.window_size}, got {x.shape[0]}",
        )
    if _N_FEATURES is not None and x.shape[1] != _N_FEATURES:
        raise HTTPException(
            400,
            f"n_features mismatch: expected {_N_FEATURES}, got {x.shape[1]}",
        )

    bids = (
        np.asarray([int(req.building_id)], dtype=np.int64)
        if req.building_id is not None else None
    )
    prob = float(_score(x[None, ...], bids)[0])
    return PredictResponse(
        probability=prob,
        is_anomaly=prob >= req.threshold,
        threshold=req.threshold,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    """Score a batch of windows in a single call.

    Args:
        req: Validated request body.

    Returns:
        Probabilities + flags for every window.
    """
    x = np.asarray(req.windows, dtype=np.float32)
    if x.ndim != 3:
        raise HTTPException(400, "windows must be a 3D array (B, T, F).")
    if x.shape[1] != CFG.window_size:
        raise HTTPException(
            400,
            f"window_size mismatch: expected {CFG.window_size}, got {x.shape[1]}",
        )
    if _N_FEATURES is not None and x.shape[2] != _N_FEATURES:
        raise HTTPException(
            400,
            f"n_features mismatch: expected {_N_FEATURES}, got {x.shape[2]}",
        )

    bids = (
        np.asarray(req.building_ids, dtype=np.int64)
        if req.building_ids is not None else None
    )
    if bids is not None and len(bids) != x.shape[0]:
        raise HTTPException(
            400,
            f"building_ids length {len(bids)} does not match batch size {x.shape[0]}",
        )
    probs = _score(x, bids)
    flags = (probs >= req.threshold).tolist()
    return BatchPredictResponse(
        probabilities=probs.tolist(),
        flags=flags,
        threshold=req.threshold,
    )
