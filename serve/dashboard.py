"""Streamlit dashboard for the anomaly detector.

Launch with ``make dashboard`` (or ``streamlit run serve/dashboard.py``).
Requires ``streamlit`` — uncomment it in ``requirements.txt`` first.

The dashboard lets you:
    1. Upload a CSV matching the LEAD schema (building_id, timestamp,
       meter_reading, anomaly) or select the default data/ file.
    2. Pick a building and adjust the decision threshold on a slider.
    3. See anomaly probability vs time, flagged hours overlaid on the
       raw meter signal, and the PR curve.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

try:
    import streamlit as st
except ImportError as exc:  # pragma: no cover — optional dependency
    raise ImportError(
        "Streamlit is an optional dependency. "
        "Install it with: pip install streamlit"
    ) from exc

# Ensure the project root is importable when streamlit runs us from serve/.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CFG
from src.data_loader import load_and_merge
from src.model import StackedLSTMAnomalyDetector
from src.preprocessing import prepare_datasets


# ---------------------------------------------------------------------------
# Cached heavy loads
# ---------------------------------------------------------------------------
@st.cache_resource
def _load_model() -> Optional[StackedLSTMAnomalyDetector]:
    """Load the trained model once per session.

    Returns:
        The trained model in eval mode, or ``None`` if no checkpoint
        exists.
    """
    if not CFG.model_path.exists():
        return None
    ckpt = torch.load(CFG.model_path, map_location="cpu", weights_only=False)
    # Derive every shape from the saved state_dict so older checkpoints
    # (pre-``building_embed_dim`` / pre-``bidirectional`` flag) still load.
    return StackedLSTMAnomalyDetector.from_checkpoint(ckpt)


@st.cache_data
def _load_default_frame() -> pd.DataFrame:
    """Read the project's data directory once per session."""
    return load_and_merge(CFG.data_dir, verbose=False)


@st.cache_data(show_spinner="Running preprocessing pipeline (~30-60s)…")
def _prepare_pipeline_v2(expected_n_features: int) -> Dict[str, object]:
    """Run the exact training-time preprocessing pipeline once per session.

    The version suffix and ``expected_n_features`` arg are part of the
    cache key — bumping either invalidates the cache, which is what we
    want when the feature set or model changes.

    Returns a dict bundling the concatenated scaled frame (train+val+test,
    chronological per-building), the canonical feature_cols list, and the
    building_id_map — everything the dashboard needs to present correctly
    scaled features to the model.
    """
    df_raw = load_and_merge(CFG.data_dir, verbose=False)
    train_ds, val_ds, test_ds, split = prepare_datasets(df_raw, verbose=False)
    if len(split.feature_cols) != expected_n_features:
        raise RuntimeError(
            f"Pipeline produced {len(split.feature_cols)} features but the "
            f"trained model expects {expected_n_features}. "
            f"feature_cols: {split.feature_cols}"
        )
    # Stitch the three scaled splits back into one chronological frame.
    # Ordering: train | val | test (matches per-building timeline order).
    scaled = pd.concat(
        [split.train_df, split.val_df, split.test_df],
        ignore_index=True,
    )
    scaled = scaled.sort_values(
        ["building_id", "timestamp"], kind="mergesort"
    ).reset_index(drop=True)
    return {
        "scaled": scaled,
        "feature_cols": list(split.feature_cols),
        "building_id_map": dict(split.building_id_map),
    }


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
def _windowed_scores(
    model: StackedLSTMAnomalyDetector,
    feats: np.ndarray,
    window_size: int,
    building_id: Optional[int] = None,
) -> np.ndarray:
    """Score a contiguous feature matrix with a sliding window.

    Args:
        model: Trained model.
        feats: (T, F) feature matrix.
        window_size: Number of hours per window.
        building_id: Encoded (1-based) building id. If ``None`` or the
            model has no embedding, scoring ignores it.

    Returns:
        Array of shape (T - window_size + 1,) with sigmoid probabilities.
        The i-th entry corresponds to the window ending at row
        ``i + window_size - 1``.
    """
    if len(feats) < window_size:
        return np.zeros(0, dtype=np.float32)
    windows = np.stack(
        [feats[i : i + window_size] for i in range(len(feats) - window_size + 1)]
    )
    tensor = torch.from_numpy(windows.astype(np.float32))
    with torch.no_grad():
        if model.num_buildings > 0 and building_id is not None:
            bids = torch.full(
                (tensor.size(0),), int(building_id), dtype=torch.long,
            )
            return torch.sigmoid(model(tensor, bids)).cpu().numpy()
        return torch.sigmoid(model(tensor)).cpu().numpy()


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Grid Anomaly Detection",
    layout="wide",
)
st.title("Smart Grid Anomaly Detection")
st.caption(
    "Stacked LSTM on the LEAD dataset — adjust the threshold to trade "
    "precision against recall (safety)."
)

model = _load_model()
if model is None:
    st.error(
        f"No trained model found at {CFG.model_path}. "
        "Run `python main.py` first to produce a checkpoint."
    )
    st.stop()

# --- Sidebar controls ---
# Read the model's expected feature count straight from the LSTM weights
# so it stays in lock-step with the trained checkpoint.
expected_n_features = int(model.lstm1.weight_ih_l0.shape[1])

try:
    pipeline = _prepare_pipeline_v2(expected_n_features)
except RuntimeError as exc:
    # Most likely cause: pipeline produced a different feature count than
    # the trained model expects. Surface the error clearly and offer a
    # one-click cache-clear so the user can recover without restarting.
    st.error(str(exc))
    if st.button("Clear preprocessing cache and retry"):
        st.cache_data.clear()
        st.rerun()
    st.stop()

scaled = pipeline["scaled"]
feature_cols: list = pipeline["feature_cols"]
bid_map: dict = pipeline["building_id_map"]
raw_frame = _load_default_frame()
building_ids = sorted(scaled["building_id"].unique().tolist())

with st.sidebar:
    st.header("Controls")
    building = st.selectbox("Building", building_ids)
    threshold = st.slider(
        "Decision threshold",
        min_value=0.0, max_value=1.0,
        value=CFG.classification_threshold, step=0.01,
    )

# --- Processing ---
group = scaled[scaled["building_id"] == building].sort_values("timestamp")
# Raw meter reading for the chart (pre-scaling, from the original frame).
raw_group = (
    raw_frame[raw_frame["building_id"] == building]
    .sort_values("timestamp")
    .set_index("timestamp")
)
feats = group[feature_cols].to_numpy(dtype=np.float32)

if feats.shape[1] != expected_n_features:
    st.error(
        f"Feature mismatch: dashboard produced {feats.shape[1]} channels "
        f"but the model expects {expected_n_features}. "
        f"Resolved feature_cols ({len(feature_cols)}): {feature_cols}"
    )
    if st.button("Clear cache and retry"):
        st.cache_data.clear()
        st.rerun()
    st.stop()

encoded_bid = bid_map.get(int(building), 0)  # 0 = UNK if not in train
probs = _windowed_scores(model, feats, CFG.window_size, encoded_bid)

# Align the per-window outputs with the row AT THE END of each window.
ts = group["timestamp"].to_numpy()[CFG.window_size - 1 :]
aligned_meter = (
    raw_group["meter_reading"].reindex(ts).ffill().to_numpy()
)
aligned_label = group["anomaly"].to_numpy()[CFG.window_size - 1 :]
flags = probs >= threshold

# --- Top summary ---
col1, col2, col3 = st.columns(3)
col1.metric("Windows scored", f"{len(probs):,}")
col2.metric("Predicted anomalies", f"{int(flags.sum()):,}")
col3.metric("True anomalies", f"{int(aligned_label.sum()):,}")

# --- Main plot: meter reading with anomaly overlay ---
st.subheader(f"Meter reading — building {building}")
plot_df = pd.DataFrame({
    "timestamp": ts,
    "meter_reading": aligned_meter,
    "probability": probs,
    "flag": flags.astype(int),
    "truth": aligned_label.astype(int),
}).set_index("timestamp")

st.line_chart(plot_df[["meter_reading"]], height=240)
st.line_chart(plot_df[["probability"]], height=180)

# --- Flagged hour table ---
st.subheader("Flagged hours")
flagged = plot_df[plot_df["flag"] == 1].reset_index()[
    ["timestamp", "meter_reading", "probability", "truth"]
]
st.dataframe(flagged.head(200), use_container_width=True)

# --- Static artefact gallery ---
st.subheader("Training artefacts")
col_a, col_b, col_c = st.columns(3)
for col, name, cap in [
    (col_a, "loss_curve.png", "Training curve"),
    (col_b, "pr_curve.png", "PR curve"),
    (col_c, "confusion_matrix.png", "Confusion matrix"),
]:
    p = CFG.output_dir / name
    if p.exists():
        col.image(str(p), caption=cap, use_container_width=True)
