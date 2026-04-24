"""Phase 2 — Real-time simulation & preprocessing for LEAD.

Responsibilities:

1. **NaN killer** — forward-/back-fill time-series gaps within each
   ``building_id`` group and drop columns whose missingness exceeds
   ``CFG.missing_drop_thresh``.
2. **RobustScaler** — median / IQR scaling fit on the training split only
   (no leakage) and applied to both splits.
3. **Sliding window generator** — a PyTorch ``Dataset`` that emits
   ``(window_size, n_features)`` tensors with the label taken from the
   final timestep of each window.  Windows are produced chronologically
   per building so temporal order is never broken.
4. **Chronological split** — 80 / 20 train/test split *within each
   building's timeline*, not a random row-level split.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import RobustScaler
from torch.utils.data import Dataset

from .config import CFG


# ---------------------------------------------------------------------------
# 0. Feature engineering
# ---------------------------------------------------------------------------
def engineer_features(
    df: pd.DataFrame,
    rolling_window: int = 24,
    verbose: bool = True,
) -> pd.DataFrame:
    """Enrich the LEAD frame with cyclic time + rolling-stat features.

    Why this matters: the GitHub LEAD release only ships ``meter_reading``.
    One feature channel is almost nothing for a temporal classifier.
    Adding cyclic calendar features and per-building rolling statistics
    multiplies the information available to the LSTM without requiring
    any external data.

    Features added (all numeric, safe for :class:`RobustScaler`):

    * Cyclic calendar encodings from ``timestamp``:
        ``hour_sin / hour_cos``, ``dow_sin / dow_cos``,
        ``month_sin / month_cos``, ``is_weekend``.
    * Per-building rolling statistics over ``meter_reading``
      (window = ``rolling_window`` hours, computed groupwise so no
      cross-building leakage):
        ``meter_roll_mean``, ``meter_roll_std``, ``meter_roll_max``,
        ``meter_deviation`` — the z-score of the current hour vs its
        24h local history; a very strong anomaly signal.

    Rolling computations produce NaNs for the first ``rolling_window``
    rows of each building; these are cleaned up by the existing
    :func:`kill_nans` step downstream.

    Args:
        df: Merged LEAD DataFrame containing ``building_id``, ``timestamp``,
            and ``meter_reading``.
        rolling_window: Rolling-window size in hours for the statistics.
        verbose: Log added column count.

    Returns:
        A new DataFrame with the engineered columns appended.
    """
    df = df.copy()
    added: List[str] = []

    # --- Cyclic calendar features ---
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        hours = ts.dt.hour.to_numpy()
        dows = ts.dt.dayofweek.to_numpy()
        months = ts.dt.month.to_numpy()

        df["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
        df["dow_sin"] = np.sin(2 * np.pi * dows / 7.0)
        df["dow_cos"] = np.cos(2 * np.pi * dows / 7.0)
        df["month_sin"] = np.sin(2 * np.pi * (months - 1) / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * (months - 1) / 12.0)
        df["is_weekend"] = (dows >= 5).astype(np.float32)
        added += [
            "hour_sin", "hour_cos", "dow_sin", "dow_cos",
            "month_sin", "month_cos", "is_weekend",
        ]

    # --- Per-building rolling statistics over meter_reading ---
    if "meter_reading" in df.columns and "building_id" in df.columns:
        grp = df.groupby("building_id", sort=False)["meter_reading"]
        rolling = grp.rolling(window=rolling_window, min_periods=1)
        roll_mean = rolling.mean().reset_index(level=0, drop=True)
        roll_std = rolling.std().reset_index(level=0, drop=True)
        roll_max = rolling.max().reset_index(level=0, drop=True)

        df["meter_roll_mean"] = roll_mean.to_numpy()
        df["meter_roll_std"] = roll_std.to_numpy()
        df["meter_roll_max"] = roll_max.to_numpy()
        eps = 1e-6
        df["meter_deviation"] = (
            (df["meter_reading"] - df["meter_roll_mean"])
            / (df["meter_roll_std"].fillna(0.0) + eps)
        )
        added += [
            "meter_roll_mean", "meter_roll_std", "meter_roll_max",
            "meter_deviation",
        ]

        # --- Lag features: same-hour yesterday / last week, and deltas ---
        # These give the LSTM explicit temporal comparison anchors. "This
        # hour vs same hour last Tuesday" is a much stronger anomaly signal
        # than rolling means alone. Shifts are groupwise so no cross-
        # building leakage.
        lag_grp = df.groupby("building_id", sort=False)["meter_reading"]
        df["meter_lag_1h"] = lag_grp.shift(1).to_numpy()
        df["meter_lag_24h"] = lag_grp.shift(24).to_numpy()
        df["meter_lag_168h"] = lag_grp.shift(168).to_numpy()  # same hour last week
        df["meter_diff_24h"] = df["meter_reading"] - df["meter_lag_24h"]
        df["meter_diff_168h"] = df["meter_reading"] - df["meter_lag_168h"]
        added += [
            "meter_lag_1h", "meter_lag_24h", "meter_lag_168h",
            "meter_diff_24h", "meter_diff_168h",
        ]

        # --- Per-building z-score over the whole visible history ---
        # Makes meter_reading comparable across buildings of very
        # different scales. Uses median/IQR (robust), mirroring how the
        # global RobustScaler operates, but localised to each building.
        bmed = grp.transform("median")
        bq1 = grp.transform(lambda s: s.quantile(0.25))
        bq3 = grp.transform(lambda s: s.quantile(0.75))
        iqr = (bq3 - bq1).replace(0, np.nan)
        df["meter_zscore_building"] = (
            (df["meter_reading"] - bmed) / (iqr + eps)
        )
        added.append("meter_zscore_building")

    if verbose:
        print(f"[features] Added {len(added)} engineered columns: {added}")
    return df


# ---------------------------------------------------------------------------
# 1. NaN killer
# ---------------------------------------------------------------------------
def kill_nans(
    df: pd.DataFrame,
    drop_threshold: float = CFG.missing_drop_thresh,
    verbose: bool = True,
) -> pd.DataFrame:
    """Fill and prune missing values in the merged LEAD DataFrame.

    Steps:
        1. Drop any column whose fraction of NaN exceeds ``drop_threshold``.
        2. Forward-fill then back-fill within each ``building_id`` group —
           this is the canonical strategy for hourly meter data.
        3. As a last resort, fill remaining NaNs with column medians.

    Args:
        df: Merged LEAD DataFrame (output of ``load_and_merge``).
        drop_threshold: Fraction of missing values above which a column is
            discarded entirely.
        verbose: When True, log the NaN accounting.

    Returns:
        DataFrame with no remaining NaNs and high-missingness columns
        removed.
    """
    before = int(df.isna().sum().sum())

    # 1. Drop high-missingness columns (never drop required keys / label).
    protected = {"building_id", "timestamp", "anomaly"}
    keep_mask = df.isna().mean() <= drop_threshold
    keep_cols = [c for c in df.columns if c in protected or keep_mask.get(c, True)]
    dropped = [c for c in df.columns if c not in keep_cols]
    df = df[keep_cols].copy()

    # 2. Group-wise ffill / bfill. We must not mix buildings, so we group
    #    then transform rather than a naive ``.fillna(method='ffill')`` on
    #    the whole frame.
    feature_cols = [c for c in df.columns if c not in protected]
    if feature_cols:
        df[feature_cols] = (
            df.groupby("building_id", sort=False)[feature_cols]
              .transform(lambda s: s.ffill().bfill())
        )

    # 3. Column medians as a final safety net (e.g. buildings with zero
    #    weather observations at all).
    for col in feature_cols:
        if df[col].isna().any():
            median = df[col].median()
            df[col] = df[col].fillna(median if pd.notna(median) else 0.0)

    after = int(df.isna().sum().sum())
    if verbose:
        print(
            f"[nan-killer] Removed {before - after} NaN cells "
            f"(before={before}, after={after}). "
            f"Dropped columns: {dropped or 'none'}"
        )
    return df


# ---------------------------------------------------------------------------
# 2. Chronological split + RobustScaler
# ---------------------------------------------------------------------------
@dataclass
class SplitData:
    """Container for the train / val / test split after scaling.

    Attributes:
        train_df: Training portion (chronological, scaled).
        val_df: Validation portion — carved from the tail of train so that
            threshold selection cannot leak from the test split.
        test_df: Test portion (chronological, scaled).
        feature_cols: Ordered list of feature column names.
        scaler: Fitted :class:`sklearn.preprocessing.RobustScaler`.
        building_id_map: Mapping from raw building_id to the 1-indexed
            contiguous ID used for the embedding. Built from the *train*
            split only so validation/test leakage is impossible.
    """

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_cols: List[str]
    scaler: RobustScaler
    building_id_map: dict = field(default_factory=dict)

    @property
    def num_buildings(self) -> int:
        """Number of distinct training-time buildings (== embedding vocab)."""
        return len(self.building_id_map)


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = CFG.train_split,
    val_ratio: float = CFG.val_split,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split each building's timeline chronologically into train/val/test.

    Layout per building (strictly ordered in time):

        [  train  |  val  |  test  ]
           ratio    ratio   1 - train_ratio - val_ratio

    A naive ``train_test_split`` is catastrophic for time-series because it
    leaks future information into training; likewise, picking a classifier
    threshold on the test set leaks evaluation information into the model
    selection step. The val slice fixes both.

    Args:
        df: DataFrame already sorted by (building_id, timestamp).
        train_ratio: Fraction of each building's timeline used for training.
        val_ratio: Fraction used for validation (threshold tuning).

    Returns:
        Tuple ``(train_df, val_df, test_df)`` — all chronological.
    """
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1.0")

    train_parts: List[pd.DataFrame] = []
    val_parts: List[pd.DataFrame] = []
    test_parts: List[pd.DataFrame] = []

    for _, group in df.groupby("building_id", sort=False):
        n = len(group)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        # Degenerate buildings (too short): keep them in train only.
        if train_end <= 0 or val_end >= n:
            train_parts.append(group)
            continue

        train_parts.append(group.iloc[:train_end])
        val_parts.append(group.iloc[train_end:val_end])
        test_parts.append(group.iloc[val_end:])

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else df.iloc[0:0]
    val_df = pd.concat(val_parts, ignore_index=True) if val_parts else df.iloc[0:0]
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else df.iloc[0:0]
    return train_df, val_df, test_df


def scale_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    verbose: bool = True,
) -> SplitData:
    """Fit RobustScaler on train features, transform all three splits.

    Args:
        train_df: Chronological training split (pre-scaled).
        val_df: Chronological validation split (pre-scaled).
        test_df: Chronological test split (pre-scaled).
        verbose: Log the feature columns selected for scaling.

    Returns:
        A :class:`SplitData` bundle with the fitted scaler attached.
    """
    non_features = set(CFG.non_feature_columns)

    # Only scale *numeric* feature columns. Non-numerics (e.g. meter,
    # primary_use) would need separate encoding; for a first pass we
    # simply drop them from the feature set.
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in non_features]

    scaler = RobustScaler()
    train_scaled = train_df.copy()
    val_scaled = val_df.copy()
    test_scaled = test_df.copy()

    if feature_cols:
        scaler.fit(train_scaled[feature_cols].values)
        train_scaled[feature_cols] = scaler.transform(
            train_scaled[feature_cols].values
        )
        if len(val_scaled):
            val_scaled[feature_cols] = scaler.transform(
                val_scaled[feature_cols].values
            )
        if len(test_scaled):
            test_scaled[feature_cols] = scaler.transform(
                test_scaled[feature_cols].values
            )

    if verbose:
        print(f"[scaler] Fitted RobustScaler on {len(feature_cols)} features: "
              f"{feature_cols}")

    return SplitData(
        train_df=train_scaled,
        val_df=val_scaled,
        test_df=test_scaled,
        feature_cols=feature_cols,
        scaler=scaler,
    )


# ---------------------------------------------------------------------------
# 3. Sliding window dataset
# ---------------------------------------------------------------------------
class SlidingWindowDataset(Dataset):
    """PyTorch Dataset producing 24-hour sliding-window tensors.

    Each sample is a ``(window_size, n_features)`` tensor; its label is the
    anomaly flag at the **final** timestep of that window, i.e. the model
    answers "given the last 24 hours of multivariate history, is the
    current hour anomalous?".

    Windows never span two buildings: if a building only has fewer than
    ``window_size`` rows, it contributes no windows at all.

    Args:
        df: Scaled DataFrame (train or test split) containing
            ``building_id``, the label column, and feature columns.
        feature_cols: Ordered list of feature column names.
        window_size: Number of timesteps per window.
        stride: Step between consecutive window start positions.
        label_col: Name of the binary label column.

    Attributes:
        windows: List of ``np.ndarray`` feature matrices, one per window.
        labels: Array of int labels (0 / 1), one per window.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        window_size: int = CFG.window_size,
        stride: int = CFG.stride,
        label_col: str = "anomaly",
        building_id_map: Optional[dict] = None,
    ) -> None:
        super().__init__()
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if stride <= 0:
            raise ValueError("stride must be positive")

        self.window_size = window_size
        self.stride = stride
        self.feature_cols = list(feature_cols)
        self.building_id_map = building_id_map or {}

        windows: List[np.ndarray] = []
        labels: List[int] = []
        raw_ids: List[int] = []
        encoded_ids: List[int] = []

        for bid, group in df.groupby("building_id", sort=False):
            n = len(group)
            if n < window_size:
                continue
            feats = group[self.feature_cols].to_numpy(dtype=np.float32)
            lbls = group[label_col].to_numpy(dtype=np.int64)
            raw_bid = int(bid)
            # Map to embedding-friendly contiguous index, or 0 (UNK) if
            # this building wasn't in the train split.
            enc_bid = int(self.building_id_map.get(raw_bid, 0))

            # Starting indices of windows within this building's timeline.
            for start in range(0, n - window_size + 1, stride):
                end = start + window_size
                windows.append(feats[start:end])
                labels.append(int(lbls[end - 1]))
                raw_ids.append(raw_bid)
                encoded_ids.append(enc_bid)

        if not windows:
            # Empty dataset is still valid (e.g. when the test split is tiny).
            self._features = np.empty((0, window_size, len(feature_cols)),
                                      dtype=np.float32)
            self._labels = np.empty((0,), dtype=np.int64)
            self._building_ids = np.empty((0,), dtype=np.int64)
            self._encoded_building_ids = np.empty((0,), dtype=np.int64)
        else:
            self._features = np.stack(windows).astype(np.float32)
            self._labels = np.asarray(labels, dtype=np.int64)
            self._building_ids = np.asarray(raw_ids, dtype=np.int64)
            self._encoded_building_ids = np.asarray(encoded_ids, dtype=np.int64)

    # PyTorch interface -----------------------------------------------------
    def __len__(self) -> int:
        return int(self._features.shape[0])

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(features, encoded_building_id, label)`` for a window.

        The encoded_building_id is the contiguous 1-indexed ID (0 = UNK)
        used for the embedding lookup. The *raw* building ID is still
        available via :attr:`building_ids` for per-building reporting.
        """
        x = torch.from_numpy(self._features[idx])  # (T, F)
        b = torch.tensor(self._encoded_building_ids[idx], dtype=torch.long)
        y = torch.tensor(self._labels[idx], dtype=torch.float32)
        return x, b, y

    # Convenience -----------------------------------------------------------
    @property
    def n_features(self) -> int:
        """Number of feature channels (F in (T, F))."""
        return int(self._features.shape[2]) if len(self) else len(self.feature_cols)

    @property
    def positive_count(self) -> int:
        """Number of positive (anomalous) labels in this dataset."""
        return int(self._labels.sum())

    @property
    def negative_count(self) -> int:
        """Number of negative labels in this dataset."""
        return int(len(self) - self.positive_count)

    @property
    def building_ids(self) -> np.ndarray:
        """Raw per-window building_id (parallel to ``__getitem__`` ordering)."""
        return self._building_ids

    @property
    def encoded_building_ids(self) -> np.ndarray:
        """Encoded per-window building IDs (0 = UNK, 1..N known)."""
        return self._encoded_building_ids


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def prepare_datasets(
    df: pd.DataFrame,
    verbose: bool = True,
) -> Tuple[
    SlidingWindowDataset,
    SlidingWindowDataset,
    SlidingWindowDataset,
    SplitData,
]:
    """Run the full Phase-2 preprocessing pipeline.

    Ordering (deliberately):

        1. ``engineer_features``  — add columns BEFORE killing NaNs so that
           the rolling-window warm-up NaNs get cleaned by the same pass.
        2. ``kill_nans``          — forward/back-fill, drop high-missing cols.
        3. ``chronological_split``— per-building train | val | test.
        4. ``scale_features``     — RobustScaler fit on train only.
        5. Build :class:`SlidingWindowDataset` for each split.

    Args:
        df: Merged LEAD DataFrame from :func:`data_loader.load_and_merge`.
        verbose: Forwards logging toggle into each sub-step.

    Returns:
        Tuple of ``(train_ds, val_ds, test_ds, split_data)``.
    """
    if CFG.enable_feature_engineering:
        df = engineer_features(df, verbose=verbose)

    df = kill_nans(df, verbose=verbose)
    train_df, val_df, test_df = chronological_split(df)
    if verbose:
        print(
            f"[split] Train rows: {len(train_df)} | "
            f"Val rows: {len(val_df)} | "
            f"Test rows: {len(test_df)}"
        )

    split = scale_features(train_df, val_df, test_df, verbose=verbose)

    # Build a train-only building_id encoder. Index 0 is reserved for
    # unknown / unseen buildings; known buildings get 1..N in sorted order.
    train_ids = sorted(int(b) for b in split.train_df["building_id"].unique())
    split.building_id_map = {bid: i + 1 for i, bid in enumerate(train_ids)}
    if verbose:
        print(f"[bid-encoder] {len(train_ids)} train buildings -> "
              f"embedding vocab {len(split.building_id_map) + 1} (incl. UNK)")

    train_ds = SlidingWindowDataset(
        split.train_df, split.feature_cols,
        building_id_map=split.building_id_map,
    )
    val_ds = SlidingWindowDataset(
        split.val_df, split.feature_cols,
        building_id_map=split.building_id_map,
    )
    test_ds = SlidingWindowDataset(
        split.test_df, split.feature_cols,
        building_id_map=split.building_id_map,
    )

    if verbose:
        print(
            f"[windows] Train: {len(train_ds)} ({train_ds.positive_count} pos) | "
            f"Val: {len(val_ds)} ({val_ds.positive_count} pos) | "
            f"Test: {len(test_ds)} ({test_ds.positive_count} pos)"
        )
    return train_ds, val_ds, test_ds, split
