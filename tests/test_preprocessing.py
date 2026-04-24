"""Tests for src/preprocessing.py — the most leakage-prone module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    SlidingWindowDataset,
    chronological_split,
    engineer_features,
    kill_nans,
    scale_features,
)


def test_kill_nans_fills_within_building(synthetic_frame: pd.DataFrame) -> None:
    """After kill_nans, no feature columns should have NaN values left."""
    cleaned = kill_nans(synthetic_frame.copy(), verbose=False)
    assert cleaned.isna().sum().sum() == 0
    # Same row count preserved.
    assert len(cleaned) == len(synthetic_frame)


def test_kill_nans_drops_high_missingness() -> None:
    """Columns with >40% NaN must be dropped entirely."""
    df = pd.DataFrame({
        "building_id": [0, 0, 0, 0, 0],
        "timestamp": pd.date_range("2016-01-01", periods=5, freq="h"),
        "meter_reading": [1.0, 2.0, 3.0, 4.0, 5.0],
        "bad_col": [np.nan, np.nan, np.nan, np.nan, 1.0],  # 80% NaN
        "anomaly": [0, 0, 0, 0, 0],
    })
    cleaned = kill_nans(df, drop_threshold=0.40, verbose=False)
    assert "bad_col" not in cleaned.columns
    assert "meter_reading" in cleaned.columns


def test_engineer_features_adds_expected_columns(synthetic_frame: pd.DataFrame) -> None:
    """engineer_features should add cyclic-time, rolling, lag, z-score channels."""
    enriched = engineer_features(synthetic_frame.copy(), verbose=False)
    expected = {
        # cyclic calendar
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "month_sin", "month_cos", "is_weekend",
        # rolling stats
        "meter_roll_mean", "meter_roll_std", "meter_roll_max",
        "meter_deviation",
        # lag + diff features
        "meter_lag_1h", "meter_lag_24h", "meter_lag_168h",
        "meter_diff_24h", "meter_diff_168h",
        # per-building z-score
        "meter_zscore_building",
    }
    assert expected.issubset(set(enriched.columns))
    # Cyclic features must lie in [-1, 1].
    for col in ("hour_sin", "hour_cos", "dow_sin", "dow_cos",
                "month_sin", "month_cos"):
        assert enriched[col].between(-1.0, 1.0).all()


def test_lag_features_do_not_leak_across_buildings() -> None:
    """meter_lag_24h at row 0 of a building must be NaN, not leak from previous building."""
    a = pd.DataFrame({
        "building_id": [0] * 30,
        "timestamp": pd.date_range("2016-01-01", periods=30, freq="h"),
        "meter_reading": np.arange(30, dtype=float),
        "anomaly": np.zeros(30, dtype=int),
    })
    b = pd.DataFrame({
        "building_id": [1] * 30,
        "timestamp": pd.date_range("2016-02-01", periods=30, freq="h"),
        "meter_reading": np.arange(1000, 1030, dtype=float),
        "anomaly": np.zeros(30, dtype=int),
    })
    df = pd.concat([a, b], ignore_index=True)
    enriched = engineer_features(df, verbose=False)
    # First row of building 1 must have NaN lags — lag must not leak
    # values from the last rows of building 0.
    bid1_first = enriched[enriched["building_id"] == 1].iloc[0]
    assert pd.isna(bid1_first["meter_lag_1h"])
    assert pd.isna(bid1_first["meter_lag_24h"])


def test_chronological_split_is_time_ordered(synthetic_frame: pd.DataFrame) -> None:
    """Split must preserve per-building chronological order across splits."""
    df = synthetic_frame.sort_values(["building_id", "timestamp"]).reset_index(drop=True)
    train, val, test = chronological_split(df, train_ratio=0.6, val_ratio=0.2)
    for bid in df["building_id"].unique():
        t = train.loc[train["building_id"] == bid, "timestamp"]
        v = val.loc[val["building_id"] == bid, "timestamp"]
        s = test.loc[test["building_id"] == bid, "timestamp"]
        # train < val < test in time.
        assert len(t) == 0 or len(v) == 0 or t.max() <= v.min()
        assert len(v) == 0 or len(s) == 0 or v.max() <= s.min()


def test_chronological_split_sizes(synthetic_frame: pd.DataFrame) -> None:
    """Split proportions should match (within rounding) per building."""
    train, val, test = chronological_split(synthetic_frame, train_ratio=0.6, val_ratio=0.2)
    total = len(synthetic_frame)
    assert abs(len(train) / total - 0.6) < 0.05
    assert abs(len(val) / total - 0.2) < 0.05
    assert abs(len(test) / total - 0.2) < 0.05


def test_scaler_is_fit_on_train_only(synthetic_frame: pd.DataFrame) -> None:
    """The scaler must be fit with train statistics, not val/test."""
    df = kill_nans(synthetic_frame.copy(), verbose=False)
    train, val, test = chronological_split(df, train_ratio=0.6, val_ratio=0.2)
    split = scale_features(train, val, test, verbose=False)

    # Train median of each scaled column should be ~0 (RobustScaler subtracts
    # the training median). Test medians will usually not be 0 if the
    # scaler were leaked, so this is a directional check.
    for col in split.feature_cols:
        train_median = float(split.train_df[col].median())
        assert abs(train_median) < 1e-6, f"{col} train median not ~0"


def test_sliding_window_label_comes_from_last_timestep() -> None:
    """Window label should equal the anomaly flag at its final row."""
    n = 30
    df = pd.DataFrame({
        "building_id": np.zeros(n, dtype=int),
        "timestamp": pd.date_range("2016-01-01", periods=n, freq="h"),
        "meter_reading": np.arange(n, dtype=float),
        "anomaly": np.zeros(n, dtype=int),
    })
    df.loc[23, "anomaly"] = 1  # anomaly at hour 23
    ds = SlidingWindowDataset(df, feature_cols=["meter_reading"], window_size=24, stride=1)
    # First window covers hours 0..23 (inclusive); label is anomaly[23] = 1.
    _, _, y0 = ds[0]
    assert int(y0.item()) == 1
    # Second window covers 1..24; label should be anomaly[24] = 0.
    _, _, y1 = ds[1]
    assert int(y1.item()) == 0


def test_sliding_window_shape_is_3d() -> None:
    """Windows must be shaped (window_size, n_features)."""
    n = 50
    df = pd.DataFrame({
        "building_id": np.zeros(n, dtype=int),
        "timestamp": pd.date_range("2016-01-01", periods=n, freq="h"),
        "meter_reading": np.arange(n, dtype=float),
        "air_temperature": np.arange(n, dtype=float) * 0.5,
        "anomaly": np.zeros(n, dtype=int),
    })
    ds = SlidingWindowDataset(
        df, feature_cols=["meter_reading", "air_temperature"],
        window_size=10, stride=1,
    )
    x, _, _ = ds[0]
    assert tuple(x.shape) == (10, 2)


def test_sliding_window_encodes_building_id() -> None:
    """With a building_id_map, __getitem__ returns encoded ids; raw ids
    are still accessible via the building_ids property."""
    n = 30
    df = pd.DataFrame({
        "building_id": [42] * n,
        "timestamp": pd.date_range("2016-01-01", periods=n, freq="h"),
        "meter_reading": np.arange(n, dtype=float),
        "anomaly": np.zeros(n, dtype=int),
    })
    ds = SlidingWindowDataset(
        df,
        feature_cols=["meter_reading"],
        window_size=24, stride=1,
        building_id_map={42: 5},
    )
    _, b, _ = ds[0]
    assert int(b.item()) == 5                        # encoded
    assert int(ds.building_ids[0]) == 42             # raw preserved
    assert int(ds.encoded_building_ids[0]) == 5      # encoded array

    # Unknown building → 0 (UNK).
    df2 = df.copy(); df2["building_id"] = 99
    ds2 = SlidingWindowDataset(
        df2, feature_cols=["meter_reading"], window_size=24, stride=1,
        building_id_map={42: 5},
    )
    _, b2, _ = ds2[0]
    assert int(b2.item()) == 0


def test_sliding_window_never_crosses_buildings() -> None:
    """Windows must never span rows from two different buildings."""
    a = pd.DataFrame({
        "building_id": [0] * 30,
        "timestamp": pd.date_range("2016-01-01", periods=30, freq="h"),
        "meter_reading": np.arange(30, dtype=float),
        "anomaly": np.zeros(30, dtype=int),
    })
    b = pd.DataFrame({
        "building_id": [1] * 30,
        "timestamp": pd.date_range("2016-02-01", periods=30, freq="h"),
        "meter_reading": np.arange(1000, 1030, dtype=float),
        "anomaly": np.zeros(30, dtype=int),
    })
    df = pd.concat([a, b], ignore_index=True)
    ds = SlidingWindowDataset(df, feature_cols=["meter_reading"], window_size=24, stride=1)
    # 30 rows per building, window=24 ⇒ 7 windows each ⇒ 14 total. No window
    # should mix ranges (0-29 from building 0 with 1000-1029 from building 1).
    for i in range(len(ds)):
        x, _, _ = ds[i]
        arr = x.numpy().flatten()
        # All values either < 100 (building 0) or > 900 (building 1), never both.
        assert (arr < 100).all() or (arr > 900).all()
