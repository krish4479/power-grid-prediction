"""Phase 1 — Real-world data acquisition for the LEAD dataset.

The Kaggle Large-scale Energy Anomaly Detection (LEAD) corpus ships as two
relational tables:

* ``train.csv``          — per-meter hourly energy readings with an
  ``anomaly`` ground-truth label (0 / 1).
* ``train_features.csv`` — weather observations + building metadata, keyed by
  ``building_id`` and ``timestamp``.

This module loads both files, cleans up the column names, performs the
relational merge, and returns a single time-sorted pandas DataFrame suitable
for downstream preprocessing.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import CFG


# Files expected inside ``data/``.
#
# The LEAD corpus ships in two shapes:
#   1. Kaggle competition release: ``train.csv`` + ``train_features.csv``
#      (meter + weather / metadata), relationally merged by this module.
#   2. GitHub sample release (samy101/lead-dataset): a single combined
#      file ``lead1.0-small.csv`` with only meter-level columns.
# Either is sufficient for the pipeline.
TRAIN_FILENAME: str = "train.csv"
FEATURES_FILENAME: str = "train_features.csv"
SINGLE_FILE_CANDIDATES: tuple[str, ...] = (
    "lead1.0-small.csv",
    "lead1.0.csv",
    "lead.csv",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _print_instructions(data_dir: Path) -> None:
    """Print a friendly message when no LEAD CSVs can be found.

    Args:
        data_dir: Directory that was searched.
    """
    print("=" * 72)
    print("LEAD dataset files not found.")
    print(f"Expected location: {data_dir.resolve()}")
    print("Accepted layouts (any one of these is enough):")
    print(f"  A) Kaggle competition release:")
    print(f"       {TRAIN_FILENAME}  +  {FEATURES_FILENAME}")
    print(f"       https://www.kaggle.com/competitions/energy-anomaly-detection")
    print(f"  B) GitHub sample release (auto-downloadable, ~10 MB):")
    print(f"       {SINGLE_FILE_CANDIDATES[0]}")
    print(f"       https://github.com/samy101/lead-dataset")
    print("=" * 72)


def _find_single_file(data_dir: Path) -> Optional[Path]:
    """Return the first known single-file LEAD release found in ``data_dir``.

    Args:
        data_dir: Directory to search.

    Returns:
        Path to the CSV, or ``None`` if none is present.
    """
    for name in SINGLE_FILE_CANDIDATES:
        candidate = data_dir / name
        if candidate.exists():
            return candidate
    return None


def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names and common aliases in the LEAD schema.

    LEAD mirror drops occasionally ship with slight capitalisation / alias
    variations (``meter_reading`` vs ``meter_value``, ``anomaly`` vs
    ``is_anomaly``).  We normalise to lowercase snake_case and alias the
    common synonyms so the rest of the pipeline can rely on stable names.

    Args:
        df: Raw DataFrame straight out of ``pd.read_csv``.

    Returns:
        DataFrame with consistent column names.
    """
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    aliases = {
        "is_anomaly": "anomaly",
        "meter_value": "meter_reading",
        "bldg_id": "building_id",
        "building": "building_id",
    }
    df = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns})
    return df


def _read_csv_safely(path: Path) -> Optional[pd.DataFrame]:
    """Read a CSV if it exists, else return ``None``.

    Args:
        path: File to read.

    Returns:
        Parsed DataFrame, or ``None`` if the file is missing.
    """
    if not path.exists():
        return None
    # Low-memory False avoids dtype-guessing surprises on large files.
    return pd.read_csv(path, low_memory=False)


# ---------------------------------------------------------------------------
# Synthetic fallback (only used when CSVs are absent, for smoke-testing)
# ---------------------------------------------------------------------------
def _build_fallback_sample() -> pd.DataFrame:
    """Construct a tiny synthetic dataset so the pipeline can still execute.

    This is explicitly NOT the real LEAD data — it is only here so that a
    developer with an empty ``data/`` folder can verify the pipeline wires
    up correctly. Running on this sample is clearly logged.

    Returns:
        A multivariate time-series DataFrame shaped like the real merged
        LEAD table but with synthetic numbers.
    """
    print("[fallback] Generating a small synthetic sample — "
          "this is NOT the real LEAD dataset.")
    rng = np.random.default_rng(CFG.seed)
    frames = []
    hours_per_building = 24 * 30  # ~30 days
    for building_id in range(CFG.max_buildings_fallback):
        timestamps = pd.date_range(
            start="2016-01-01", periods=hours_per_building, freq="H"
        )
        # A noisy sinusoid roughly resembling hourly load.
        base = 50 + 10 * np.sin(np.linspace(0, 40, hours_per_building))
        noise = rng.normal(0, 2.0, size=hours_per_building)
        meter_reading = base + noise

        # Inject ~5% anomalies as large spikes.
        anomaly = rng.random(hours_per_building) < 0.05
        meter_reading[anomaly] += rng.normal(30, 5, size=anomaly.sum())

        air_temp = 20 + 5 * np.sin(np.linspace(0, 10, hours_per_building))
        dew_temp = air_temp - rng.uniform(2, 6, size=hours_per_building)
        wind_speed = rng.uniform(0, 8, size=hours_per_building)
        square_feet = 5000 + building_id * 1500

        frames.append(pd.DataFrame({
            "building_id": building_id,
            "timestamp": timestamps,
            "meter_reading": meter_reading,
            "air_temperature": air_temp,
            "dew_temperature": dew_temp,
            "wind_speed": wind_speed,
            "square_feet": square_feet,
            "anomaly": anomaly.astype(int),
        }))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def load_and_merge(
    data_dir: Path | str = CFG.data_dir,
    verbose: bool = True,
) -> pd.DataFrame:
    """Load, merge, and return the LEAD dataset as a single DataFrame.

    Steps:
        1. Read ``train.csv`` and ``train_features.csv`` from ``data_dir``.
        2. Standardise column names.
        3. Merge relationally on ``(building_id, timestamp)``.
        4. Sort chronologically within each building.
        5. Print dataset shape, anomaly ratio, and null counts.

    If one or both files are missing, a clearly-logged synthetic sample is
    returned so that developers can still exercise the full pipeline.

    Args:
        data_dir: Directory containing the two CSVs.
        verbose: When True, print summary statistics.

    Returns:
        A merged multivariate DataFrame sorted by (building_id, timestamp).
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    train_df = _read_csv_safely(data_dir / TRAIN_FILENAME)
    feats_df = _read_csv_safely(data_dir / FEATURES_FILENAME)
    single_file = _find_single_file(data_dir)

    if train_df is not None and feats_df is not None:
        # Layout A: Kaggle competition (meter + weather), relationally merged.
        print(f"[data] Layout: Kaggle split ({TRAIN_FILENAME} + {FEATURES_FILENAME})")
        train_df = _standardise_columns(train_df)
        feats_df = _standardise_columns(feats_df)

        # Parse timestamps defensively; the real LEAD data stores ISO strings.
        for df in (train_df, feats_df):
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        merged = pd.merge(
            train_df,
            feats_df,
            on=["building_id", "timestamp"],
            how="left",
            suffixes=("", "_feat"),
        )
    elif single_file is not None:
        # Layout B: single-file GitHub release (meter-only).
        print(f"[data] Layout: single-file release ({single_file.name})")
        merged = _standardise_columns(pd.read_csv(single_file, low_memory=False))
        if "timestamp" in merged.columns:
            merged["timestamp"] = pd.to_datetime(merged["timestamp"], errors="coerce")
    else:
        _print_instructions(data_dir)
        merged = _build_fallback_sample()

    # Optionally restrict to the first N buildings (keeps full histories for
    # the buildings we keep — crucial for sliding windows).
    if CFG.max_buildings is not None and "building_id" in merged.columns:
        keep = sorted(merged["building_id"].unique())[: CFG.max_buildings]
        before_rows = len(merged)
        merged = merged[merged["building_id"].isin(keep)]
        print(
            f"[data] Subsetting to first {len(keep)} buildings "
            f"(config.max_buildings={CFG.max_buildings}): "
            f"{before_rows} -> {len(merged)} rows"
        )

    # Guarantee chronological order per building — critical for the sliding
    # window generator downstream.
    merged = merged.sort_values(
        by=["building_id", "timestamp"], kind="mergesort"
    ).reset_index(drop=True)

    if verbose:
        _print_summary(merged)

    return merged


def _print_summary(df: pd.DataFrame) -> None:
    """Print shape, anomaly ratio, and null counts for a merged DataFrame.

    Args:
        df: The merged LEAD DataFrame.
    """
    print(f"[data] Merged shape: {df.shape}")
    if "anomaly" in df.columns:
        positives = int(df["anomaly"].sum())
        total = len(df)
        ratio = positives / total if total else 0.0
        print(
            f"[data] Anomaly ratio: {positives}/{total} = "
            f"{ratio:.4%} positives"
        )
    nulls = df.isna().sum()
    nonzero_nulls = nulls[nulls > 0].sort_values(ascending=False)
    if len(nonzero_nulls) == 0:
        print("[data] No null values detected.")
    else:
        print("[data] Null counts per column (non-zero only):")
        for col, count in nonzero_nulls.items():
            print(f"    {col:30s} {count}")


if __name__ == "__main__":  # pragma: no cover
    try:
        df = load_and_merge()
        print(df.head())
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to load LEAD data: {exc}", file=sys.stderr)
        sys.exit(1)
