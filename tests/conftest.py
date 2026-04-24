"""Shared pytest fixtures for the smart-grid-anomaly test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make the project root importable without needing ``pip install -e .``.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def synthetic_frame() -> pd.DataFrame:
    """A small deterministic multivariate frame resembling the LEAD schema.

    Two buildings × 200 hours each; ~5% anomaly rate; meter_reading plus
    one synthetic weather channel; some NaN injection so the NaN killer
    has work to do.
    """
    rng = np.random.default_rng(0)
    frames = []
    for b in range(2):
        ts = pd.date_range("2016-01-01", periods=200, freq="h")
        base = 50 + 10 * np.sin(np.linspace(0, 20, 200)) + b * 5
        meter = base + rng.normal(0, 1.5, size=200)
        anomaly = (rng.random(200) < 0.05).astype(int)
        meter[anomaly.astype(bool)] += 25
        air = 15 + 3 * np.sin(np.linspace(0, 10, 200))
        # Inject ~3% NaNs in meter only.
        mask = rng.random(200) < 0.03
        meter = meter.copy()
        meter[mask] = np.nan
        frames.append(pd.DataFrame({
            "building_id": b,
            "timestamp": ts,
            "meter_reading": meter,
            "air_temperature": air,
            "anomaly": anomaly,
        }))
    return pd.concat(frames, ignore_index=True)
