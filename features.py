"""Feature engineering shared by training and serving (no train/serve skew)."""
from __future__ import annotations

import numpy as np

from .config import SENSORS

RECENT = 6      # readings (1 hour) used for the short-term mean
STATS = ("last", "mean", "std", "trend", "missing")
FEATURE_NAMES = tuple(f"{sensor}__{stat}" for stat in STATS for sensor in SENSORS)


def impute(windows: np.ndarray, fill: np.ndarray) -> np.ndarray:
    """Forward-fill gaps inside each window; fall back to `fill` for leading gaps.

    `windows` has shape (batch, time, sensors).
    """
    out = windows.copy()
    out[:, 0] = np.where(np.isnan(out[:, 0]), fill, out[:, 0])
    for t in range(1, out.shape[1]):
        out[:, t] = np.where(np.isnan(out[:, t]), out[:, t - 1], out[:, t])
    return out


def build_features(windows: np.ndarray, fill: np.ndarray) -> np.ndarray:
    """Turn raw windows (batch, time, sensors) into a (batch, features) matrix."""
    missing = np.isnan(windows).mean(axis=1)
    x = impute(windows, fill)
    mean = x.mean(axis=1)
    trend = x[:, -RECENT:].mean(axis=1) - mean
    return np.hstack([x[:, -1], mean, x.std(axis=1), trend, missing])
