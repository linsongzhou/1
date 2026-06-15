from __future__ import annotations

import numpy as np
import pandas as pd


def minmax(values, lower: float | None = None, upper: float | None = None):
    arr = np.asarray(values, dtype=float)
    lo = np.nanmin(arr) if lower is None else lower
    hi = np.nanmax(arr) if upper is None else upper
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=float)
    return np.clip((arr - lo) / (hi - lo), 0, 1)


def threshold_score(values, threshold: float, absolute: bool = True):
    arr = np.asarray(values, dtype=float)
    if absolute:
        arr = np.abs(arr)
    scale = max(float(threshold), 1e-9)
    return np.clip(arr / scale, 0, 1)


def safe_clip(series: pd.Series | np.ndarray, low: float = 0.0, high: float = 1.0):
    return np.clip(np.nan_to_num(np.asarray(series, dtype=float), nan=0.0), low, high)

