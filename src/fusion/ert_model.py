from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing.interpolation import idw_interpolate
from src.preprocessing.normalization import safe_clip


def apply_ert_model(grid: pd.DataFrame, ert: pd.DataFrame | None, settings: dict[str, Any]) -> pd.DataFrame:
    """Interpolate ERT resistivity and derive anomaly probabilities/confidence."""
    out = grid.copy()
    defaults = {
        "resistivity_ohm_m": np.nan,
        "ert_confidence": 0.0,
        "ert_nearest_distance": np.inf,
        "ert_neighbor_count": 0,
        "low_resistivity_probability": 0.0,
        "high_resistivity_probability": 0.0,
        "normal_resistivity_probability": 1.0,
        "ert_anomaly_probability": 0.0,
    }
    for key, value in defaults.items():
        out[key] = value
    if ert is None or ert.empty:
        return out

    valid = ert[ert["resistivity_ohm_m"] > 0].dropna(subset=["x", "y", "z", "resistivity_ohm_m"])
    if valid.empty:
        return out
    params = settings["ert"]
    use_log = bool(params.get("use_log_resistivity", True))
    max_dist = float(params["max_influence_distance"])
    values = np.log10(valid["resistivity_ohm_m"].to_numpy(float)) if use_log else valid["resistivity_ohm_m"].to_numpy(float)
    interp, nearest, count = idw_interpolate(
        valid[["x", "y", "z"]].to_numpy(float),
        values,
        out[["x", "y", "z"]].to_numpy(float),
        k=10,
        power=2.0,
        max_distance=max_dist,
        fill_value=np.nan,
    )
    out["resistivity_ohm_m"] = np.power(10, interp) if use_log else interp
    out["ert_nearest_distance"] = nearest
    out["ert_neighbor_count"] = count

    source_aux = valid.copy()
    sens, _, _ = idw_interpolate(
        source_aux[["x", "y", "z"]].to_numpy(float),
        source_aux.get("sensitivity", pd.Series(1.0, index=source_aux.index)).to_numpy(float),
        out[["x", "y", "z"]].to_numpy(float),
        k=8,
        power=2.0,
        max_distance=max_dist,
        fill_value=1.0,
    )
    err, _, _ = idw_interpolate(
        source_aux[["x", "y", "z"]].to_numpy(float),
        source_aux.get("inversion_error", pd.Series(0.08, index=source_aux.index)).to_numpy(float),
        out[["x", "y", "z"]].to_numpy(float),
        k=8,
        power=2.0,
        max_distance=max_dist,
        fill_value=0.08,
    )
    c_distance = np.exp(-np.nan_to_num(nearest, nan=max_dist) / max(max_dist, 1e-6))
    c_distance[~np.isfinite(nearest) | (nearest > max_dist)] = 0.0
    c_density = np.clip(count / 8.0, 0, 1)
    c_sens = 1.0 - float(params.get("sensitivity_weight", 0.6)) * (1.0 - safe_clip(sens))
    c_err = np.exp(-float(params.get("error_penalty", 0.7)) * np.nan_to_num(err, nan=0.08))
    out["ert_confidence"] = np.clip(c_distance * c_density * c_sens * c_err, 0, 1)

    low_thr, high_thr = _resolve_thresholds(valid["resistivity_ohm_m"], params)
    res = out["resistivity_ohm_m"].to_numpy(float)
    low_prob = _low_probability(res, low_thr)
    high_prob = _high_probability(res, high_thr)
    low_prob[~np.isfinite(res)] = 0.0
    high_prob[~np.isfinite(res)] = 0.0
    out["low_resistivity_probability"] = low_prob
    out["high_resistivity_probability"] = high_prob
    out["ert_anomaly_probability"] = np.maximum(low_prob, high_prob)
    out["normal_resistivity_probability"] = np.clip(1.0 - out["ert_anomaly_probability"], 0, 1)
    out.attrs["ert_thresholds"] = {"low_threshold": low_thr, "high_threshold": high_thr}
    return out


def _resolve_thresholds(resistivity: pd.Series, params: dict[str, Any]) -> tuple[float, float]:
    method = params.get("anomaly_method", "manual_threshold")
    clean = resistivity[resistivity > 0].dropna()
    if clean.empty:
        return float(params.get("low_threshold", 80)), float(params.get("high_threshold", 450))
    if method == "quantile":
        return float(clean.quantile(0.2)), float(clean.quantile(0.85))
    return float(params.get("low_threshold", 80)), float(params.get("high_threshold", 450))


def _low_probability(values: np.ndarray, threshold: float) -> np.ndarray:
    scale = max(threshold * 0.35, 1e-6)
    return 1.0 / (1.0 + np.exp((values - threshold) / scale))


def _high_probability(values: np.ndarray, threshold: float) -> np.ndarray:
    scale = max(threshold * 0.25, 1e-6)
    return 1.0 / (1.0 + np.exp(-(values - threshold) / scale))

