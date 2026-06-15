from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.preprocessing.interpolation import idw_interpolate
from src.preprocessing.normalization import threshold_score


def apply_insar_activity(grid: pd.DataFrame, insar: pd.DataFrame | None, settings: dict[str, Any]) -> pd.DataFrame:
    """Propagate surface deformation activity into the subsurface with depth decay."""
    out = grid.copy()
    out["insar_velocity"] = np.nan
    out["insar_cumulative"] = np.nan
    out["deformation_gradient"] = 0.0
    out["insar_activity_surface"] = 0.0
    out["insar_activity"] = 0.0
    out["insar_confidence"] = 0.0
    if insar is None or insar.empty:
        return out

    params = settings["insar"]
    valid = insar.dropna(subset=["x", "y", "velocity_mm_year", "cumulative_displacement_mm", "coherence"])
    valid = valid[valid["coherence"] >= float(params.get("min_coherence", 0.55)) * 0.5]
    if valid.empty:
        return out

    target_xy = out[["x", "y"]].to_numpy(float)
    source_xy = valid[["x", "y"]].to_numpy(float)
    velocity, nearest, count = idw_interpolate(
        source_xy,
        valid["velocity_mm_year"].to_numpy(float),
        target_xy,
        k=10,
        power=2.0,
        max_distance=None,
        fill_value=0.0,
    )
    cumulative, _, _ = idw_interpolate(
        source_xy,
        valid["cumulative_displacement_mm"].to_numpy(float),
        target_xy,
        k=10,
        power=2.0,
        max_distance=None,
        fill_value=0.0,
    )
    coherence, _, _ = idw_interpolate(
        source_xy,
        valid["coherence"].to_numpy(float),
        target_xy,
        k=10,
        power=2.0,
        max_distance=None,
        fill_value=float(valid["coherence"].median()),
    )
    gradient = estimate_deformation_gradient(source_xy, valid["velocity_mm_year"].to_numpy(float), target_xy)
    v_score = threshold_score(velocity, float(params["velocity_threshold"]), absolute=True)
    c_score = threshold_score(cumulative, float(params["cumulative_threshold"]), absolute=True)
    g_score = threshold_score(gradient, float(params["gradient_threshold"]), absolute=False)
    coh_score = np.clip((coherence - float(params["min_coherence"])) / max(1 - float(params["min_coherence"]), 1e-6), 0, 1)
    surface_activity = np.clip(0.42 * v_score + 0.28 * c_score + 0.22 * g_score + 0.08 * coh_score, 0, 1)
    depth = np.maximum(out["depth"].to_numpy(float), 0.0)
    decay = np.exp(-depth / max(float(params["depth_decay"]), 1e-6))
    decay[depth > float(params["max_depth"])] *= 0.25
    out["insar_velocity"] = velocity
    out["insar_cumulative"] = cumulative
    out["deformation_gradient"] = gradient
    out["insar_activity_surface"] = surface_activity
    out["insar_activity"] = np.clip(surface_activity * decay, 0, 1)
    distance_scale = max(np.nanpercentile(nearest, 85), 1.0)
    out["insar_confidence"] = np.clip(np.exp(-nearest / distance_scale) * np.clip(count / 8.0, 0, 1) * coherence, 0, 1)
    return out


def estimate_deformation_gradient(source_xy: np.ndarray, velocity: np.ndarray, target_xy: np.ndarray, k: int = 8) -> np.ndarray:
    """Estimate local plane-fit gradient magnitude of InSAR velocity."""
    source_xy = np.asarray(source_xy, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    target_xy = np.asarray(target_xy, dtype=float)
    tree = cKDTree(source_xy)
    k_eff = min(max(3, k), len(source_xy))
    distances, indices = tree.query(target_xy, k=k_eff, workers=-1)
    if k_eff == 1:
        indices = indices[:, None]
    grads = np.zeros(len(target_xy), dtype=float)
    for i, idx in enumerate(indices):
        xy = source_xy[idx]
        val = velocity[idx]
        x0, y0 = xy[:, 0].mean(), xy[:, 1].mean()
        a = np.column_stack([xy[:, 0] - x0, xy[:, 1] - y0, np.ones(len(xy))])
        try:
            coef, *_ = np.linalg.lstsq(a, val, rcond=None)
            grads[i] = float(np.hypot(coef[0], coef[1]))
        except np.linalg.LinAlgError:
            grads[i] = 0.0
    return grads

