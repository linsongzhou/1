from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def initialize_latent_field(model_log_resistivity: np.ndarray, borehole_prior, insar_prior, settings: dict[str, Any]) -> tuple[np.ndarray, pd.DataFrame]:
    return update_latent_field(model_log_resistivity, None, borehole_prior, insar_prior, settings)


def update_latent_field(
    model_log_resistivity: np.ndarray,
    previous_g: np.ndarray | None,
    borehole_prior,
    insar_prior,
    settings: dict[str, Any],
    sensitivity: np.ndarray | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Update geological anomaly latent variable g in [0,1]."""
    cfg = settings.get("latent", {})
    m = np.asarray(model_log_resistivity, dtype=float)
    med = np.nanmedian(m)
    mad = np.nanmedian(np.abs(m - med)) + 1e-6
    ert_prob = np.clip(np.abs(m - med) / (3.0 * mad), 0, 1)
    bh_prob = np.asarray(borehole_prior.borehole_anomaly_probability if borehole_prior is not None else np.zeros_like(m), dtype=float)
    insar_prob = np.asarray(insar_prior.activity_3d if insar_prior is not None else np.zeros_like(m), dtype=float)
    spatial = spatial_continuity(previous_g if previous_g is not None else ert_prob)
    cg_consistency = 1.0 - np.abs(ert_prob - (previous_g if previous_g is not None else ert_prob))
    score = (
        float(cfg.get("w_ert", 1.15)) * ert_prob
        + float(cfg.get("w_bh", 1.25)) * bh_prob
        + float(cfg.get("w_insar", 0.8)) * insar_prob
        + float(cfg.get("w_spatial", 0.35)) * spatial
        + float(cfg.get("w_cg", 0.2)) * cg_consistency
    ) / max(sum(float(cfg.get(k, 0.0)) for k in ["w_ert", "w_bh", "w_insar", "w_spatial", "w_cg"]), 1e-6)
    g = sigmoid((score - float(cfg.get("sigmoid_center", 0.52))) * float(cfg.get("sigmoid_scale", 6.0)))
    if borehole_prior is not None and borehole_prior.hard_constraint_mask.any():
        g[borehole_prior.hard_constraint_mask] = np.clip(bh_prob[borehole_prior.hard_constraint_mask], 0, 1)
    contrib = pd.DataFrame(
        {
            "ert_probability": ert_prob,
            "borehole_probability": bh_prob,
            "insar_probability": insar_prob,
            "spatial_probability": spatial,
            "cross_gradient_consistency": cg_consistency,
            "latent_g": g,
        }
    )
    return np.clip(g, 0, 1), contrib


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def spatial_continuity(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size < 4:
        return arr
    # Index-neighbor smoothing is intentionally simple and stable for unstructured active cells.
    smooth = arr.copy()
    smooth[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
    return np.clip(smooth, 0, 1)

