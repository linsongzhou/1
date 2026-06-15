from __future__ import annotations

from typing import Any

import numpy as np


def build_spatial_regularization_weights(mesh, settings: dict[str, Any], borehole_prior=None, insar_prior=None, sensitivity=None, residual_field=None) -> dict[str, np.ndarray]:
    """Build spatially variable regularization weights for cooperative inversion."""
    cfg = settings.get("regularization", {})
    n = mesh.n_cells
    base = np.full(n, float(cfg.get("base_smoothness", 1.0)))
    bh_boundary = np.zeros(n)
    if borehole_prior is not None:
        bh_boundary = np.clip(borehole_prior.borehole_soft_weight * borehole_prior.borehole_anomaly_probability, 0, 1)
        base *= 1.0 - float(cfg.get("borehole_boundary_reduction", 0.45)) * bh_boundary
    insar_activity = np.zeros(n)
    insar_gradient = np.zeros(n)
    if insar_prior is not None:
        insar_activity = np.clip(insar_prior.activity_3d, 0, 1)
        grad_scale = max(np.nanpercentile(insar_prior.deformation_gradient, 95), 1e-6)
        insar_gradient = np.clip(insar_prior.deformation_gradient / grad_scale, 0, 1)
        base *= 1.0 - float(cfg.get("insar_activity_reduction", 0.35)) * insar_activity
        base *= 1.0 - float(cfg.get("insar_gradient_reduction", 0.25)) * insar_gradient
    ert_sensitivity = np.ones(n) if sensitivity is None else np.clip(np.asarray(sensitivity, dtype=float), 0, 1)
    low_sens = 1.0 - ert_sensitivity
    base *= 1.0 + float(cfg.get("low_sensitivity_boost", 0.45)) * low_sens
    boundary = model_boundary_weight(mesh)
    base *= 1.0 + float(cfg.get("boundary_boost", 0.35)) * boundary
    residual_weight = np.zeros(n) if residual_field is None else np.clip(np.asarray(residual_field, dtype=float), 0, 1)
    base *= 1.0 + float(cfg.get("residual_boost", 0.25)) * residual_weight
    return {
        "spatial_regularization_weights": np.clip(base, 0.05, 5.0),
        "borehole_boundary_weight": bh_boundary,
        "insar_activity_weight": insar_activity,
        "insar_gradient_weight": insar_gradient,
        "ert_sensitivity_weight": ert_sensitivity,
        "residual_weight": residual_weight,
        "model_boundary_weight": boundary,
    }


def model_boundary_weight(mesh) -> np.ndarray:
    c = mesh.cell_centers
    x, y, z = c[:, 0], c[:, 1], c[:, 2]
    margin = np.minimum.reduce([x - x.min(), x.max() - x, y - y.min(), y.max() - y, z - z.min(), z.max() - z])
    scale = max(np.nanpercentile(margin, 35), 1.0)
    return np.clip(1.0 - margin / scale, 0, 1)

