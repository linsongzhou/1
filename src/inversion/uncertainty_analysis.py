from __future__ import annotations

import numpy as np
import pandas as pd

from src.inversion.regularization_builder import model_boundary_weight


def compute_inversion_uncertainty(mesh, borehole_prior, insar_prior, conflict_score, sensitivity, residual_field, stability: float) -> np.ndarray:
    distance = borehole_prior.borehole_distance if borehole_prior is not None else np.full(mesh.n_cells, np.inf)
    finite = distance[np.isfinite(distance)]
    dist_scale = max(float(np.nanpercentile(finite, 85)) if finite.size else 1.0, 1.0)
    u_bh = np.clip(distance / dist_scale, 0, 1)
    sens = np.clip(np.asarray(sensitivity if sensitivity is not None else np.ones(mesh.n_cells)), 0, 1)
    insar_conf = np.clip(insar_prior.confidence_3d if insar_prior is not None else np.zeros(mesh.n_cells), 0, 1)
    boundary = model_boundary_weight(mesh)
    residual = np.clip(np.asarray(residual_field if residual_field is not None else np.zeros(mesh.n_cells)), 0, 1)
    conflict = np.clip(np.asarray(conflict_score), 0, 1)
    uncertainty = np.clip(
        0.22 * u_bh
        + 0.20 * (1 - sens)
        + 0.12 * residual
        + 0.12 * (1 - insar_conf)
        + 0.16 * conflict
        + 0.10 * boundary
        + 0.08 * np.clip(stability, 0, 1),
        0,
        1,
    )
    if borehole_prior is not None and borehole_prior.hard_constraint_mask.any():
        uncertainty[borehole_prior.hard_constraint_mask] = np.minimum(uncertainty[borehole_prior.hard_constraint_mask], 0.12)
    return uncertainty


def high_uncertainty_table(mesh, uncertainty: np.ndarray, threshold: float = 0.65) -> pd.DataFrame:
    mask = uncertainty >= threshold
    return pd.DataFrame(
        {
            "x": mesh.cell_centers[mask, 0],
            "y": mesh.cell_centers[mask, 1],
            "z": mesh.cell_centers[mask, 2],
            "uncertainty_score": uncertainty[mask],
            "recommended_action": "建议结合补充钻孔、加密电法或现场调查复核。",
        }
    ).sort_values("uncertainty_score", ascending=False)

