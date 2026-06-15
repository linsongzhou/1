from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage, sparse

from src.tomography.models import TomographyGrid, TomographyPriors


def velocity_to_slowness(velocity_m_s: np.ndarray | float) -> np.ndarray:
    velocity = np.asarray(velocity_m_s, dtype=float)
    if np.any(velocity <= 0):
        raise ValueError("Velocity must be positive.")
    return 1.0 / velocity


def slowness_to_velocity(slowness_s_m: np.ndarray | float) -> np.ndarray:
    slowness = np.asarray(slowness_s_m, dtype=float)
    if np.any(slowness <= 0):
        raise ValueError("Slowness must be positive.")
    return 1.0 / slowness


def run_sirt_inversion(
    ray_matrix: sparse.csr_matrix,
    observed_time_s: np.ndarray,
    std: np.ndarray,
    grid: TomographyGrid,
    settings: dict[str, Any],
    priors: TomographyPriors | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, bool, str]:
    """Run damped SIRT-style travel-time tomography in slowness space."""
    priors = priors or TomographyPriors()
    inv_cfg = settings.get("inversion", {})
    max_iter = int(inv_cfg.get("max_iterations", 60))
    step_size = float(inv_cfg.get("step_size", 0.8))
    smooth_weight = float(inv_cfg.get("smoothness_weight", 0.12))
    prior_strength = float(inv_cfg.get("prior_strength", 0.35))
    tolerance = float(inv_cfg.get("relative_change_tolerance", 0.002))
    target_rmse = float(inv_cfg.get("target_rmse_s", 0.0015))
    v_min = float(inv_cfg.get("velocity_min_m_s", 600.0))
    v_max = float(inv_cfg.get("velocity_max_m_s", 5500.0))
    slow_min = float(1.0 / v_max)
    slow_max = float(1.0 / v_min)

    row_lengths = np.asarray(ray_matrix.sum(axis=1)).ravel()
    valid = row_lengths > 0
    if not np.any(valid):
        raise ValueError("No valid ray path intersects the tomography grid.")
    initial_velocity = float(inv_cfg.get("initial_velocity_m_s", np.nanmedian(row_lengths[valid] / observed_time_s[valid])))
    initial_velocity = float(np.clip(initial_velocity, v_min, v_max))
    model = np.full(grid.n_cells, 1.0 / initial_velocity, dtype=float)

    if priors.reference_slowness is not None:
        ref = np.asarray(priors.reference_slowness, dtype=float)
        if ref.shape == model.shape:
            model = np.where(np.isfinite(ref) & (ref > 0), ref, model)
    else:
        ref = model.copy()

    prior_weight = np.ones(grid.n_cells, dtype=float)
    if priors.prior_weight is not None:
        prior_weight = np.clip(np.asarray(priors.prior_weight, dtype=float), 0.0, 10.0)
    reg_weight = np.ones(grid.n_cells, dtype=float)
    if priors.regularization_weight is not None:
        reg_weight = np.clip(np.asarray(priors.regularization_weight, dtype=float), 0.05, 5.0)
    hard_mask = np.zeros(grid.n_cells, dtype=bool) if priors.hard_mask is None else np.asarray(priors.hard_mask, dtype=bool)
    hard_slowness = np.asarray(priors.hard_slowness, dtype=float) if priors.hard_slowness is not None else None
    if hard_slowness is not None and hard_mask.any():
        model[hard_mask] = np.clip(hard_slowness[hard_mask], slow_min, slow_max)

    weights = 1.0 / np.maximum(np.asarray(std, dtype=float), 1e-6)
    weights = weights / max(float(np.nanmedian(weights)), 1e-12)
    col_norm = np.asarray(ray_matrix.power(2).sum(axis=0)).ravel()
    col_norm = np.maximum(col_norm, np.percentile(col_norm[col_norm > 0], 10) if np.any(col_norm > 0) else 1.0)
    rows = []
    converged = False
    start = time.perf_counter()

    for iteration in range(1, max_iter + 1):
        predicted = ray_matrix @ model
        residual = predicted - observed_time_s
        weighted = weights * residual
        rmse = float(np.sqrt(np.mean(residual[valid] ** 2)))
        phi_data = 0.5 * float(np.mean(weighted[valid] ** 2))
        smooth_model = _smooth(model, grid)
        smooth_grad = (model - smooth_model) * reg_weight
        phi_smooth = 0.5 * float(np.mean(smooth_grad * smooth_grad))
        prior_grad = prior_weight * (model - ref)
        phi_prior = 0.5 * float(np.mean(prior_grad * prior_grad))
        grad = ray_matrix.T @ ((weights * weights) * residual)
        grad = np.asarray(grad).ravel() / col_norm
        grad += smooth_weight * smooth_grad
        grad += prior_strength * prior_grad
        grad_norm = np.linalg.norm(grad) + 1e-12
        candidate = model - step_size * grad / grad_norm * max(float(np.std(model)), 2e-5)
        candidate = np.clip(candidate, slow_min, slow_max)
        if hard_slowness is not None and hard_mask.any():
            candidate[hard_mask] = np.clip(hard_slowness[hard_mask], slow_min, slow_max)
        rel_change = float(np.linalg.norm(candidate - model) / (np.linalg.norm(model) + 1e-12))
        phi_total = phi_data + smooth_weight * phi_smooth + prior_strength * phi_prior
        rows.append(
            {
                "iteration": iteration,
                "phi_total": phi_total,
                "phi_data": phi_data,
                "phi_smoothness": phi_smooth,
                "phi_prior": phi_prior,
                "rmse_s": rmse,
                "relative_model_change": rel_change,
                "runtime_seconds": time.perf_counter() - start,
            }
        )
        model = candidate
        if rmse <= target_rmse and rel_change <= tolerance and iteration >= 3:
            converged = True
            break

    predicted = ray_matrix @ model
    residual = predicted - observed_time_s
    message = "层析成像迭代达到预设收敛条件。" if converged else "层析成像已输出当前最优结果，但未达到全部预设收敛条件。"
    return model, predicted, residual, pd.DataFrame(rows), converged, message


def _smooth(model: np.ndarray, grid: TomographyGrid) -> np.ndarray:
    arr = model.reshape(grid.shape)
    return ndimage.gaussian_filter(arr, sigma=0.85, mode="nearest").ravel()
