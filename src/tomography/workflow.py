from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from src.io.tomography_loader import build_tomography_survey
from src.tomography.grid import build_tomography_grid
from src.tomography.models import TomographyResult
from src.tomography.priors import build_tomography_priors
from src.tomography.ray_matrix import build_straight_ray_matrix, cell_coverage
from src.tomography.sirt import run_sirt_inversion, slowness_to_velocity


ProgressCallback = Callable[[str, float], None]


def default_tomography_settings() -> dict[str, Any]:
    return {
        "grid": {"dx": 15.0, "dz": 10.0, "padding_x": 25.0, "padding_z": 15.0, "max_cells": 6000},
        "ray": {"oversampling": 3.0},
        "inversion": {
            "max_iterations": 80,
            "step_size": 0.9,
            "smoothness_weight": 0.14,
            "prior_strength": 0.28,
            "relative_change_tolerance": 0.002,
            "target_rmse_s": 0.0015,
            "initial_velocity_m_s": 2200.0,
            "velocity_min_m_s": 600.0,
            "velocity_max_m_s": 5500.0,
        },
        "borehole_prior": {
            "influence_radius_m": 35.0,
            "hard_radius_m": 4.0,
            "soft_weight": 0.55,
            "lithology_velocity_m_s": {"破碎": 1450.0, "软弱": 1350.0, "含水": 1500.0, "灰岩": 3200.0, "完整": 3400.0},
        },
        "insar_prior": {
            "velocity_threshold_mm_year": 15.0,
            "characteristic_depth_m": 60.0,
            "smoothness_reduction": 0.35,
        },
    }


def run_tomography_inversion(
    sources: pd.DataFrame,
    receivers: pd.DataFrame,
    travel_times: pd.DataFrame,
    settings: dict[str, Any] | None = None,
    boreholes: pd.DataFrame | None = None,
    insar: pd.DataFrame | None = None,
    progress: ProgressCallback | None = None,
) -> TomographyResult:
    """Run the complete straight-ray travel-time tomography workflow."""
    cfg = _merge_settings(default_tomography_settings(), settings or {})
    _progress(progress, "构建层析成像观测系统", 0.08)
    survey = build_tomography_survey(sources, receivers, _clean_travel_times(travel_times))
    _progress(progress, "构建层析成像剖面网格", 0.18)
    grid = build_tomography_grid(sources, receivers, cfg)
    survey.source_profile = grid.profile.project(sources[["x", "y", "z"]].to_numpy(float))
    survey.receiver_profile = grid.profile.project(receivers[["x", "y", "z"]].to_numpy(float))
    _progress(progress, "建立射线路径长度矩阵", 0.32)
    ray_matrix = build_straight_ray_matrix(grid, survey, oversampling=float(cfg.get("ray", {}).get("oversampling", 3.0)))
    coverage = cell_coverage(ray_matrix)
    _progress(progress, "生成钻孔和 InSAR 层析先验", 0.45)
    priors = build_tomography_priors(grid, cfg, boreholes=boreholes, insar=insar)
    _progress(progress, "执行 SIRT 层析迭代", 0.60)
    slowness, predicted, residual, convergence, converged, message = run_sirt_inversion(
        ray_matrix,
        survey.observed_time_s,
        survey.std,
        grid,
        cfg,
        priors=priors,
    )
    _progress(progress, "整理层析成像结果", 0.92)
    velocity = slowness_to_velocity(slowness)
    model_df = grid.to_dataframe(
        {
            "velocity_m_s": velocity,
            "slowness_s_per_m": slowness,
            "ray_coverage": coverage,
            "insar_activity_prior": priors.insar_activity if priors.insar_activity is not None else np.zeros(grid.n_cells),
            "borehole_prior_weight": priors.borehole_weight if priors.borehole_weight is not None else np.zeros(grid.n_cells),
            "hard_constrained": priors.hard_mask if priors.hard_mask is not None else np.zeros(grid.n_cells, dtype=bool),
        }
    )
    residual_df = survey.travel_times.copy()
    residual_df["predicted_time_s"] = predicted
    residual_df["residual_s"] = residual
    residual_df["absolute_residual_ms"] = np.abs(residual) * 1000.0
    residual_df["standardized_residual"] = residual / np.maximum(survey.std, 1e-9)
    residual_df["ray_length_m"] = np.asarray(ray_matrix.sum(axis=1)).ravel()
    _progress(progress, "层析成像完成", 1.0)
    return TomographyResult(
        grid=grid,
        survey=survey,
        ray_matrix=ray_matrix,
        slowness_s_per_m=slowness,
        velocity_m_s=velocity,
        predicted_time_s=predicted,
        residual_s=residual,
        convergence=convergence,
        model_dataframe=model_df,
        residual_dataframe=residual_df,
        coverage=coverage,
        converged=converged,
        message=message + " " + " ".join(priors.notes),
        settings=cfg,
    )


def _clean_travel_times(travel_times: pd.DataFrame) -> pd.DataFrame:
    df = travel_times.copy()
    df = df[pd.to_numeric(df["travel_time_s"], errors="coerce").fillna(-1) > 0].copy()
    if "std" not in df.columns:
        df["std"] = np.maximum(df["travel_time_s"].abs() * 0.02, 0.0005)
    df["std"] = pd.to_numeric(df["std"], errors="coerce").fillna(np.maximum(df["travel_time_s"].abs() * 0.02, 0.0005))
    df.loc[df["std"] <= 0, "std"] = 0.0005
    return df


def _merge_settings(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_settings(merged[key], value)
        else:
            merged[key] = value
    return merged


def _progress(callback: ProgressCallback | None, message: str, value: float) -> None:
    if callback is not None:
        callback(message, value)
