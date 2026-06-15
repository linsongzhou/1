from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from src.core.settings import default_settings
from src.fusion.fusion_engine import run_fusion_pipeline
from src.inversion.base_backend import get_default_backend
from src.inversion.borehole_prior import build_borehole_prior
from src.inversion.cooperative_engine import build_reference_model_from_boreholes, load_inversion_settings, run_cooperative_inversion
from src.inversion.data_weights import apparent_resistivity_to_log_data
from src.inversion.mesh_builder import build_inversion_mesh
from src.inversion.survey_builder import build_dc_survey
from src.inversion.validation import leave_one_borehole_out_validation, validation_summary
from src.io.ert_measurement_loader import filter_measurements_by_quality


def run_ablation_study(
    terrain: pd.DataFrame,
    insar: pd.DataFrame,
    ert_points: pd.DataFrame,
    boreholes: pd.DataFrame,
    electrodes: pd.DataFrame,
    measurements: pd.DataFrame,
    inversion_settings: dict[str, Any] | None = None,
    true_model: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run V2.0 four-method comparison."""
    settings = inversion_settings or load_inversion_settings()
    outputs: dict[str, Any] = {}
    rows = []

    t0 = time.perf_counter()
    fast = run_fusion_pipeline(terrain, insar, ert_points, boreholes, default_settings())
    rows.append(metric_row("方法A：快速融合模式", time.perf_counter() - t0, model_df=fast.model, true_model=true_model, converged=True))
    outputs["fast_fusion"] = fast

    survey = build_dc_survey(electrodes, filter_measurements_by_quality(measurements, settings.get("data", {}).get("quality_flags_to_use")))
    mesh = build_inversion_mesh(electrodes, terrain, settings, boreholes=boreholes, insar=insar)
    backend = get_default_backend(settings.get("backend", "auto"))
    y = apparent_resistivity_to_log_data(survey.measurements)
    ref = np.full(mesh.n_cells, float(np.nanmedian(y)))

    t0 = time.perf_counter()
    only_ert = backend.run_inversion(survey, mesh, settings, {"reference_model": ref, "regularization_weights": np.ones(mesh.n_cells)})
    rows.append(metric_row("方法B：仅电法反演", time.perf_counter() - t0, only_ert.mesh_dataframe, true_model, only_ert.converged, only_ert))
    outputs["only_ert"] = only_ert

    prior = build_borehole_prior(mesh, boreholes, settings)
    t0 = time.perf_counter()
    bh_ref = build_reference_model_from_boreholes(ref, prior)
    bh = backend.run_inversion(
        survey,
        mesh,
        settings,
        {
            "initial_model": only_ert.model_log_resistivity,
            "reference_model": bh_ref,
            "regularization_weights": np.ones(mesh.n_cells),
            "borehole_soft_weight": prior.borehole_soft_weight,
            "hard_constraint_mask": prior.hard_constraint_mask,
            "hard_log_bounds": prior.hard_log_bounds,
        },
    )
    rows.append(metric_row("方法C：钻孔约束电法反演", time.perf_counter() - t0, bh.mesh_dataframe, true_model, bh.converged, bh))
    outputs["borehole_ert"] = bh

    t0 = time.perf_counter()
    coop = run_cooperative_inversion(electrodes, measurements, terrain, insar, boreholes, settings)
    rows.append(metric_row("方法D：完整协同约束反演", time.perf_counter() - t0, coop.model_dataframe, true_model, coop.convergence_status.converged, coop.cooperative_result, coop, boreholes))
    outputs["cooperative"] = coop
    table = pd.DataFrame(rows)
    return table, outputs


def metric_row(method: str, runtime: float, model_df: pd.DataFrame | None = None, true_model: pd.DataFrame | None = None, converged: bool = False, inversion_result=None, coop_result=None, boreholes: pd.DataFrame | None = None) -> dict[str, Any]:
    normalized = np.nan
    if inversion_result is not None and not inversion_result.convergence.empty:
        normalized = float(inversion_result.convergence.iloc[-1].get("normalized_data_misfit", np.nan))
    rmse = np.nan
    log_rmse = np.nan
    iou = np.nan
    boundary_distance = np.nan
    if true_model is not None and model_df is not None and not true_model.empty:
        rmse, log_rmse, iou, boundary_distance = synthetic_metrics(model_df, true_model)
    val_acc = np.nan
    high_uncertainty_volume_ratio = np.nan
    if coop_result is not None:
        validation = leave_one_borehole_out_validation(coop_result.model_dataframe, boreholes)
        val_acc = validation_summary(validation)["leave_one_borehole_out_accuracy"]
        high_uncertainty_volume_ratio = float((coop_result.model_dataframe["uncertainty_score"] >= 0.62).mean())
    elif model_df is not None and "uncertainty_score" in model_df:
        high_uncertainty_volume_ratio = float((model_df["uncertainty_score"] >= 0.62).mean())
    return {
        "method": method,
        "normalized_data_misfit": normalized,
        "rmse_resistivity": rmse,
        "log_resistivity_rmse": log_rmse,
        "anomaly_iou": iou,
        "boundary_distance": boundary_distance,
        "leave_one_borehole_out_accuracy": val_acc,
        "high_uncertainty_volume_ratio": high_uncertainty_volume_ratio,
        "runtime_seconds": float(runtime),
        "converged": bool(converged),
    }


def synthetic_metrics(model_df: pd.DataFrame, true_model: pd.DataFrame) -> tuple[float, float, float, float]:
    n = min(len(model_df), len(true_model))
    pred = model_df["resistivity_ohm_m"].to_numpy(float)[:n]
    true = true_model["true_resistivity_ohm_m"].to_numpy(float)[:n] if "true_resistivity_ohm_m" in true_model else true_model["resistivity_ohm_m"].to_numpy(float)[:n]
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    log_rmse = float(np.sqrt(np.mean((np.log(np.maximum(pred, 1e-6)) - np.log(np.maximum(true, 1e-6))) ** 2)))
    pred_anom = pred < np.nanpercentile(pred, 20)
    true_anom = true < np.nanpercentile(true, 20)
    inter = np.logical_and(pred_anom, true_anom).sum()
    union = np.logical_or(pred_anom, true_anom).sum()
    iou = float(inter / union) if union else np.nan
    boundary_distance = float(abs(pred_anom.mean() - true_anom.mean()))
    return rmse, log_rmse, iou, boundary_distance
