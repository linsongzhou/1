from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.core.constants import CONFIG_DIR
from src.inversion.base_backend import InversionResult, get_default_backend
from src.inversion.borehole_prior import BoreholePrior, build_borehole_prior
from src.inversion.convergence import ConvergenceStatus, append_outer_record, check_convergence
from src.inversion.cross_gradient import continuation_weight, cross_gradient
from src.inversion.data_weights import apparent_resistivity_to_log_data, log_model_to_resistivity
from src.inversion.geological_latent_field import initialize_latent_field, update_latent_field
from src.inversion.insar_prior import InSARPrior, build_insar_prior
from src.inversion.mesh_builder import InversionMesh, build_inversion_mesh, estimate_memory_mb
from src.inversion.regularization_builder import build_spatial_regularization_weights
from src.inversion.residual_analysis import build_residual_table, high_residual_zones, residual_field_to_mesh
from src.inversion.survey_builder import DCSurvey, build_dc_survey
from src.inversion.uncertainty_analysis import compute_inversion_uncertainty, high_uncertainty_table
from src.io.ert_measurement_loader import filter_measurements_by_quality


ProgressCallback = Callable[[str, float], None]


@dataclass
class CooperativeInversionResult:
    survey: DCSurvey
    mesh: InversionMesh
    initial_result: InversionResult
    borehole_constrained_result: InversionResult
    cooperative_result: InversionResult
    borehole_prior: BoreholePrior
    insar_prior: InSARPrior
    latent_g: np.ndarray
    latent_contributions: pd.DataFrame
    model_dataframe: pd.DataFrame
    convergence: pd.DataFrame
    residual_table: pd.DataFrame
    high_residual_table: pd.DataFrame
    conflict_table: pd.DataFrame
    uncertainty_table: pd.DataFrame
    comparison: pd.DataFrame
    convergence_status: ConvergenceStatus
    backend_name: str
    warnings: list[str] = field(default_factory=list)


def load_inversion_settings(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else CONFIG_DIR / "inversion_settings.json"
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_cooperative_inversion(
    electrodes: pd.DataFrame,
    measurements: pd.DataFrame,
    terrain: pd.DataFrame | None,
    insar: pd.DataFrame | None,
    boreholes: pd.DataFrame | None,
    settings: dict[str, Any] | None = None,
    backend_preference: str = "auto",
    progress: ProgressCallback | None = None,
) -> CooperativeInversionResult:
    """Run V2.0 cooperative constrained inversion workflow."""
    settings = settings or load_inversion_settings()
    start = time.perf_counter()

    def report(msg: str, value: float) -> None:
        if progress:
            progress(msg, value)

    report("清洗原始电法观测并构建 ABMN 调查系统", 0.05)
    allowed = settings.get("data", {}).get("quality_flags_to_use")
    clean_measurements = filter_measurements_by_quality(measurements, allowed)
    survey = build_dc_survey(electrodes, clean_measurements)
    report("建立协同反演网格", 0.13)
    mesh = build_inversion_mesh(electrodes, terrain, settings, boreholes=boreholes, insar=insar)
    backend = get_default_backend(backend_preference if backend_preference != "auto" else settings.get("backend", "auto"))
    warnings = []
    memory_mb = estimate_memory_mb(mesh, survey.n_data)
    if memory_mb > 800:
        warnings.append(f"估算敏感度矩阵内存约 {memory_mb:.0f} MB，建议增大网格间距或减少数据量。")

    report("建立钻孔硬约束和 InSAR 活动性先验", 0.22)
    borehole_prior = build_borehole_prior(mesh, boreholes, settings) if settings.get("cooperative", {}).get("borehole_constraints_enabled", True) else build_borehole_prior(mesh, None, settings)
    insar_prior = build_insar_prior(mesh, insar, settings, borehole_prior) if settings.get("cooperative", {}).get("insar_prior_enabled", True) else build_insar_prior(mesh, None, settings)
    y = apparent_resistivity_to_log_data(survey.measurements)
    base_ref = np.full(mesh.n_cells, float(np.nanmedian(y)))

    report("执行基础电法反演", 0.34)
    initial = backend.run_inversion(survey, mesh, settings, {"reference_model": base_ref, "regularization_weights": np.ones(mesh.n_cells)})
    reference = build_reference_model_from_boreholes(base_ref, borehole_prior)
    report("执行钻孔约束电法反演", 0.48)
    bh_result = backend.run_inversion(
        survey,
        mesh,
        settings,
        {
            "initial_model": initial.model_log_resistivity,
            "reference_model": reference,
            "regularization_weights": np.ones(mesh.n_cells),
            "borehole_soft_weight": borehole_prior.borehole_soft_weight,
            "hard_constraint_mask": borehole_prior.hard_constraint_mask,
            "hard_log_bounds": borehole_prior.hard_log_bounds,
            "lambda_bh": settings.get("cooperative", {}).get("lambda_bh", 1.2),
        },
    )
    g, latent_contrib = initialize_latent_field(bh_result.model_log_resistivity, borehole_prior, insar_prior, settings)
    m_current = bh_result.model_log_resistivity.copy()
    previous_m = m_current.copy()
    previous_g = g.copy()
    outer_records: list[dict] = []
    residual_table = build_residual_table(survey, bh_result.observed_log_data, bh_result.predicted_log_data)
    residual_field = residual_field_to_mesh(mesh, residual_table)
    sensitivity = estimate_sensitivity(backend, survey, mesh)
    coop_result = bh_result
    status = ConvergenceStatus(False, "尚未进入外层迭代。", 0)
    max_outer = int(settings.get("cooperative", {}).get("maximum_outer_iterations", 5))
    max_runtime = float(settings.get("cooperative", {}).get("maximum_runtime_seconds", 180))
    for outer in range(1, max_outer + 1):
        report(f"外层协同迭代 {outer}/{max_outer}", 0.50 + 0.42 * outer / max_outer)
        reg = build_spatial_regularization_weights(mesh, settings, borehole_prior, insar_prior, sensitivity, residual_field)
        cg_info = cross_gradient(mesh, m_current, g)
        lambda_cg = continuation_weight(float(settings.get("cooperative", {}).get("lambda_cg", 0.35)), outer)
        phi_insar_prior = float(np.mean((g - insar_prior.activity_3d) ** 2))
        coop_result = backend.run_inversion(
            survey,
            mesh,
            settings,
            {
                "initial_model": m_current,
                "reference_model": reference,
                "regularization_weights": reg["spatial_regularization_weights"],
                "borehole_soft_weight": borehole_prior.borehole_soft_weight,
                "hard_constraint_mask": borehole_prior.hard_constraint_mask,
                "hard_log_bounds": borehole_prior.hard_log_bounds,
                "phi_cross_gradient": cg_info["cross_gradient_value"],
                "phi_insar_prior": phi_insar_prior,
                "phi_geological_continuity": float(np.mean(np.abs(g - np.mean(g)))),
                "lambda_bh": settings.get("cooperative", {}).get("lambda_bh", 1.2),
                "lambda_cg": lambda_cg,
                "lambda_insar": settings.get("cooperative", {}).get("lambda_insar", 0.55),
            },
        )
        m_current = coop_result.model_log_resistivity.copy()
        g, latent_contrib = update_latent_field(m_current, previous_g, borehole_prior, insar_prior, settings, sensitivity)
        residual_table = build_residual_table(survey, coop_result.observed_log_data, coop_result.predicted_log_data)
        residual_field = residual_field_to_mesh(mesh, residual_table)
        conflict_score, conflict_table = compute_v2_conflicts(mesh, m_current, g, borehole_prior, insar_prior, residual_field, sensitivity)
        rel_m = float(np.linalg.norm(m_current - previous_m) / (np.linalg.norm(previous_m) + 1e-12))
        rel_g = float(np.linalg.norm(g - previous_g) / (np.linalg.norm(previous_g) + 1e-12))
        uncertainty = compute_inversion_uncertainty(mesh, borehole_prior, insar_prior, conflict_score, sensitivity, residual_field, rel_m + rel_g)
        latest_inner = coop_result.convergence.iloc[-1].to_dict() if not coop_result.convergence.empty else {}
        append_outer_record(
            outer_records,
            iteration=outer,
            phi_total=float(latest_inner.get("phi_total", np.nan)) + lambda_cg * float(cg_info["cross_gradient_value"]),
            phi_data=float(latest_inner.get("phi_data", np.nan)),
            phi_regularization=float(latest_inner.get("phi_regularization", np.nan)),
            phi_borehole=float(latest_inner.get("phi_borehole", np.nan)),
            phi_cross_gradient=float(cg_info["cross_gradient_value"]),
            phi_insar_prior=phi_insar_prior,
            phi_geological_continuity=float(np.mean(np.abs(g - np.mean(g)))),
            beta=float(latest_inner.get("beta", np.nan)),
            lambda_bh=float(settings.get("cooperative", {}).get("lambda_bh", 1.2)),
            lambda_cg=lambda_cg,
            lambda_insar=float(settings.get("cooperative", {}).get("lambda_insar", 0.55)),
            relative_model_change=rel_m,
            relative_latent_change=rel_g,
            normalized_data_misfit=float(latest_inner.get("normalized_data_misfit", np.nan)),
            runtime_seconds=time.perf_counter() - start,
        )
        status = check_convergence(outer_records, settings, outer)
        previous_m = m_current.copy()
        previous_g = g.copy()
        if status.converged or (time.perf_counter() - start) > max_runtime:
            if not status.converged:
                status = ConvergenceStatus(False, "达到最大运行时间，未达到预设收敛条件。", outer)
            break
    model_df = mesh.to_dataframe()
    model_df["log_resistivity"] = m_current
    model_df["resistivity_ohm_m"] = log_model_to_resistivity(m_current)
    model_df["geological_latent_g"] = g
    model_df["insar_activity_prior"] = insar_prior.activity_3d
    model_df["insar_prior_confidence"] = insar_prior.confidence_3d
    model_df["hard_constrained"] = borehole_prior.hard_constraint_mask
    model_df["hard_constraint_lithology"] = borehole_prior.hard_constraint_lithology
    model_df["borehole_soft_weight"] = borehole_prior.borehole_soft_weight
    model_df["conflict_score"] = conflict_score if "conflict_score" in locals() else np.zeros(mesh.n_cells)
    model_df["uncertainty_score"] = uncertainty if "uncertainty" in locals() else np.zeros(mesh.n_cells)
    model_df["ert_sensitivity"] = sensitivity
    model_df["residual_weight"] = residual_field
    model_df["max_probability_lithology"] = borehole_prior.max_probability_lithology
    model_df["max_lithology_probability"] = borehole_prior.max_lithology_probability
    model_df["needs_manual_review"] = borehole_prior.needs_review
    conv = pd.DataFrame(outer_records)
    high_res = high_residual_zones(residual_table)
    uncert_table = high_uncertainty_table(mesh, model_df["uncertainty_score"].to_numpy(float), threshold=0.62)
    comparison = pd.DataFrame(
        [
            method_metric("仅电法反演", initial),
            method_metric("钻孔约束电法反演", bh_result),
            method_metric("InSAR—钻孔协同约束反演", coop_result, status),
        ]
    )
    report("协同约束反演完成", 1.0)
    return CooperativeInversionResult(
        survey=survey,
        mesh=mesh,
        initial_result=initial,
        borehole_constrained_result=bh_result,
        cooperative_result=coop_result,
        borehole_prior=borehole_prior,
        insar_prior=insar_prior,
        latent_g=g,
        latent_contributions=latent_contrib,
        model_dataframe=model_df,
        convergence=conv,
        residual_table=residual_table,
        high_residual_table=high_res,
        conflict_table=conflict_table if "conflict_table" in locals() else pd.DataFrame(),
        uncertainty_table=uncert_table,
        comparison=comparison,
        convergence_status=status,
        backend_name=backend.backend_name,
        warnings=warnings + [insar_prior.limitation_notice],
    )


def build_reference_model_from_boreholes(base_ref: np.ndarray, prior: BoreholePrior) -> np.ndarray:
    ref = base_ref.copy()
    low, high = prior.hard_log_bounds
    mid = 0.5 * (low + high)
    mask = prior.borehole_soft_weight > 0
    ref[mask] = (1 - prior.borehole_soft_weight[mask]) * ref[mask] + prior.borehole_soft_weight[mask] * mid[mask]
    return ref


def estimate_sensitivity(backend, survey, mesh) -> np.ndarray:
    if hasattr(backend, "build_sensitivity_matrix"):
        G = backend.build_sensitivity_matrix(survey, mesh)
        sens = np.sqrt(np.sum(G * G, axis=0))
        return np.clip(sens / max(np.nanpercentile(sens, 95), 1e-12), 0, 1)
    return np.ones(mesh.n_cells)


def compute_v2_conflicts(mesh, m: np.ndarray, g: np.ndarray, borehole_prior: BoreholePrior, insar_prior: InSARPrior, residual_field: np.ndarray, sensitivity: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    med = np.nanmedian(m)
    mad = np.nanmedian(np.abs(m - med)) + 1e-6
    ert_anom = np.clip(np.abs(m - med) / (3 * mad), 0, 1)
    conflict_components = []
    rows = []

    def add(mask, score, ctype, sources, action):
        if not np.any(mask):
            return
        conflict_components.append(np.where(mask, score, 0.0))
        idx = np.where(mask & (score >= np.nanpercentile(score[mask], 75) if np.any(mask) else False))[0]
        for i in idx[:200]:
            rows.append(
                {
                    "conflict_type": ctype,
                    "conflict_score": float(score[i]),
                    "x": float(mesh.cell_centers[i, 0]),
                    "y": float(mesh.cell_centers[i, 1]),
                    "z": float(mesh.cell_centers[i, 2]),
                    "related_data_sources": sources,
                    "recommended_action": action,
                }
            )

    normal_bh = borehole_prior.hard_constraint_mask & (borehole_prior.borehole_anomaly_probability < 0.35)
    add(normal_bh & (ert_anom > 0.55), ert_anom, "钻孔完整岩层-电法强异常", "钻孔,电法", "复核钻孔附近电法数据和岩性分层边界。")
    frac_bh = borehole_prior.hard_constraint_mask & (borehole_prior.borehole_anomaly_probability > 0.65)
    add(frac_bh & (ert_anom < 0.25), borehole_prior.borehole_anomaly_probability * (1 - ert_anom), "钻孔破碎带-电法异常弱", "钻孔,电法", "检查破碎带尺度是否低于电法分辨率。")
    add((insar_prior.activity_3d > 0.55) & (ert_anom < 0.25), insar_prior.activity_3d * (1 - ert_anom), "InSAR活动强-地下电法异常弱", "InSAR,电法", "复核地表形变来源并考虑浅层或非电性因素。")
    add((ert_anom > 0.65) & (insar_prior.activity_3d < 0.18), ert_anom * (1 - insar_prior.activity_3d), "地下电法异常强-InSAR活动弱", "电法,InSAR", "判断异常是否为稳定地质体或尚未活动。")
    add(residual_field > 0.75, residual_field, "电法数据拟合残差偏高", "电法残差", "复核观测质量、电极接触和局部三维效应。")
    complexity = np.clip(np.abs(g - np.nanmedian(g)) / (np.nanmedian(np.abs(g - np.nanmedian(g))) + 1e-6) / 4, 0, 1)
    add((sensitivity < 0.2) & (complexity > 0.5), complexity * (1 - sensitivity), "低灵敏度区模型过度复杂", "电法灵敏度,模型", "提高正则化或补充观测约束。")
    if conflict_components:
        field = np.clip(np.maximum.reduce(conflict_components), 0, 1)
    else:
        field = np.zeros(mesh.n_cells)
    return field, pd.DataFrame(rows).sort_values("conflict_score", ascending=False) if rows else pd.DataFrame(columns=["conflict_type", "conflict_score", "x", "y", "z", "related_data_sources", "recommended_action"])


def method_metric(method: str, result: InversionResult, status: ConvergenceStatus | None = None) -> dict[str, Any]:
    conv = result.convergence
    latest = conv.iloc[-1] if not conv.empty else {}
    return {
        "method": method,
        "normalized_data_misfit": float(latest.get("normalized_data_misfit", np.nan)),
        "runtime_seconds": float(latest.get("runtime_seconds", np.nan)),
        "converged": bool(result.converged if status is None else status.converged),
        "message": result.message if status is None else status.reason,
    }

