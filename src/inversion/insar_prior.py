from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.fusion.insar_activity import estimate_deformation_gradient
from src.preprocessing.interpolation import idw_interpolate
from src.preprocessing.normalization import threshold_score


@dataclass
class InSARPrior:
    surface_activity: np.ndarray
    surface_confidence: np.ndarray
    deformation_gradient: np.ndarray
    activity_3d: np.ndarray
    confidence_3d: np.ndarray
    limitation_notice: str


def normalize_insar_columns(insar: pd.DataFrame) -> pd.DataFrame:
    out = insar.copy()
    if "los_velocity_mm_year" not in out.columns and "velocity_mm_year" in out.columns:
        out["los_velocity_mm_year"] = out["velocity_mm_year"]
    if "track_type" not in out.columns:
        out["track_type"] = "single_los"
    if "incidence_angle_deg" not in out.columns:
        out["incidence_angle_deg"] = np.nan
    if "heading_angle_deg" not in out.columns:
        out["heading_angle_deg"] = np.nan
    return out


def build_insar_prior(mesh, insar: pd.DataFrame | None, settings: dict[str, Any], borehole_prior=None) -> InSARPrior:
    n = mesh.n_cells
    if insar is None or insar.empty:
        zeros = np.zeros(n)
        return InSARPrior(zeros, zeros, zeros, zeros, zeros, "未导入 InSAR 数据，协同反演不使用地表活动性先验。")
    cfg = settings.get("insar_prior", settings.get("insar", {}))
    data = normalize_insar_columns(insar)
    min_coh = float(cfg.get("min_coherence", 0.55))
    valid = data.dropna(subset=["x", "y", "los_velocity_mm_year", "cumulative_displacement_mm", "coherence"])
    valid = valid[valid["coherence"] >= min_coh * 0.5]
    if valid.empty:
        zeros = np.zeros(n)
        return InSARPrior(zeros, zeros, zeros, zeros, zeros, "InSAR 有效点为空，协同反演不使用地表活动性先验。")
    xy = valid[["x", "y"]].to_numpy(float)
    target = mesh.cell_centers[:, :2]
    vel, nearest, count = idw_interpolate(xy, valid["los_velocity_mm_year"].to_numpy(float), target, k=10, power=2, fill_value=0.0)
    cum, _, _ = idw_interpolate(xy, valid["cumulative_displacement_mm"].to_numpy(float), target, k=10, power=2, fill_value=0.0)
    coh, _, _ = idw_interpolate(xy, valid["coherence"].to_numpy(float), target, k=10, power=2, fill_value=float(valid["coherence"].median()))
    grad = estimate_deformation_gradient(xy, valid["los_velocity_mm_year"].to_numpy(float), target)
    surface = np.clip(
        0.42 * threshold_score(vel, float(cfg.get("velocity_threshold", 18.0)), True)
        + 0.28 * threshold_score(cum, float(cfg.get("cumulative_threshold", 45.0)), True)
        + 0.22 * threshold_score(grad, float(cfg.get("gradient_threshold", 0.22)), False)
        + 0.08 * np.clip(coh, 0, 1),
        0,
        1,
    )
    density = np.clip(count / 8.0, 0, 1)
    surface_conf = np.clip(coh * density * np.exp(-nearest / max(np.nanpercentile(nearest, 85), 1.0)), 0, 1)
    activity = propagate_to_depth(surface, mesh.depth, cfg, borehole_prior)
    confidence = np.clip(surface_conf * (activity / np.maximum(surface, 1e-6)), 0, 1)
    tracks = set(valid["track_type"].astype(str).str.lower())
    if len(tracks) <= 1:
        notice = "当前 InSAR 按单轨 LOS 形变处理，不自动解释为垂直沉降或坡向位移；地下传播场属于建模先验，不是直接观测。"
    else:
        notice = "检测到多轨 InSAR 字段，V2.0 采用简化 LOS 活动性融合；三维形变分解接口已预留。"
    return InSARPrior(surface, surface_conf, grad, activity, confidence, notice)


def propagate_to_depth(surface_activity: np.ndarray, depth: np.ndarray, cfg: dict[str, Any], borehole_prior=None) -> np.ndarray:
    model = cfg.get("propagation_model", "exponential")
    d = np.maximum(np.asarray(depth, dtype=float), 0.0)
    if model == "piecewise":
        shallow = float(cfg.get("shallow_depth", 40.0))
        middle = float(cfg.get("middle_depth", 100.0))
        decay = np.where(d <= shallow, float(cfg.get("shallow_decay", 35.0)), np.where(d <= middle, float(cfg.get("middle_decay", 70.0)), float(cfg.get("deep_decay", 130.0))))
        activity = surface_activity * np.exp(-d / np.maximum(decay, 1e-6))
    else:
        activity = surface_activity * np.exp(-d / max(float(cfg.get("characteristic_depth", 55.0)), 1e-6))
    if model == "geology_guided" and borehole_prior is not None:
        factor = float(cfg.get("geology_guided_factor", 0.25))
        activity = activity * (1.0 + factor * np.asarray(borehole_prior.borehole_anomaly_probability))
    return np.clip(activity, 0, 1)

