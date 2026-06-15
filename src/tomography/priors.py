from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.tomography.models import TomographyGrid, TomographyPriors
from src.tomography.sirt import velocity_to_slowness


def build_tomography_priors(
    grid: TomographyGrid,
    settings: dict[str, Any],
    boreholes: pd.DataFrame | None = None,
    insar: pd.DataFrame | None = None,
) -> TomographyPriors:
    """Build borehole and InSAR priors without turning them into direct observations."""
    n = grid.n_cells
    reference_velocity = np.full(n, float(settings.get("inversion", {}).get("initial_velocity_m_s", 2200.0)))
    prior_weight = np.zeros(n, dtype=float)
    regularization_weight = np.ones(n, dtype=float)
    hard_mask = np.zeros(n, dtype=bool)
    hard_slowness = np.zeros(n, dtype=float)
    borehole_weight = np.zeros(n, dtype=float)
    notes: list[str] = []

    if boreholes is not None and not boreholes.empty:
        _apply_borehole_priors(grid, boreholes, settings, reference_velocity, prior_weight, hard_mask, hard_slowness, borehole_weight, notes)
    else:
        notes.append("未提供钻孔数据，层析成像未使用钻孔先验。")

    insar_activity = np.zeros(n, dtype=float)
    if insar is not None and not insar.empty:
        insar_activity = _insar_activity_on_grid(grid, insar, settings)
        reduction = float(settings.get("insar_prior", {}).get("smoothness_reduction", 0.35))
        regularization_weight *= np.clip(1.0 - reduction * insar_activity, 0.25, 1.0)
        notes.append("InSAR 仅作为活动性先验调节正则化，不作为地下速度直接观测。")
    else:
        notes.append("未提供 InSAR 数据，层析成像使用均一正则化权重。")

    return TomographyPriors(
        reference_slowness=velocity_to_slowness(reference_velocity),
        prior_weight=prior_weight,
        regularization_weight=regularization_weight,
        hard_mask=hard_mask,
        hard_slowness=hard_slowness,
        insar_activity=insar_activity,
        borehole_weight=borehole_weight,
        notes=notes,
    )


def _apply_borehole_priors(
    grid: TomographyGrid,
    boreholes: pd.DataFrame,
    settings: dict[str, Any],
    reference_velocity: np.ndarray,
    prior_weight: np.ndarray,
    hard_mask: np.ndarray,
    hard_slowness: np.ndarray,
    borehole_weight: np.ndarray,
    notes: list[str],
) -> None:
    cfg = settings.get("borehole_prior", {})
    influence_radius = float(cfg.get("influence_radius_m", 35.0))
    hard_radius = float(cfg.get("hard_radius_m", 4.0))
    soft_weight = float(cfg.get("soft_weight", 0.55))
    cells = grid.cell_centers_xyz
    lithology_velocity = cfg.get("lithology_velocity_m_s", {})
    used_logged_velocity = False
    for _, row in boreholes.iterrows():
        bh_xy = np.array([[float(row["x"]), float(row["y"]), float(row.get("collar_elevation", row.get("top_elevation", 0.0)))]] )
        bh_profile = grid.profile.project(bh_xy)[0, 0]
        top = float(row.get("top_elevation", row.get("collar_elevation", 0.0) - row.get("top_depth", 0.0)))
        bottom = float(row.get("bottom_elevation", row.get("collar_elevation", 0.0) - row.get("bottom_depth", 0.0)))
        z_hi, z_lo = max(top, bottom), min(top, bottom)
        cell_profile = grid.cell_centers_profile
        horizontal_distance = np.abs(cell_profile[:, 0] - bh_profile)
        in_interval = (cell_profile[:, 1] <= z_hi) & (cell_profile[:, 1] >= z_lo)
        near = in_interval & (horizontal_distance <= influence_radius)
        if not np.any(near):
            continue
        decay = np.exp(-horizontal_distance[near] / max(influence_radius, 1.0))
        borehole_weight[near] = np.maximum(borehole_weight[near], decay)
        prior_weight[near] = np.maximum(prior_weight[near], soft_weight * decay)
        if "velocity_m_s" in row and pd.notna(row["velocity_m_s"]) and float(row["velocity_m_s"]) > 0:
            velocity = float(row["velocity_m_s"])
            reference_velocity[near] = velocity * decay + reference_velocity[near] * (1.0 - decay)
            hard = in_interval & (horizontal_distance <= hard_radius)
            hard_mask[hard] = True
            hard_slowness[hard] = 1.0 / velocity
            used_logged_velocity = True
        else:
            lithology = str(row.get("lithology", "")).strip()
            velocity = _velocity_from_lithology(lithology, lithology_velocity)
            reference_velocity[near] = velocity * decay + reference_velocity[near] * (1.0 - decay)
    if used_logged_velocity:
        notes.append("钻孔测井速度字段 velocity_m_s 已作为局部硬约束。")
    else:
        notes.append("钻孔未提供 velocity_m_s，岩性仅用于宽松速度参考模型，不作为精确硬约束。")


def _velocity_from_lithology(lithology: str, mapping: dict[str, Any]) -> float:
    for key, value in mapping.items():
        if key and key in lithology:
            return float(value)
    if any(token in lithology for token in ["破碎", "软弱", "含水", "fracture", "weak"]):
        return 1450.0
    if any(token in lithology for token in ["灰岩", "花岗", "完整", "limestone", "granite"]):
        return 3200.0
    return 2200.0


def _insar_activity_on_grid(grid: TomographyGrid, insar: pd.DataFrame, settings: dict[str, Any]) -> np.ndarray:
    cells = grid.cell_centers_xyz
    points = insar[["x", "y"]].to_numpy(float)
    values = _insar_activity_values(insar, settings)
    if len(points) == 0:
        return np.zeros(grid.n_cells, dtype=float)
    tree = cKDTree(points)
    k = min(8, len(points))
    dist, idx = tree.query(cells[:, :2], k=k)
    dist = np.atleast_2d(dist)
    idx = np.atleast_2d(idx)
    if dist.shape[0] != grid.n_cells:
        dist = dist.T
        idx = idx.T
    weights = 1.0 / np.maximum(dist, 1.0) ** 2
    surface_activity = np.sum(weights * values[idx], axis=1) / np.maximum(np.sum(weights, axis=1), 1e-12)
    surface_z = float(np.nanmax(insar.get("elevation", pd.Series(cells[:, 2].max()))))
    depth = np.maximum(surface_z - cells[:, 2], 0.0)
    characteristic_depth = float(settings.get("insar_prior", {}).get("characteristic_depth_m", 60.0))
    return np.clip(surface_activity * np.exp(-depth / max(characteristic_depth, 1.0)), 0.0, 1.0)


def _insar_activity_values(insar: pd.DataFrame, settings: dict[str, Any]) -> np.ndarray:
    cfg = settings.get("insar_prior", {})
    velocity_col = "los_velocity_mm_year" if "los_velocity_mm_year" in insar.columns else "velocity_mm_year"
    velocity = np.abs(pd.to_numeric(insar.get(velocity_col, 0.0), errors="coerce").fillna(0.0).to_numpy(float))
    threshold = float(cfg.get("velocity_threshold_mm_year", 15.0))
    coherence = pd.to_numeric(insar.get("coherence", 1.0), errors="coerce").fillna(0.5).to_numpy(float)
    activity = np.clip(velocity / max(threshold, 1e-6), 0.0, 1.0) * np.clip(coherence, 0.0, 1.0)
    return activity
