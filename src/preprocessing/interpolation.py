from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def idw_interpolate(
    source_xyz: np.ndarray,
    source_values: np.ndarray,
    target_xyz: np.ndarray,
    k: int = 8,
    power: float = 2.0,
    max_distance: float | None = None,
    fill_value: float | None = np.nan,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse-distance weighted interpolation.

    Returns interpolated values, nearest distance and neighbor count inside max_distance.
    """
    source_xyz = np.asarray(source_xyz, dtype=float)
    source_values = np.asarray(source_values, dtype=float)
    target_xyz = np.asarray(target_xyz, dtype=float)
    valid = np.isfinite(source_xyz).all(axis=1) & np.isfinite(source_values)
    if max_distance is not None:
        valid &= np.isfinite(max_distance)
    source_xyz = source_xyz[valid]
    source_values = source_values[valid]
    if len(source_xyz) == 0:
        n = len(target_xyz)
        return np.full(n, fill_value), np.full(n, np.inf), np.zeros(n, dtype=int)

    k_eff = min(max(1, k), len(source_xyz))
    tree = cKDTree(source_xyz)
    distances, indices = tree.query(target_xyz, k=k_eff, workers=-1)
    if k_eff == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    within = np.isfinite(distances)
    if max_distance is not None:
        within &= distances <= max_distance
    neighbor_count = within.sum(axis=1)
    nearest_distance = np.where(np.isfinite(distances[:, 0]), distances[:, 0], np.inf)
    weights = np.zeros_like(distances, dtype=float)
    exact = distances < 1e-9
    weights[within] = 1.0 / np.maximum(distances[within], 1e-9) ** power
    weights[exact] = 1e12
    values = source_values[indices]
    weighted_sum = np.sum(weights * values, axis=1)
    weight_sum = np.sum(weights, axis=1)
    result = np.divide(weighted_sum, weight_sum, out=np.full(len(target_xyz), fill_value), where=weight_sum > 0)
    return result, nearest_distance, neighbor_count


def nearest_values(source_xy: np.ndarray, source_values: np.ndarray, target_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(np.asarray(source_xy, dtype=float))
    dist, idx = tree.query(np.asarray(target_xy, dtype=float), k=1, workers=-1)
    return np.asarray(source_values)[idx], dist

