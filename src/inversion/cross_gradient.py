from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def cross_gradient(mesh, m: np.ndarray, g: np.ndarray, k: int = 8) -> dict[str, np.ndarray | float]:
    """Compute an outer-loop cross-gradient consistency metric.

    Full SimPEG objective-function gradient/Hessian hooks are intentionally
    reserved for a future backend. This stable version computes local gradients
    on cell centers and returns a value and a consistency field for continuation.
    """
    grad_m = local_gradient(mesh.cell_centers, np.asarray(m, dtype=float), k=k)
    grad_g = local_gradient(mesh.cell_centers, np.asarray(g, dtype=float), k=k)
    cg_vec = np.cross(grad_m, grad_g)
    cg_norm = np.linalg.norm(cg_vec, axis=1)
    value = float(np.nanmean(cg_norm))
    scale = max(np.nanpercentile(cg_norm, 95), 1e-9)
    consistency = 1.0 - np.clip(cg_norm / scale, 0, 1)
    return {
        "cross_gradient_value": value,
        "cross_gradient_norm": cg_norm,
        "cross_gradient_consistency": consistency,
        "cross_gradient_gradient": np.zeros_like(grad_m),
    }


def local_gradient(points: np.ndarray, values: np.ndarray, k: int = 8) -> np.ndarray:
    tree = cKDTree(points)
    k_eff = min(max(4, k), len(points))
    _, idxs = tree.query(points, k=k_eff, workers=-1)
    grads = np.zeros((len(points), 3), dtype=float)
    for i, idx in enumerate(idxs):
        p = points[idx]
        v = values[idx]
        a = np.column_stack([p - p.mean(axis=0), np.ones(len(p))])
        try:
            coef, *_ = np.linalg.lstsq(a, v, rcond=None)
            grads[i] = coef[:3]
        except np.linalg.LinAlgError:
            grads[i] = 0.0
    return grads


def continuation_weight(base_weight: float, iteration: int, warmup: int = 2, max_multiplier: float = 1.0) -> float:
    if iteration <= 0:
        return 0.0
    factor = min(max(iteration / max(warmup, 1), 0.2), max_multiplier)
    return float(base_weight * factor)

