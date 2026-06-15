from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.tomography.geometry import dataframe_to_xyz, fit_profile_transform
from src.tomography.models import TomographyGrid


def build_tomography_grid(
    sources: pd.DataFrame,
    receivers: pd.DataFrame,
    settings: dict[str, Any],
) -> TomographyGrid:
    """Build a 2D profile grid for travel-time tomography.

    Coordinates are projected onto the dominant survey line. The grid remains
    compatible with the 3D app because every cell keeps x, y and z coordinates.
    """
    transform = fit_profile_transform(sources, receivers)
    source_profile = transform.project(dataframe_to_xyz(sources))
    receiver_profile = transform.project(dataframe_to_xyz(receivers))
    all_profile = np.vstack([source_profile, receiver_profile])
    grid_cfg = settings.get("grid", {})
    dx = float(grid_cfg.get("dx", 15.0))
    dz = float(grid_cfg.get("dz", 10.0))
    padding_x = float(grid_cfg.get("padding_x", 20.0))
    padding_z = float(grid_cfg.get("padding_z", 12.0))
    max_cells = int(grid_cfg.get("max_cells", 6000))
    xmin, xmax = float(all_profile[:, 0].min() - padding_x), float(all_profile[:, 0].max() + padding_x)
    zmin, zmax = float(all_profile[:, 1].min() - padding_z), float(all_profile[:, 1].max() + padding_z)
    nx = max(3, int(np.ceil((xmax - xmin) / dx)))
    nz = max(3, int(np.ceil((zmax - zmin) / dz)))
    while nx * nz > max_cells:
        dx *= 1.12
        dz *= 1.08
        nx = max(3, int(np.ceil((xmax - xmin) / dx)))
        nz = max(3, int(np.ceil((zmax - zmin) / dz)))
    x_edges = np.linspace(xmin, xmax, nx + 1)
    z_edges = np.linspace(zmin, zmax, nz + 1)
    return TomographyGrid(x_edges=x_edges, z_edges=z_edges, profile=transform)


def estimate_tomography_memory_mb(n_data: int, n_cells: int, fill_ratio: float = 0.08) -> float:
    """Approximate sparse ray matrix memory."""
    nnz = max(int(n_data * n_cells * fill_ratio), n_data)
    return float((nnz * (8 + 4) + (n_data + 1) * 4) / 1_000_000)
