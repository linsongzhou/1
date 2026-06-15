from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing.interpolation import idw_interpolate


@dataclass
class InversionMesh:
    cell_centers: np.ndarray
    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    bounds: dict[str, float]
    surface_elevation: np.ndarray
    depth: np.ndarray
    active_mask: np.ndarray

    @property
    def n_cells(self) -> int:
        return int(self.cell_centers.shape[0])

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "x": self.cell_centers[:, 0],
                "y": self.cell_centers[:, 1],
                "z": self.cell_centers[:, 2],
                "surface_elevation": self.surface_elevation,
                "depth": self.depth,
                "active": self.active_mask,
            }
        )


def build_inversion_mesh(
    electrodes: pd.DataFrame,
    terrain: pd.DataFrame | None,
    settings: dict[str, Any],
    boreholes: pd.DataFrame | None = None,
    insar: pd.DataFrame | None = None,
) -> InversionMesh:
    """Build a compact tensor-like cell-center mesh for V2.0 inversion."""
    mesh_settings = settings.get("mesh", settings.get("grid", {}))
    dx = float(mesh_settings.get("dx", 40.0))
    dy = float(mesh_settings.get("dy", 40.0))
    dz = float(mesh_settings.get("dz", 18.0))
    padding = float(mesh_settings.get("padding_xy", 40.0))
    depth = float(mesh_settings.get("model_depth", 180.0))
    max_cells = int(mesh_settings.get("max_cells", mesh_settings.get("max_voxels", 18000)))
    xs = list(electrodes["x"].astype(float))
    ys = list(electrodes["y"].astype(float))
    zs = list(electrodes["z"].astype(float))
    for df in [terrain, boreholes, insar]:
        if df is not None and not df.empty:
            xs.extend(pd.to_numeric(df["x"], errors="coerce").dropna().tolist())
            ys.extend(pd.to_numeric(df["y"], errors="coerce").dropna().tolist())
            if "z" in df:
                zs.extend(pd.to_numeric(df["z"], errors="coerce").dropna().tolist())
            if "elevation" in df:
                zs.extend(pd.to_numeric(df["elevation"], errors="coerce").dropna().tolist())
            if "collar_elevation" in df:
                zs.extend(pd.to_numeric(df["collar_elevation"], errors="coerce").dropna().tolist())
    xmin, xmax = min(xs) - padding, max(xs) + padding
    ymin, ymax = min(ys) - padding, max(ys) + padding
    zmax = max(zs)
    zmin = zmax - depth
    nx = max(3, int(np.floor((xmax - xmin) / dx)) + 1)
    ny = max(3, int(np.floor((ymax - ymin) / dy)) + 1)
    nz = max(3, int(np.floor((zmax - zmin) / dz)) + 1)
    while nx * ny * nz > max_cells:
        dx *= 1.12
        dy *= 1.12
        dz *= 1.06
        nx = max(3, int(np.floor((xmax - xmin) / dx)) + 1)
        ny = max(3, int(np.floor((ymax - ymin) / dy)) + 1)
        nz = max(3, int(np.floor((zmax - zmin) / dz)) + 1)
    gx = np.linspace(xmin, xmax, nx)
    gy = np.linspace(ymin, ymax, ny)
    gz = np.linspace(zmin, zmax, nz)
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="xy")
    centers = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    if terrain is not None and not terrain.empty:
        surface, _, _ = idw_interpolate(
            terrain[["x", "y"]].to_numpy(float),
            terrain["elevation"].to_numpy(float),
            centers[:, :2],
            k=8,
            power=2,
            max_distance=None,
            fill_value=float(terrain["elevation"].median()),
        )
    else:
        surface = np.full(len(centers), zmax)
    cell_depth = surface - centers[:, 2]
    active = (cell_depth >= -dz * 0.5) & (cell_depth <= depth + dz * 0.5)
    centers = centers[active]
    surface = surface[active]
    cell_depth = cell_depth[active]
    return InversionMesh(
        cell_centers=centers,
        shape=(nx, ny, nz),
        spacing=(dx, dy, dz),
        bounds={"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax, "zmin": zmin, "zmax": zmax},
        surface_elevation=surface,
        depth=cell_depth,
        active_mask=np.ones(len(centers), dtype=bool),
    )


def estimate_memory_mb(mesh: InversionMesh, n_data: int) -> float:
    return float((mesh.n_cells * n_data * 8) / 1_000_000)

