from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing.interpolation import idw_interpolate


def estimate_bounds(
    terrain: pd.DataFrame | None,
    insar: pd.DataFrame | None,
    ert: pd.DataFrame | None,
    boreholes: pd.DataFrame | None,
    model_depth: float,
) -> dict[str, float]:
    """Estimate common modeling bounds from all loaded datasets."""
    xs, ys, zs = [], [], []
    for df in [terrain, insar, ert, boreholes]:
        if df is None or df.empty:
            continue
        if "x" in df:
            xs.extend(pd.to_numeric(df["x"], errors="coerce").dropna().tolist())
        if "y" in df:
            ys.extend(pd.to_numeric(df["y"], errors="coerce").dropna().tolist())
        if "z" in df:
            zs.extend(pd.to_numeric(df["z"], errors="coerce").dropna().tolist())
        if "elevation" in df:
            zs.extend(pd.to_numeric(df["elevation"], errors="coerce").dropna().tolist())
        if "collar_elevation" in df:
            zs.extend(pd.to_numeric(df["collar_elevation"], errors="coerce").dropna().tolist())
        if "bottom_elevation" in df:
            zs.extend(pd.to_numeric(df["bottom_elevation"], errors="coerce").dropna().tolist())
    if not xs or not ys:
        raise ValueError("无法建立网格：至少需要包含 x、y 坐标的数据。")
    xmin, xmax = float(np.nanmin(xs)), float(np.nanmax(xs))
    ymin, ymax = float(np.nanmin(ys)), float(np.nanmax(ys))
    margin_x = max((xmax - xmin) * 0.03, 1.0)
    margin_y = max((ymax - ymin) * 0.03, 1.0)
    zmax = float(np.nanmax(zs)) if zs else 0.0
    zmin = min(float(np.nanmin(zs)) if zs else zmax - model_depth, zmax - model_depth)
    return {
        "xmin": xmin - margin_x,
        "xmax": xmax + margin_x,
        "ymin": ymin - margin_y,
        "ymax": ymax + margin_y,
        "zmin": zmin,
        "zmax": zmax,
    }


def build_voxel_grid(
    terrain: pd.DataFrame | None,
    insar: pd.DataFrame | None,
    ert: pd.DataFrame | None,
    boreholes: pd.DataFrame | None,
    settings: dict[str, Any],
) -> pd.DataFrame:
    """Create a terrain-aware 3D voxel grid with basic geometry fields."""
    grid_settings = settings["grid"]
    dx = float(grid_settings["dx"])
    dy = float(grid_settings["dy"])
    dz = float(grid_settings["dz"])
    max_voxels = int(grid_settings["max_voxels"])
    model_depth = float(grid_settings["model_depth"])
    clip = bool(grid_settings.get("clip_to_terrain", True))
    bounds = estimate_bounds(terrain, insar, ert, boreholes, model_depth)

    nx = max(2, int(math.floor((bounds["xmax"] - bounds["xmin"]) / dx)) + 1)
    ny = max(2, int(math.floor((bounds["ymax"] - bounds["ymin"]) / dy)) + 1)
    nz = max(2, int(math.floor((bounds["zmax"] - bounds["zmin"]) / dz)) + 1)
    expected = nx * ny * nz
    if expected > max_voxels:
        scale = (expected / max_voxels) ** (1 / 3)
        dx *= scale
        dy *= scale
        dz *= scale
        nx = max(2, int(math.floor((bounds["xmax"] - bounds["xmin"]) / dx)) + 1)
        ny = max(2, int(math.floor((bounds["ymax"] - bounds["ymin"]) / dy)) + 1)
        nz = max(2, int(math.floor((bounds["zmax"] - bounds["zmin"]) / dz)) + 1)

    x = np.linspace(bounds["xmin"], bounds["xmax"], nx)
    y = np.linspace(bounds["ymin"], bounds["ymax"], ny)
    z = np.linspace(bounds["zmin"], bounds["zmax"], nz)
    xx, yy, zz = np.meshgrid(x, y, z, indexing="xy")
    grid = pd.DataFrame({"x": xx.ravel(), "y": yy.ravel(), "z": zz.ravel()})

    if terrain is not None and not terrain.empty:
        terrain_xyz = terrain[["x", "y"]].to_numpy(float)
        surface, surface_dist, _ = idw_interpolate(
            terrain_xyz,
            terrain["elevation"].to_numpy(float),
            grid[["x", "y"]].to_numpy(float),
            k=8,
            power=2,
            max_distance=None,
            fill_value=float(terrain["elevation"].median()),
        )
    else:
        surface = np.full(len(grid), bounds["zmax"])
        surface_dist = np.zeros(len(grid))
    grid["surface_elevation"] = surface
    grid["depth"] = grid["surface_elevation"] - grid["z"]
    grid["terrain_distance"] = surface_dist
    if clip:
        grid = grid[(grid["depth"] >= -dz * 0.5) & (grid["depth"] <= model_depth + dz * 0.5)].copy()
    grid["voxel_id"] = np.arange(len(grid), dtype=int)
    grid.attrs["spacing"] = {"dx": dx, "dy": dy, "dz": dz}
    grid.attrs["bounds"] = bounds
    return grid.reset_index(drop=True)

