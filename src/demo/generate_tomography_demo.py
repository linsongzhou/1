from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.tomography.grid import build_tomography_grid
from src.tomography.ray_matrix import build_straight_ray_matrix
from src.tomography.sirt import velocity_to_slowness
from src.tomography.workflow import default_tomography_settings
from src.io.tomography_loader import build_tomography_survey


def generate_tomography_demo(output_dir: str | Path) -> dict[str, Path]:
    """Generate a deterministic cross-hole travel-time tomography demo case."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    settings = default_tomography_settings()
    settings["grid"].update({"dx": 12.0, "dz": 8.0, "padding_x": 20.0, "padding_z": 10.0, "max_cells": 4200})
    settings["inversion"].update({"max_iterations": 55, "initial_velocity_m_s": 2200.0, "target_rmse_s": 0.0018})

    sources = _points("S", x=0.0, y=0.0, z_values=np.linspace(92, -90, 12))
    receivers = _points("R", x=420.0, y=12.0, z_values=np.linspace(88, -96, 15))
    measurements = _measurement_pairs(sources, receivers)
    survey = build_tomography_survey(sources, receivers, measurements)
    grid = build_tomography_grid(sources, receivers, settings)
    survey.source_profile = grid.profile.project(sources[["x", "y", "z"]].to_numpy(float))
    survey.receiver_profile = grid.profile.project(receivers[["x", "y", "z"]].to_numpy(float))
    velocity = _true_velocity(grid)
    ray_matrix = build_straight_ray_matrix(grid, survey, oversampling=4.0)
    true_time = ray_matrix @ velocity_to_slowness(velocity)
    noise = 0.0012 * np.sin(np.arange(len(true_time)) * 1.73) + 0.0005 * np.cos(np.arange(len(true_time)) * 0.41)
    measurements["true_travel_time_s"] = true_time
    measurements["travel_time_s"] = true_time + noise
    measurements["std"] = np.maximum(np.abs(measurements["travel_time_s"]) * 0.02, 0.0007)
    measurements["quality_flag"] = "tomography_demo"
    true_model = grid.to_dataframe({"true_velocity_m_s": velocity, "true_slowness_s_per_m": velocity_to_slowness(velocity)})
    boreholes = _demo_boreholes()
    insar = _demo_insar()

    paths = {
        "sources": out / "tomography_sources.csv",
        "receivers": out / "tomography_receivers.csv",
        "travel_times": out / "tomography_travel_times.csv",
        "true_model": out / "tomography_true_model.csv",
        "boreholes": out / "tomography_boreholes.csv",
        "insar": out / "tomography_insar.csv",
        "settings": out / "tomography_settings.json",
        "manifest": out / "tomography_manifest.json",
    }
    sources.to_csv(paths["sources"], index=False, encoding="utf-8-sig")
    receivers.to_csv(paths["receivers"], index=False, encoding="utf-8-sig")
    measurements.to_csv(paths["travel_times"], index=False, encoding="utf-8-sig")
    true_model.to_csv(paths["true_model"], index=False, encoding="utf-8-sig")
    boreholes.to_csv(paths["boreholes"], index=False, encoding="utf-8-sig")
    insar.to_csv(paths["insar"], index=False, encoding="utf-8-sig")
    paths["settings"].write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["manifest"].write_text(
        json.dumps(
            {
                "name": "GeoFusion3D 层析成像正演演示数据",
                "notice": "演示项目：数据由正演模型生成，仅用于测试软件流程和算法性能，不代表真实工程结论。",
                "files": {key: str(path.name) for key, path in paths.items() if key != "manifest"},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return paths


def _points(prefix: str, x: float, y: float, z_values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "point_id": [f"{prefix}{i + 1:02d}" for i in range(len(z_values))],
            "x": x,
            "y": y,
            "z": z_values,
            "point_type": "source" if prefix == "S" else "receiver",
        }
    )


def _measurement_pairs(sources: pd.DataFrame, receivers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    count = 1
    for _, src in sources.iterrows():
        for _, rec in receivers.iterrows():
            if abs(float(src["z"]) - float(rec["z"])) <= 165 or count % 4 == 0:
                rows.append(
                    {
                        "measurement_id": f"T{count:04d}",
                        "source_id": src["point_id"],
                        "receiver_id": rec["point_id"],
                        "travel_time_s": 0.1,
                        "std": 0.001,
                    }
                )
                count += 1
    return pd.DataFrame(rows)


def _true_velocity(grid) -> np.ndarray:
    centers = grid.cell_centers_profile
    x = centers[:, 0]
    z = centers[:, 1]
    velocity = np.full(grid.n_cells, 2450.0)
    velocity[z > 45] = 1850.0
    velocity[(z <= 45) & (z > -35)] = 2450.0
    velocity[z <= -35] = 3050.0
    low_zone = (np.abs((x - 210.0) - 0.8 * (z + 10.0)) < 42.0) & (z < 55) & (z > -82)
    high_block = ((x - 330.0) ** 2 / 50.0**2 + (z + 15.0) ** 2 / 34.0**2) < 1.0
    fracture = ((x - 150.0) ** 2 / 35.0**2 + (z + 42.0) ** 2 / 28.0**2) < 1.0
    velocity[low_zone] = 1450.0
    velocity[fracture] = 1250.0
    velocity[high_block] = 3650.0
    return velocity


def _demo_boreholes() -> pd.DataFrame:
    rows = []
    for bh_id, x in [("BH-T1", 120.0), ("BH-T2", 250.0), ("BH-T3", 355.0)]:
        collar = 100.0
        intervals = [
            (0, 48, "覆盖层"),
            (48, 112, "强风化岩体"),
            (112, 178, "完整灰岩"),
        ]
        if bh_id == "BH-T2":
            intervals[1] = (48, 126, "破碎含水带")
        for top, bottom, lithology in intervals:
            rows.append(
                {
                    "borehole_id": bh_id,
                    "x": x,
                    "y": x / 35.0,
                    "collar_elevation": collar,
                    "top_depth": top,
                    "bottom_depth": bottom,
                    "top_elevation": collar - top,
                    "bottom_elevation": collar - bottom,
                    "lithology": lithology,
                    "rqd": 35 if "破碎" in lithology else 70,
                    "description": "层析成像演示钻孔",
                }
            )
    return pd.DataFrame(rows)


def _demo_insar() -> pd.DataFrame:
    xs = np.linspace(40, 390, 22)
    rows = []
    for i, x in enumerate(xs):
        activity = np.exp(-((x - 210.0) ** 2) / (2 * 72.0**2))
        rows.append(
            {
                "point_id": f"TI{i + 1:03d}",
                "x": x,
                "y": x / 35.0,
                "elevation": 102.0 - 0.03 * x,
                "los_velocity_mm_year": -4.0 - 22.0 * activity,
                "velocity_mm_year": -4.0 - 22.0 * activity,
                "cumulative_displacement_mm": 10.0 + 58.0 * activity,
                "coherence": 0.78 + 0.12 * np.cos(i / 4.0),
                "quality_flag": "tomography_demo",
            }
        )
    return pd.DataFrame(rows)
