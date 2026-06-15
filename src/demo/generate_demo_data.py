from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.constants import DEMO_DIR
from src.core.project import demo_project_config, save_project
from src.core.settings import default_settings, save_settings


def terrain_elevation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 285 + 0.055 * x - 0.018 * y + 8 * np.sin(x / 160) + 5 * np.cos(y / 140)


def anomaly_centerline_y(x: np.ndarray) -> np.ndarray:
    return 185 + 0.28 * x


def anomaly_center_z(x: np.ndarray) -> np.ndarray:
    return 205 - 0.055 * x


def generate_demo_data(output_dir: str | Path = DEMO_DIR, seed: int = 42) -> dict[str, Path]:
    """Generate a complete synthetic demonstration project."""
    rng = np.random.default_rng(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Terrain grid
    xs = np.linspace(0, 600, 31)
    ys = np.linspace(0, 420, 23)
    xx, yy = np.meshgrid(xs, ys)
    zz = terrain_elevation(xx, yy)
    terrain = pd.DataFrame({"x": xx.ravel(), "y": yy.ravel(), "elevation": zz.ravel()})

    # InSAR points concentrated near surface activity above the anomaly.
    insar_rows = []
    for i in range(360):
        x = rng.uniform(0, 600)
        y = rng.uniform(0, 420)
        elev = float(terrain_elevation(np.array([x]), np.array([y]))[0])
        dy = y - anomaly_centerline_y(np.array([x]))[0]
        activity = np.exp(-(dy**2) / (2 * 55**2)) * np.exp(-((x - 360) ** 2) / (2 * 190**2))
        velocity = -4 - 34 * activity + rng.normal(0, 2.2)
        cumulative = velocity * 2.7 + rng.normal(0, 5)
        coherence = np.clip(0.84 - 0.10 * activity + rng.normal(0, 0.045), 0.45, 0.98)
        insar_rows.append(
            {
                "point_id": f"PS{i+1:04d}",
                "x": round(x, 3),
                "y": round(y, 3),
                "elevation": round(elev, 3),
                "velocity_mm_year": round(velocity, 3),
                "cumulative_displacement_mm": round(cumulative, 3),
                "coherence": round(coherence, 3),
                "quality_flag": "demo",
            }
        )
    insar = pd.DataFrame(insar_rows)

    # ERT inverted points: 3D grid with a dipping low-resistivity band and a compact high-resistivity block.
    ex = np.linspace(25, 575, 23)
    ey = np.linspace(25, 395, 17)
    depths = np.linspace(15, 175, 13)
    ert_rows = []
    for x in ex:
        for y in ey:
            surface = float(terrain_elevation(np.array([x]), np.array([y]))[0])
            for depth in depths:
                z = surface - depth
                dy = y - anomaly_centerline_y(np.array([x]))[0]
                dz = z - anomaly_center_z(np.array([x]))[0]
                low_body = np.exp(-(dy**2) / (2 * 40**2) - (dz**2) / (2 * 30**2))
                high_body = np.exp(-((x - 130) ** 2) / (2 * 55**2) - ((y - 315) ** 2) / (2 * 48**2) - ((depth - 70) ** 2) / (2 * 32**2))
                base = 230 + 0.25 * depth + 20 * np.sin(x / 95)
                resistivity = base * (1 - 0.78 * low_body) + 360 * high_body + rng.normal(0, 11)
                resistivity = max(18, resistivity)
                sensitivity = float(np.clip(0.95 * np.exp(-depth / 230) + rng.normal(0, 0.04), 0.35, 1.0))
                inversion_error = float(np.clip(0.06 + 0.18 * (1 - sensitivity) + rng.normal(0, 0.015), 0.02, 0.35))
                ert_rows.append(
                    {
                        "x": round(float(x), 3),
                        "y": round(float(y), 3),
                        "z": round(float(z), 3),
                        "resistivity_ohm_m": round(float(resistivity), 3),
                        "sensitivity": round(sensitivity, 3),
                        "inversion_error": round(inversion_error, 3),
                        "survey_line": f"L{int(y // 50) + 1}",
                        "quality_flag": "demo",
                    }
                )
    ert = pd.DataFrame(ert_rows)

    # Boreholes with intervals. Some intersect the low-resistivity fractured zone.
    collars = [
        ("ZK01", 90, 95, 125),
        ("ZK02", 230, 170, 155),
        ("ZK03", 350, 285, 170),
        ("ZK04", 485, 330, 150),
        ("ZK05", 530, 105, 130),
        ("ZK06", 165, 340, 120),
    ]
    bh_rows = []
    for bh_id, x, y, depth_total in collars:
        collar = float(terrain_elevation(np.array([x]), np.array([y]))[0])
        boundaries = [0, 25, 62, 95, depth_total]
        liths = ["weathered_rock", "sandstone", "limestone", "mudstone"]
        center_y = anomaly_centerline_y(np.array([x]))[0]
        anomaly_depth = collar - anomaly_center_z(np.array([x]))[0]
        if abs(y - center_y) < 65 and 35 < anomaly_depth < depth_total - 10:
            boundaries = sorted(set([0, 24, max(30, anomaly_depth - 12), min(depth_total - 8, anomaly_depth + 16), depth_total]))
            liths = ["weathered_rock", "sandstone", "fractured_zone", "limestone"][: len(boundaries) - 1]
            if bh_id == "ZK03":
                liths[min(2, len(liths) - 1)] = "weak_interlayer"
        for top, bottom, lith in zip(boundaries[:-1], boundaries[1:], liths):
            bh_rows.append(
                {
                    "borehole_id": bh_id,
                    "x": x,
                    "y": y,
                    "collar_elevation": round(collar, 3),
                    "top_depth": round(float(top), 3),
                    "bottom_depth": round(float(bottom), 3),
                    "lithology": lith,
                    "water_level_depth": 42,
                    "core_recovery": round(float(rng.uniform(72, 96)), 1),
                    "rqd": round(float(rng.uniform(38, 88)), 1),
                    "fracture_level": 4 if lith in {"fractured_zone", "weak_interlayer"} else int(rng.integers(1, 3)),
                    "description": "演示项目自动生成分层",
                }
            )
    boreholes = pd.DataFrame(bh_rows)

    paths = {
        "terrain": out_dir / "terrain.csv",
        "insar": out_dir / "insar.csv",
        "ert": out_dir / "ert_resistivity.csv",
        "boreholes": out_dir / "boreholes.csv",
        "project": out_dir / "demo_project.json",
        "settings": out_dir / "settings.json",
        "notice": out_dir / "README_DEMO.txt",
    }
    terrain.to_csv(paths["terrain"], index=False, encoding="utf-8-sig")
    insar.to_csv(paths["insar"], index=False, encoding="utf-8-sig")
    ert.to_csv(paths["ert"], index=False, encoding="utf-8-sig")
    boreholes.to_csv(paths["boreholes"], index=False, encoding="utf-8-sig")
    settings = default_settings()
    save_settings(settings, paths["settings"])
    config = demo_project_config()
    save_project(config, paths["project"])
    paths["notice"].write_text(
        "演示项目：数据由程序自动生成，仅用于展示软件流程，不代表任何真实工程。\n"
        "当前使用演示数据，仅用于软件功能展示，不代表真实工程结论。\n",
        encoding="utf-8",
    )
    (out_dir / "manifest.json").write_text(
        json.dumps({k: str(v) for k, v in paths.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return paths


if __name__ == "__main__":
    generated = generate_demo_data()
    for name, path in generated.items():
        print(f"{name}: {path}")

