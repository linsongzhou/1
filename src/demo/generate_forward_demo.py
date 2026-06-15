from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.core.constants import DEMO_DIR
from src.core.project import ProjectConfig, save_project
from src.demo.generate_demo_data import terrain_elevation
from src.inversion.lightweight_dc_backend import LightweightDCKernelBackend
from src.inversion.mesh_builder import build_inversion_mesh
from src.inversion.survey_builder import build_dc_survey
from src.inversion.cooperative_engine import load_inversion_settings


def generate_forward_demo(output_dir: str | Path = DEMO_DIR / "forward_v2", seed: int = 7) -> dict[str, Path]:
    """Generate a deterministic forward-model synthetic dataset for V2.0."""
    rng = np.random.default_rng(seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    xs = np.linspace(0, 600, 31)
    ys = np.linspace(0, 420, 23)
    xx, yy = np.meshgrid(xs, ys)
    terrain = pd.DataFrame({"x": xx.ravel(), "y": yy.ravel(), "elevation": terrain_elevation(xx, yy).ravel()})
    electrodes = build_demo_electrodes()
    measurements = build_demo_measurements(electrodes)
    settings = load_inversion_settings()
    settings["mesh"]["dx"] = 45
    settings["mesh"]["dy"] = 45
    settings["mesh"]["dz"] = 20
    mesh = build_inversion_mesh(electrodes, terrain, settings)
    true_model = true_resistivity_model(mesh)
    survey_stub = build_dc_survey(electrodes, measurements)
    backend = LightweightDCKernelBackend()
    clean_log = backend.predict(survey_stub, mesh, np.log(true_model["true_resistivity_ohm_m"].to_numpy(float)))
    clean_rhoa = np.exp(clean_log)
    noise = rng.normal(0, 0.045, size=len(clean_rhoa))
    noisy_rhoa = clean_rhoa * np.exp(noise)
    measurements["apparent_resistivity_ohm_m"] = np.round(noisy_rhoa, 4)
    measurements["apparent_resistivity_clean_ohm_m"] = np.round(clean_rhoa, 4)
    measurements["current_a"] = 0.12
    measurements["voltage_v"] = np.round(noisy_rhoa * measurements["current_a"] * 1e-3, 8)
    measurements["std"] = np.round(np.abs(measurements["voltage_v"]) * 0.05 + 1e-4, 8)
    measurements["quality_flag"] = "forward_demo"
    boreholes = build_demo_boreholes()
    insar = build_demo_insar(rng)
    ert_points = true_model.rename(columns={"true_resistivity_ohm_m": "resistivity_ohm_m"})[["x", "y", "z", "resistivity_ohm_m"]].copy()
    ert_points["sensitivity"] = 0.85
    ert_points["inversion_error"] = 0.06
    paths = {
        "terrain": out / "terrain.csv",
        "electrodes": out / "electrodes.csv",
        "measurements": out / "ert_measurements.csv",
        "measurements_clean": out / "ert_measurements_clean.csv",
        "true_model": out / "true_model.csv",
        "ert_resistivity": out / "ert_resistivity_from_truth.csv",
        "boreholes": out / "boreholes.csv",
        "insar": out / "insar.csv",
        "settings": out / "inversion_settings.json",
        "project": out / "forward_demo_project.json",
        "notice": out / "README_FORWARD_DEMO.txt",
    }
    terrain.to_csv(paths["terrain"], index=False, encoding="utf-8-sig")
    electrodes.to_csv(paths["electrodes"], index=False, encoding="utf-8-sig")
    measurements.to_csv(paths["measurements"], index=False, encoding="utf-8-sig")
    clean = measurements.copy()
    clean["apparent_resistivity_ohm_m"] = clean["apparent_resistivity_clean_ohm_m"]
    clean.to_csv(paths["measurements_clean"], index=False, encoding="utf-8-sig")
    true_model.to_csv(paths["true_model"], index=False, encoding="utf-8-sig")
    ert_points.to_csv(paths["ert_resistivity"], index=False, encoding="utf-8-sig")
    boreholes.to_csv(paths["boreholes"], index=False, encoding="utf-8-sig")
    insar.to_csv(paths["insar"], index=False, encoding="utf-8-sig")
    import json

    paths["settings"].write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    config = ProjectConfig(
        project_name="GeoFusion3D V2.0 正演合成演示项目",
        description="由确定性正演模型生成的电法原始观测、钻孔和 InSAR 先验演示数据。",
        data_source_type="正演合成演示数据",
        working_directory=str(out),
        files={k: str(v) for k, v in paths.items() if k not in {"notice", "project"}},
    )
    save_project(config, paths["project"])
    paths["notice"].write_text("演示项目：数据由正演模型生成，仅用于测试软件流程和算法性能，不代表真实工程结论。\n", encoding="utf-8")
    return paths


def build_demo_electrodes() -> pd.DataFrame:
    rows = []
    eid = 1
    for line, y in enumerate(np.linspace(70, 350, 5), start=1):
        for x in np.linspace(40, 560, 24):
            z = float(terrain_elevation(np.array([x]), np.array([y]))[0])
            rows.append({"electrode_id": f"E{eid:03d}", "x": round(float(x), 3), "y": round(float(y), 3), "z": round(z, 3), "survey_line": f"L{line}"})
            eid += 1
    return pd.DataFrame(rows)


def build_demo_measurements(electrodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    mid = 1
    for _, line_df in electrodes.groupby("survey_line"):
        ids = line_df.sort_values("x")["electrode_id"].tolist()
        for spacing in [1, 2, 3, 4]:
            for i in range(0, len(ids) - 3 * spacing):
                rows.append(
                    {
                        "measurement_id": f"M{mid:04d}",
                        "a_id": ids[i],
                        "b_id": ids[i + spacing],
                        "m_id": ids[i + 2 * spacing],
                        "n_id": ids[i + 3 * spacing],
                        "current_a": 0.12,
                        "voltage_v": 0.0,
                        "apparent_resistivity_ohm_m": 100.0,
                        "std": 0.001,
                        "time_step": 0,
                        "quality_flag": "forward_demo",
                    }
                )
                mid += 1
    return pd.DataFrame(rows)


def true_resistivity_model(mesh) -> pd.DataFrame:
    c = mesh.cell_centers
    x, y, z, d = c[:, 0], c[:, 1], c[:, 2], mesh.depth
    rho = np.where(d < 35, 140.0, np.where(d < 95, 330.0, 180.0))
    low_center_y = 160 + 0.30 * x
    low_center_z = 210 - 0.055 * x
    low = np.exp(-((y - low_center_y) ** 2) / (2 * 42**2) - ((z - low_center_z) ** 2) / (2 * 32**2))
    high = np.exp(-((x - 145) ** 2) / (2 * 58**2) - ((y - 315) ** 2) / (2 * 46**2) - ((d - 65) ** 2) / (2 * 34**2))
    fractured = np.exp(-((x - 390) ** 2) / (2 * 42**2) - ((y - 275) ** 2) / (2 * 50**2) - ((d - 80) ** 2) / (2 * 28**2))
    rho = rho * (1 - 0.72 * low) * (1 - 0.55 * fractured) + 420 * high
    anomaly = np.clip(np.maximum(low, fractured), 0, 1)
    return pd.DataFrame({"x": x, "y": y, "z": z, "depth": d, "true_resistivity_ohm_m": np.maximum(rho, 12.0), "true_anomaly_g": anomaly})


def build_demo_boreholes() -> pd.DataFrame:
    collars = [("V2ZK01", 100, 105, 130), ("V2ZK02", 260, 210, 155), ("V2ZK03", 390, 280, 165), ("V2ZK04", 520, 120, 140), ("V2ZK05", 175, 335, 125)]
    rows = []
    for bh_id, x, y, total in collars:
        collar = float(terrain_elevation(np.array([x]), np.array([y]))[0])
        intervals = [(0, 28, "weathered_rock"), (28, 72, "sandstone"), (72, total, "limestone")]
        if bh_id in {"V2ZK02", "V2ZK03"}:
            intervals = [(0, 25, "weathered_rock"), (25, 62, "sandstone"), (62, 96, "fractured_zone"), (96, total, "limestone")]
        for top, bottom, lith in intervals:
            rows.append({"borehole_id": bh_id, "x": x, "y": y, "collar_elevation": collar, "top_depth": top, "bottom_depth": bottom, "lithology": lith, "core_recovery": 88, "rqd": 65 if lith != "fractured_zone" else 32, "fracture_level": 4 if lith == "fractured_zone" else 2, "description": "V2 正演合成钻孔"})
    df = pd.DataFrame(rows)
    df["top_elevation"] = df["collar_elevation"] - df["top_depth"]
    df["bottom_elevation"] = df["collar_elevation"] - df["bottom_depth"]
    return df


def build_demo_insar(rng) -> pd.DataFrame:
    rows = []
    for i in range(360):
        x = rng.uniform(0, 600)
        y = rng.uniform(0, 420)
        elev = float(terrain_elevation(np.array([x]), np.array([y]))[0])
        activity = np.exp(-((y - (165 + 0.30 * x)) ** 2) / (2 * 58**2)) * np.exp(-((x - 390) ** 2) / (2 * 180**2))
        los = -3 - 32 * activity + rng.normal(0, 1.8)
        rows.append({"point_id": f"V2PS{i+1:04d}", "x": x, "y": y, "elevation": elev, "los_velocity_mm_year": los, "velocity_mm_year": los, "cumulative_displacement_mm": los * 2.5 + rng.normal(0, 4), "coherence": np.clip(0.86 - 0.1 * activity + rng.normal(0, 0.035), 0.5, 0.98), "date": "2026-01-01", "track_type": "single_los", "incidence_angle_deg": 36.0, "heading_angle_deg": -12.0, "quality_flag": "forward_demo"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for key, path in generate_forward_demo().items():
        print(f"{key}: {path}")

