from pathlib import Path

from src.core.settings import default_settings
from src.demo.generate_demo_data import generate_demo_data
from src.fusion.fusion_engine import run_fusion_pipeline
from src.io.borehole_loader import load_boreholes_file
from src.io.ert_loader import load_ert_file
from src.io.insar_loader import load_insar_file
from src.io.terrain_loader import load_terrain_file


def test_fusion_pipeline_runs(tmp_path: Path):
    paths = generate_demo_data(tmp_path)
    terrain, _ = load_terrain_file(paths["terrain"])
    insar, _ = load_insar_file(paths["insar"])
    ert, _ = load_ert_file(paths["ert"])
    boreholes, _ = load_boreholes_file(paths["boreholes"])
    settings = default_settings()
    settings["grid"]["dx"] = 45
    settings["grid"]["dy"] = 45
    settings["grid"]["dz"] = 18
    settings["grid"]["max_voxels"] = 18000
    result = run_fusion_pipeline(terrain, insar, ert, boreholes, settings)
    model = result.model
    required = {
        "resistivity_ohm_m",
        "ert_confidence",
        "insar_activity",
        "fusion_anomaly_probability",
        "conflict_index",
        "uncertainty_index",
        "final_category",
    }
    assert required.issubset(model.columns)
    assert model["fusion_anomaly_probability"].between(0, 1).all()
    assert model["uncertainty_index"].between(0, 1).all()
    assert len(result.summary["category_counts"]) > 0

