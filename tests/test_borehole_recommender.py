from pathlib import Path

from src.core.settings import default_settings
from src.demo.generate_demo_data import generate_demo_data
from src.fusion.fusion_engine import run_fusion_pipeline
from src.io.borehole_loader import load_boreholes_file
from src.io.ert_loader import load_ert_file
from src.io.insar_loader import load_insar_file
from src.io.terrain_loader import load_terrain_file
from src.optimization.borehole_recommender import recommend_boreholes


def test_recommend_boreholes(tmp_path: Path):
    paths = generate_demo_data(tmp_path)
    terrain, _ = load_terrain_file(paths["terrain"])
    insar, _ = load_insar_file(paths["insar"])
    ert, _ = load_ert_file(paths["ert"])
    boreholes, _ = load_boreholes_file(paths["boreholes"])
    settings = default_settings()
    settings["grid"]["dx"] = 50
    settings["grid"]["dy"] = 50
    settings["grid"]["dz"] = 20
    settings["fusion"]["recommended_borehole_count"] = 4
    result = run_fusion_pipeline(terrain, insar, ert, boreholes, settings)
    recs = recommend_boreholes(result.model, boreholes, settings)
    assert len(recs) <= 4
    assert not recs.empty
    assert {"priority", "x", "y", "recommended_depth", "recommendation_reason"}.issubset(recs.columns)
    assert recs["recommended_depth"].gt(0).all()

