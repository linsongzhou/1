from pathlib import Path

from src.demo.generate_demo_data import generate_demo_data
from src.io.borehole_loader import load_boreholes_file
from src.io.ert_loader import load_ert_file
from src.io.insar_loader import load_insar_file
from src.io.terrain_loader import load_terrain_file


def test_demo_loaders(tmp_path: Path):
    paths = generate_demo_data(tmp_path)
    terrain, q_terrain = load_terrain_file(paths["terrain"])
    insar, q_insar = load_insar_file(paths["insar"])
    ert, q_ert = load_ert_file(paths["ert"])
    boreholes, q_bh = load_boreholes_file(paths["boreholes"])
    assert len(terrain) > 100
    assert len(insar) > 100
    assert len(ert) > 1000
    assert boreholes["borehole_id"].nunique() >= 4
    assert "velocity_stats" in q_insar
    assert "resistivity_stats" in q_ert
    assert q_bh["borehole_count"] >= 4
    assert q_terrain["row_count"] == len(terrain)

