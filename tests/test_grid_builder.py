from pathlib import Path

from src.core.settings import default_settings
from src.demo.generate_demo_data import generate_demo_data
from src.io.borehole_loader import load_boreholes_file
from src.io.ert_loader import load_ert_file
from src.io.insar_loader import load_insar_file
from src.io.terrain_loader import load_terrain_file
from src.preprocessing.grid_builder import build_voxel_grid


def test_build_voxel_grid(tmp_path: Path):
    paths = generate_demo_data(tmp_path)
    terrain, _ = load_terrain_file(paths["terrain"])
    insar, _ = load_insar_file(paths["insar"])
    ert, _ = load_ert_file(paths["ert"])
    boreholes, _ = load_boreholes_file(paths["boreholes"])
    settings = default_settings()
    settings["grid"]["max_voxels"] = 25000
    grid = build_voxel_grid(terrain, insar, ert, boreholes, settings)
    assert not grid.empty
    assert {"x", "y", "z", "surface_elevation", "depth", "voxel_id"}.issubset(grid.columns)
    assert len(grid) <= settings["grid"]["max_voxels"] * 1.1
    assert grid["depth"].max() > 50

