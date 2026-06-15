from pathlib import Path

from src.demo.generate_forward_demo import generate_forward_demo
from src.inversion.cooperative_engine import load_inversion_settings
from src.io.borehole_loader import load_boreholes_file
from src.io.ert_electrode_loader import load_electrodes_file
from src.io.ert_loader import load_ert_file
from src.io.ert_measurement_loader import load_ert_measurements_file
from src.io.insar_loader import load_insar_file
from src.io.terrain_loader import load_terrain_file


def load_forward_case(tmp_path: Path):
    paths = generate_forward_demo(tmp_path / "forward")
    electrodes, q_e = load_electrodes_file(paths["electrodes"])
    measurements, q_m = load_ert_measurements_file(paths["measurements"], electrodes)
    terrain, _ = load_terrain_file(paths["terrain"])
    insar, _ = load_insar_file(paths["insar"])
    boreholes, _ = load_boreholes_file(paths["boreholes"])
    ert, _ = load_ert_file(paths["ert_resistivity"])
    settings = load_inversion_settings(paths["settings"])
    settings["mesh"]["dx"] = 75
    settings["mesh"]["dy"] = 75
    settings["mesh"]["dz"] = 35
    settings["mesh"]["max_cells"] = 2500
    settings["optimizer"]["max_iterations"] = 5
    settings["cooperative"]["maximum_outer_iterations"] = 2
    settings["cooperative"]["minimum_iterations"] = 1
    return paths, electrodes, measurements, terrain, insar, boreholes, ert, settings, q_e, q_m

