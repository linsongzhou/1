from src.inversion.mesh_builder import build_inversion_mesh, estimate_memory_mb
from tests.v2_helpers import load_forward_case


def test_inversion_mesh_builder(tmp_path):
    _, electrodes, measurements, terrain, insar, boreholes, _ert, settings, *_ = load_forward_case(tmp_path)
    mesh = build_inversion_mesh(electrodes, terrain, settings, boreholes=boreholes, insar=insar)
    assert mesh.n_cells > 100
    assert mesh.n_cells <= settings["mesh"]["max_cells"] * 1.1
    assert mesh.depth.min() >= -settings["mesh"]["dz"]
    assert estimate_memory_mb(mesh, len(measurements)) > 0

