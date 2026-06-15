import numpy as np

from src.inversion.cross_gradient import continuation_weight, cross_gradient
from src.inversion.mesh_builder import build_inversion_mesh
from tests.v2_helpers import load_forward_case


def test_cross_gradient_runs_and_can_be_disabled(tmp_path):
    _, electrodes, _measurements, terrain, insar, boreholes, _ert, settings, *_ = load_forward_case(tmp_path)
    mesh = build_inversion_mesh(electrodes, terrain, settings, boreholes=boreholes, insar=insar)
    m = np.linspace(4.0, 6.0, mesh.n_cells)
    g = np.linspace(0.1, 0.9, mesh.n_cells)
    out = cross_gradient(mesh, m, g)
    assert out["cross_gradient_value"] >= 0
    assert continuation_weight(0.5, 0) == 0.0
    assert continuation_weight(0.5, 3) > 0

