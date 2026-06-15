import numpy as np

from src.inversion.borehole_prior import build_borehole_prior, project_hard_constraints
from src.inversion.mesh_builder import build_inversion_mesh
from tests.v2_helpers import load_forward_case


def test_borehole_hard_constraints_project_model(tmp_path):
    _, electrodes, _measurements, terrain, insar, boreholes, _ert, settings, *_ = load_forward_case(tmp_path)
    settings["borehole"] = {"hard_radius": 20, "soft_radius": 90}
    mesh = build_inversion_mesh(electrodes, terrain, settings, boreholes=boreholes, insar=insar)
    prior = build_borehole_prior(mesh, boreholes, settings)
    assert prior.hard_constraint_mask.any()
    m = np.full(mesh.n_cells, np.log(100000.0))
    projected = project_hard_constraints(m, prior)
    low, high = prior.hard_log_bounds
    assert (projected[prior.hard_constraint_mask] <= high[prior.hard_constraint_mask] + 1e-12).all()

