from src.inversion.insar_prior import build_insar_prior
from src.inversion.mesh_builder import build_inversion_mesh
from tests.v2_helpers import load_forward_case


def test_insar_prior_depth_decay_and_disable(tmp_path):
    _, electrodes, _measurements, terrain, insar, boreholes, _ert, settings, *_ = load_forward_case(tmp_path)
    mesh = build_inversion_mesh(electrodes, terrain, settings, boreholes=boreholes, insar=insar)
    prior = build_insar_prior(mesh, insar, settings)
    shallow = prior.activity_3d[mesh.depth < 30].mean()
    deep = prior.activity_3d[mesh.depth > 100].mean()
    assert shallow >= deep
    disabled = build_insar_prior(mesh, None, settings)
    assert disabled.activity_3d.sum() == 0

