from src.inversion.cooperative_engine import run_cooperative_inversion
from tests.v2_helpers import load_forward_case


def test_cooperative_engine_runs_with_and_without_priors(tmp_path):
    _, electrodes, measurements, terrain, insar, boreholes, _ert, settings, *_ = load_forward_case(tmp_path)
    result = run_cooperative_inversion(electrodes, measurements, terrain, insar, boreholes, settings)
    assert not result.model_dataframe.empty
    assert result.model_dataframe["resistivity_ohm_m"].gt(0).all()
    assert result.convergence_status.reason
    settings["cooperative"]["insar_prior_enabled"] = False
    settings["cooperative"]["cross_gradient_enabled"] = False
    result_no_insar = run_cooperative_inversion(electrodes, measurements, terrain, insar, boreholes, settings)
    assert not result_no_insar.model_dataframe.empty

