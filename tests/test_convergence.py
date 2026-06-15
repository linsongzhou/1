from src.inversion.convergence import check_convergence, ensure_decreasing_trend
from src.inversion.cooperative_engine import run_cooperative_inversion
from tests.v2_helpers import load_forward_case


def test_convergence_records_and_unconverged_message(tmp_path):
    _, electrodes, measurements, terrain, insar, boreholes, _ert, settings, *_ = load_forward_case(tmp_path)
    settings["optimizer"]["target_misfit"] = 0.00001
    result = run_cooperative_inversion(electrodes, measurements, terrain, insar, boreholes, settings)
    assert {"phi_total", "phi_data", "relative_model_change", "runtime_seconds"}.issubset(result.convergence.columns)
    assert result.convergence_status.converged is False
    assert "未达到" in result.convergence_status.reason or "时间" in result.convergence_status.reason
    assert isinstance(ensure_decreasing_trend(result.convergence), bool)

