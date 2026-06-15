from src.inversion.cooperative_engine import run_cooperative_inversion
from src.inversion.validation import leave_one_borehole_out_validation, validation_summary
from tests.v2_helpers import load_forward_case


def test_leave_one_borehole_out_validation(tmp_path):
    _, electrodes, measurements, terrain, insar, boreholes, _ert, settings, *_ = load_forward_case(tmp_path)
    result = run_cooperative_inversion(electrodes, measurements, terrain, insar, boreholes, settings)
    table = leave_one_borehole_out_validation(result.model_dataframe, boreholes)
    summary = validation_summary(table)
    assert not table.empty
    assert {"borehole_id", "observed_lithology", "predicted_lithology", "correct"}.issubset(table.columns)
    assert 0 <= summary["leave_one_borehole_out_accuracy"] <= 1

