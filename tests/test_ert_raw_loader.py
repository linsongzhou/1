import pandas as pd

from src.io.ert_measurement_loader import filter_measurements_by_quality
from tests.v2_helpers import load_forward_case


def test_ert_raw_loader_checks_ids_and_error_model(tmp_path):
    _, electrodes, measurements, *_rest, q_e, q_m = load_forward_case(tmp_path)
    assert q_e["electrode_count"] == len(electrodes)
    assert q_m["measurement_count"] == len(measurements)
    assert "effective_std" in measurements.columns
    assert measurements["effective_std"].gt(0).all()
    cleaned = filter_measurements_by_quality(measurements)
    assert len(cleaned) == len(measurements)

