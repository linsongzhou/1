import numpy as np

from PointCloudProcessingEngine.jrc_core import back_calculate_jrc_from_direct_shear
from PointCloudProcessingEngine.jrc_models import DirectShearRecord


def test_direct_shear_back_calculation_round_trip():
    true_jrc = 10.0
    normal = 1.0
    jcs = 10.0
    basic_phi = 30.0
    peak_tau = normal * np.tan(np.deg2rad(basic_phi + true_jrc * np.log10(jcs / normal)))
    record = DirectShearRecord("A", 0.0, normal, peak_tau, jcs, basic_phi)

    result = back_calculate_jrc_from_direct_shear([record])

    assert result.valid
    assert np.isclose(result.back_calculated_jrc[0], true_jrc, atol=1e-10)
    assert np.isclose(result.specimen_summary["A"]["median"], true_jrc, atol=1e-10)
