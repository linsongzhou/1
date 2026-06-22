import numpy as np

from PointCloudProcessingEngine.jrc_core import analyze_jrc_resolution
from PointCloudProcessingEngine.jrc_models import JRCConfig
from PointCloudProcessingEngine.jrc_validation import sinusoidal_groove_surface


def test_resolution_analysis_returns_all_requested_levels():
    surface = sinusoidal_groove_surface(amplitude=0.5, wavelength=12.0, nx=80, ny=50)
    config = JRCConfig(
        profile_count=7,
        minimum_valid_profiles=3,
        bootstrap_iterations=10,
        calculate_local_map=False,
        calculate_resolution_analysis=False,
        resolution_multipliers=(1.0, 2.0, 3.0),
    )

    result = analyze_jrc_resolution(surface, 0.0, config)

    assert result.sampling_intervals.shape == (3,)
    assert result.recommended_jrc.shape == (3,)
    assert np.isfinite(result.sampling_intervals).all()
