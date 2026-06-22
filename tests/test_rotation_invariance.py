import numpy as np

from PointCloudProcessingEngine.jrc_core import compute_accurate_3d_jrc
from PointCloudProcessingEngine.jrc_models import JRCConfig
from PointCloudProcessingEngine.jrc_validation import grid_to_points, sinusoidal_groove_surface


def test_sinusoidal_groove_is_rougher_across_grooves_than_along_them():
    surface = sinusoidal_groove_surface(amplitude=1.0, wavelength=12.0, nx=70, ny=50)
    config = JRCConfig(
        direction_start_deg=0.0,
        direction_stop_deg=180.0,
        direction_step_deg=90.0,
        profile_count=7,
        minimum_valid_profiles=3,
        bootstrap_iterations=20,
        calculate_local_map=False,
        calculate_resolution_analysis=False,
        minimum_grasselli_r2=0.0,
    )

    result = compute_accurate_3d_jrc(grid_to_points(surface), config, surface=surface)
    by_direction = {round(r.direction_deg): r for r in result.directional_results}

    assert np.isfinite(by_direction[0].geometry_equivalent_jrc)
    assert by_direction[0].geometry_equivalent_jrc > by_direction[90].geometry_equivalent_jrc or not by_direction[90].valid
    assert result.recommended_direction_deg == 0.0
