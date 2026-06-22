from PointCloudProcessingEngine.jrc_core import calculate_directional_grasselli, triangulate_surface
from PointCloudProcessingEngine.jrc_models import JRCConfig
from PointCloudProcessingEngine.jrc_validation import sawtooth_surface


def test_sawtooth_forward_reverse_are_not_identical():
    surface = sawtooth_surface(amplitude=1.0, wavelength=8.0, nx=80, ny=30, xlim=(0, 32), ylim=(0, 12))
    facets = triangulate_surface(surface)
    config = JRCConfig(grasselli_angle_step_deg=1.0, minimum_grasselli_r2=0.0)

    forward = calculate_directional_grasselli(facets, 0.0, config)
    reverse = calculate_directional_grasselli(facets, 180.0, config)

    assert forward.facing_area_ratio != reverse.facing_area_ratio
    assert forward.theta_max_raw != reverse.theta_max_raw
