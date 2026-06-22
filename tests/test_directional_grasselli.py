import numpy as np

from PointCloudProcessingEngine.jrc_core import calculate_directional_grasselli, triangulate_surface
from PointCloudProcessingEngine.jrc_models import JRCConfig
from PointCloudProcessingEngine.jrc_validation import plane_surface


def test_directional_grasselli_plane_forward_reverse_shear():
    slope = 0.5
    surface = plane_surface(slope_x=slope, slope_y=0.0, nx=30, ny=24)
    facets = triangulate_surface(surface)
    config = JRCConfig(grasselli_angle_step_deg=1.0, minimum_grasselli_r2=0.0)

    forward = calculate_directional_grasselli(facets, 0.0, config)
    reverse = calculate_directional_grasselli(facets, 180.0, config)

    expected = np.degrees(np.arctan(slope))
    assert np.isclose(forward.theta_max_raw, expected, atol=1e-6)
    assert forward.facing_area_ratio > 0.99
    assert reverse.theta_max_raw == 0.0
    assert reverse.facing_area_ratio == 0.0


def test_triangulation_preserves_projected_area_for_complete_grid():
    surface = plane_surface(slope_x=0.1, slope_y=0.2, nx=11, ny=9, xlim=(0, 10), ylim=(0, 8))
    facets = triangulate_surface(surface)

    projected = sum(f.projected_area for f in facets)
    assert len(facets) == 2 * (surface.z.shape[0] - 1) * (surface.z.shape[1] - 1)
    assert np.isclose(projected, 80.0)
