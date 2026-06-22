import numpy as np

from PointCloudProcessingEngine.jrc_core import calculate_profile_z2, extract_directional_profiles
from PointCloudProcessingEngine.jrc_validation import make_grid_from_function


def test_directional_profiles_use_physical_distance_on_rectangular_grid():
    slope_x = 0.25
    slope_y = -0.10
    surface = make_grid_from_function(
        lambda x, y: slope_x * x + slope_y * y,
        nx=41,
        ny=31,
        xlim=(0.0, 20.0),
        ylim=(0.0, 10.0),
    )

    profiles = extract_directional_profiles(
        surface,
        direction_deg=0.0,
        requested_profile_count=7,
        sampling_interval=0.5,
        minimum_valid_length_ratio=0.90,
    )

    assert len(profiles) == 7
    z2_values = np.array([calculate_profile_z2(p.distance, p.height) for p in profiles])
    assert np.all(np.isfinite(z2_values))
    assert np.allclose(z2_values, abs(slope_x), atol=1e-6)


def test_directional_profiles_do_not_cross_invalid_hole():
    surface = make_grid_from_function(
        lambda x, y: 0.2 * x,
        nx=61,
        ny=41,
        xlim=(0.0, 30.0),
        ylim=(0.0, 20.0),
    )
    hole = (surface.x[None, :] > 12.0) & (surface.x[None, :] < 18.0)
    surface.valid_mask = surface.valid_mask & ~np.repeat(hole, surface.z.shape[0], axis=0)
    surface.z[~surface.valid_mask] = np.nan

    profiles = extract_directional_profiles(
        surface,
        direction_deg=0.0,
        requested_profile_count=5,
        sampling_interval=0.5,
        minimum_valid_length_ratio=0.10,
    )

    assert profiles
    assert all(p.physical_length < 18.0 for p in profiles)
