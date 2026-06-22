import numpy as np

from PointCloudProcessingEngine.jrc_core import calculate_profile_z2


def test_profile_z2_uses_real_distance_and_removes_duplicates():
    distance = np.array([0.0, 1.0, 1.0, 3.0, 6.0])
    height = 2.0 * distance

    z2 = calculate_profile_z2(distance, height)

    assert np.isclose(z2, 2.0)


def test_profile_z2_returns_nan_for_insufficient_unique_distance():
    distance = np.array([0.0, 0.0, 0.0])
    height = np.array([0.0, 1.0, 2.0])

    assert np.isnan(calculate_profile_z2(distance, height))
