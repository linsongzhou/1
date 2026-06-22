import numpy as np

from PointCloudProcessingEngine.jrc_core import calculate_local_jrc_map
from PointCloudProcessingEngine.jrc_models import JRCConfig
from PointCloudProcessingEngine.jrc_validation import sinusoidal_groove_surface


def test_local_jrc_map_uses_nan_for_invalid_windows_not_zero():
    surface = sinusoidal_groove_surface(amplitude=0.8, wavelength=10.0, nx=70, ny=50, xlim=(0, 35), ylim=(0, 25))
    surface.valid_mask[:20, :20] = False
    surface.z[~surface.valid_mask] = np.nan
    config = JRCConfig(profile_count=5, minimum_valid_profiles=3, minimum_window_valid_ratio=0.80)

    result = calculate_local_jrc_map(surface, 0.0, window_size=10.0, window_step=5.0, config=config)

    assert result.local_jrc_map.size > 0
    assert np.isnan(result.local_jrc_map[~result.local_valid_mask]).all()
