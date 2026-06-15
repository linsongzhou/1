from __future__ import annotations

import numpy as np
import pandas as pd

from src.tomography.models import ProfileTransform


def fit_profile_transform(sources: pd.DataFrame, receivers: pd.DataFrame) -> ProfileTransform:
    """Fit a stable local profile axis from source and receiver map coordinates."""
    points = pd.concat([sources[["x", "y"]], receivers[["x", "y"]]], ignore_index=True).to_numpy(float)
    origin = np.nanmean(points, axis=0)
    centered = points - origin[None, :]
    if len(points) < 2 or np.linalg.norm(centered) == 0:
        direction = np.array([1.0, 0.0])
    else:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        direction = vh[0]
        if direction[0] < 0:
            direction = -direction
    direction = direction / (np.linalg.norm(direction) + 1e-12)
    return ProfileTransform(origin_xy=origin, direction_xy=direction)


def dataframe_to_xyz(df: pd.DataFrame) -> np.ndarray:
    return df[["x", "y", "z"]].to_numpy(float)
