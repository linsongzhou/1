from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class ProfileTransform:
    """Project map coordinates onto a local tomography profile axis."""

    origin_xy: np.ndarray
    direction_xy: np.ndarray

    def project(self, points_xyz: np.ndarray) -> np.ndarray:
        xy = points_xyz[:, :2] - self.origin_xy[None, :]
        s = xy @ self.direction_xy
        return np.column_stack([s, points_xyz[:, 2]])


@dataclass
class TomographyGrid:
    """Cell-centered 2D profile grid for straight-ray travel-time tomography."""

    x_edges: np.ndarray
    z_edges: np.ndarray
    profile: ProfileTransform

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.z_edges) - 1, len(self.x_edges) - 1)

    @property
    def n_cells(self) -> int:
        nz, nx = self.shape
        return int(nx * nz)

    @property
    def dx(self) -> float:
        return float(np.median(np.diff(self.x_edges)))

    @property
    def dz(self) -> float:
        return float(np.median(np.diff(self.z_edges)))

    @property
    def cell_centers_profile(self) -> np.ndarray:
        xc = (self.x_edges[:-1] + self.x_edges[1:]) / 2.0
        zc = (self.z_edges[:-1] + self.z_edges[1:]) / 2.0
        xx, zz = np.meshgrid(xc, zc)
        return np.column_stack([xx.ravel(), zz.ravel()])

    @property
    def cell_centers_xyz(self) -> np.ndarray:
        prof = self.cell_centers_profile
        xy = self.profile.origin_xy[None, :] + prof[:, [0]] * self.profile.direction_xy[None, :]
        return np.column_stack([xy, prof[:, 1]])

    def to_dataframe(self, values: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
        xyz = self.cell_centers_xyz
        profile = self.cell_centers_profile
        df = pd.DataFrame(
            {
                "cell_id": np.arange(self.n_cells),
                "x": xyz[:, 0],
                "y": xyz[:, 1],
                "z": xyz[:, 2],
                "profile_distance_m": profile[:, 0],
            }
        )
        for key, value in (values or {}).items():
            df[key] = np.asarray(value)
        return df


@dataclass
class TomographySurvey:
    """Tomography source, receiver and travel-time observations."""

    sources: pd.DataFrame
    receivers: pd.DataFrame
    travel_times: pd.DataFrame
    source_profile: np.ndarray
    receiver_profile: np.ndarray
    source_index: np.ndarray
    receiver_index: np.ndarray
    std: np.ndarray

    @property
    def n_data(self) -> int:
        return int(len(self.travel_times))

    @property
    def observed_time_s(self) -> np.ndarray:
        return self.travel_times["travel_time_s"].to_numpy(float)


@dataclass
class TomographyPriors:
    """Optional priors and constraints for tomography inversion."""

    reference_slowness: np.ndarray | None = None
    prior_weight: np.ndarray | None = None
    regularization_weight: np.ndarray | None = None
    hard_mask: np.ndarray | None = None
    hard_slowness: np.ndarray | None = None
    insar_activity: np.ndarray | None = None
    borehole_weight: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class TomographyResult:
    """Computed tomography result and diagnostics."""

    grid: TomographyGrid
    survey: TomographySurvey
    ray_matrix: sparse.csr_matrix
    slowness_s_per_m: np.ndarray
    velocity_m_s: np.ndarray
    predicted_time_s: np.ndarray
    residual_s: np.ndarray
    convergence: pd.DataFrame
    model_dataframe: pd.DataFrame
    residual_dataframe: pd.DataFrame
    coverage: np.ndarray
    converged: bool
    message: str
    settings: dict[str, Any]
