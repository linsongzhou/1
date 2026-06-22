from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class JRCGrid:
    z: np.ndarray
    x: np.ndarray
    y: np.ndarray
    valid_mask: np.ndarray
    dx: float
    dy: float
    lateral_unit: str = "unit"
    height_unit: str = "unit"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class JRCSurfaceData:
    surface: JRCGrid
    source_point_count: int
    valid_point_count: int
    preprocessing_note: str


@dataclass
class JRCParameterResult:
    symbol: str
    name_cn: str
    value: float
    unit: str
    valid: bool
    method: str
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DirectionalProfile:
    direction_deg: float
    offset: float
    distance: np.ndarray
    height: np.ndarray
    valid_mask: np.ndarray
    physical_length: float
    sampling_interval: float
    valid_length_ratio: float = 1.0
    warnings: list[str] = field(default_factory=list)


@dataclass
class JRCModelDefinition:
    model_id: str
    display_name: str
    formula_text: str
    requires_length: bool
    expected_z2_range: tuple[float, float] | None
    expected_sampling_interval: float | None
    source_note: str


@dataclass
class DirectionalZ2Result:
    direction_deg: float
    profiles: list[DirectionalProfile]
    profile_z2: np.ndarray
    profile_jrc: np.ndarray
    profile_lengths: np.ndarray
    profile_sampling_intervals: np.ndarray
    z2_median: float
    z2_mean: float
    z2_std: float
    z2_iqr: float
    jrc_median: float
    jrc_mean: float
    jrc_std: float
    jrc_iqr: float
    valid_profile_count: int
    rejected_profile_count: int
    valid: bool
    warnings: list[str] = field(default_factory=list)


@dataclass
class SurfaceFacet:
    vertices: np.ndarray
    centroid: np.ndarray
    normal: np.ndarray
    actual_area: float
    projected_area: float
    slope_x: float
    slope_y: float


@dataclass
class DirectionalGrasselliResult:
    direction_deg: float
    theta_thresholds: np.ndarray
    observed_area_ratio: np.ndarray
    fitted_area_ratio: np.ndarray
    A0: float
    theta_max_raw: float
    theta_max_robust: float
    theta_max_fit: float
    C: float
    fit_r2: float
    fit_rmse: float
    facing_area_ratio: float
    weighted_apparent_dip_global: float
    weighted_apparent_dip_facing: float
    grasselli_index: float
    grasselli_index_with_a0: float
    valid: bool
    warnings: list[str] = field(default_factory=list)


@dataclass
class BootstrapResult:
    median: float
    std: float
    confidence_low: float
    confidence_high: float
    valid_iterations: int
    failed_iterations: int


@dataclass
class DirectionalJRCResult:
    direction_deg: float
    z2_result: DirectionalZ2Result
    grasselli_result: DirectionalGrasselliResult
    jrc_z2_raw: float
    jrc_z2_clipped: float
    geometry_equivalent_jrc: float
    calibrated_jrc: float
    confidence_low: float
    confidence_high: float
    valid: bool
    quality_level: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class LocalJRCResult:
    local_jrc_map: np.ndarray
    local_x: np.ndarray
    local_y: np.ndarray
    local_valid_mask: np.ndarray
    local_median: float
    local_mean: float
    local_std: float
    local_iqr: float
    local_p05: float
    local_p95: float
    coefficient_of_variation: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class ResolutionAnalysisResult:
    spacing_multipliers: np.ndarray
    sampling_intervals: np.ndarray
    recommended_jrc: np.ndarray
    z2_median: np.ndarray
    grasselli_index: np.ndarray
    theta_max_fit: np.ndarray
    C: np.ndarray
    relative_changes: np.ndarray
    converged: bool
    stable_range: tuple[float, float] | None
    current_resolution_sufficient: bool
    warnings: list[str] = field(default_factory=list)


@dataclass
class DirectShearRecord:
    specimen_id: str
    direction_deg: float
    normal_stress: float
    peak_shear_stress: float
    jcs: float
    basic_friction_angle_deg: float


@dataclass
class DirectShearBackCalculationResult:
    records: list[DirectShearRecord]
    back_calculated_jrc: np.ndarray
    specimen_summary: dict[str, dict[str, float]]
    valid: bool
    warnings: list[str] = field(default_factory=list)


@dataclass
class JRCConfig:
    direction_start_deg: float = 0.0
    direction_stop_deg: float = 180.0
    direction_step_deg: float = 5.0
    profile_count: int = 15
    profile_spacing: float | None = None
    profile_sampling_interval: float | None = None
    minimum_profile_length_ratio: float = 0.70
    minimum_valid_profiles: int = 5
    z2_model_id: str = "classic_log_z2_model"
    grasselli_angle_step_deg: float = 0.5
    theta_max_quantile: float = 0.995
    minimum_grasselli_r2: float = 0.90
    calculate_local_map: bool = True
    local_window_size: float | None = None
    local_window_step: float | None = None
    minimum_window_valid_ratio: float = 0.80
    calculate_resolution_analysis: bool = True
    resolution_multipliers: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 4.0)
    bootstrap_iterations: int = 500
    confidence_level: float = 0.95
    engineering_clip_range: tuple[float, float] | None = (0.0, 20.0)


@dataclass
class JRCAnalysisResult:
    directional_results: list[DirectionalJRCResult]
    recommended_direction_deg: float
    recommended_jrc: float
    recommended_jrc_type: str
    jrc_max: float
    jrc_min: float
    jrc_median: float
    anisotropy_index: float
    local_result: LocalJRCResult | None
    resolution_result: ResolutionAnalysisResult | None
    calibration_result: Any | None
    quality_level: str
    warnings: list[str]
    metadata: dict[str, Any]
    intermediate_results: dict[str, Any]


WARNING_CODES = {
    "INSUFFICIENT_PROFILES",
    "LOW_VALID_AREA",
    "POOR_GRASSELLI_FIT",
    "NO_RESOLUTION_CONVERGENCE",
    "HIGH_DIRECTIONAL_VARIABILITY",
    "HIGH_SPATIAL_HETEROGENEITY",
    "MODEL_OUT_OF_RANGE",
    "LEGACY_FORMULA_USED",
    "MECHANICAL_CALIBRATION_UNAVAILABLE",
    "INVALID_DIRECT_SHEAR_DATA",
}
