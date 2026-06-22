from __future__ import annotations

from dataclasses import replace
from math import ceil
from typing import Any

import numpy as np
from scipy import ndimage, optimize
from scipy.interpolate import griddata

from .jrc_models import (
    BootstrapResult,
    DirectShearBackCalculationResult,
    DirectShearRecord,
    DirectionalGrasselliResult,
    DirectionalJRCResult,
    DirectionalProfile,
    DirectionalZ2Result,
    JRCAnalysisResult,
    JRCConfig,
    JRCGrid,
    JRCModelDefinition,
    JRCParameterResult,
    JRCSurfaceData,
    LocalJRCResult,
    ResolutionAnalysisResult,
    SurfaceFacet,
)


EPS = 1e-12


JRC_MODELS: dict[str, JRCModelDefinition] = {
    "legacy_power_model": JRCModelDefinition(
        model_id="legacy_power_model",
        display_name="Legacy power Z2 model",
        formula_text="JRC = 51.85 * Z2^0.6 - 10.37",
        requires_length=False,
        expected_z2_range=None,
        expected_sampling_interval=None,
        source_note="Original model used by jrc_from_profile in this software; retained for reproducibility.",
    ),
    "classic_log_z2_model": JRCModelDefinition(
        model_id="classic_log_z2_model",
        display_name="Classic log Z2 model",
        formula_text="JRC = 32.2 + 32.47 * log10(Z2)",
        requires_length=False,
        expected_z2_range=None,
        expected_sampling_interval=None,
        source_note="Common engineering Z2-to-JRC relation. Use as geometry-equivalent baseline unless calibrated.",
    ),
    "legacy_z2_length_model": JRCModelDefinition(
        model_id="legacy_z2_length_model",
        display_name="Legacy Z2/L model",
        formula_text="JRC = 32.2 + 32.47 * log10(Z2 / L)",
        requires_length=True,
        expected_z2_range=None,
        expected_sampling_interval=None,
        source_note=(
            "Legacy compatibility formula. The current code divides dimensionless Z2 by length, "
            "which has unresolved dimensional and source issues; not recommended as default."
        ),
    ),
}


def finite_iqr(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(np.percentile(values, 75) - np.percentile(values, 25))


def center_surface(surface: JRCGrid) -> JRCGrid:
    z = np.asarray(surface.z, dtype=float).copy()
    mask = np.asarray(surface.valid_mask, dtype=bool).copy()
    if np.any(mask):
        z[mask] -= float(np.mean(z[mask]))
    z[~mask] = np.nan
    return replace(surface, z=z, valid_mask=mask)


def validate_jrc_surface(surface: JRCGrid) -> None:
    if surface.z.ndim != 2:
        raise ValueError("Surface z must be a 2D array.")
    if surface.valid_mask.shape != surface.z.shape:
        raise ValueError("valid_mask shape must match z.")
    if surface.dx <= 0 or surface.dy <= 0:
        raise ValueError("dx and dy must be positive.")
    if not np.any(surface.valid_mask):
        raise ValueError("Surface contains no valid point.")
    if not np.isfinite(surface.z[surface.valid_mask]).all():
        raise ValueError("Valid surface heights contain NaN or Inf.")
    if len(surface.x) != surface.z.shape[1] or len(surface.y) != surface.z.shape[0]:
        raise ValueError("x/y coordinates do not match surface dimensions.")
    if not np.all(np.diff(surface.x) > 0) or not np.all(np.diff(surface.y) > 0):
        raise ValueError("x/y coordinates must be strictly increasing.")


def build_jrc_surface_grid(
    points: np.ndarray,
    target_spacing: float | None = None,
    target_nx: int | None = None,
    maximum_cells: int = 250000,
) -> JRCGrid:
    points = np.asarray(points, dtype=float)
    points = points[np.isfinite(points).all(axis=1)]
    if points.ndim != 2 or points.shape[1] < 3 or len(points) < 3:
        raise ValueError("At least three finite XYZ points are required.")

    xmin, xmax = float(np.min(points[:, 0])), float(np.max(points[:, 0]))
    ymin, ymax = float(np.min(points[:, 1])), float(np.max(points[:, 1]))
    x_span = xmax - xmin
    y_span = ymax - ymin
    if x_span <= 0 or y_span <= 0:
        raise ValueError("Point cloud X/Y spans must be positive.")

    if target_spacing is not None and target_spacing > 0:
        spacing = float(target_spacing)
    elif target_nx is not None and target_nx and target_nx > 1:
        spacing = x_span / max(int(target_nx) - 1, 1)
    else:
        point_area = x_span * y_span / max(len(points), 1)
        spacing = max(np.sqrt(point_area), min(x_span, y_span) / 180.0)

    nx = int(np.floor(x_span / spacing)) + 1
    ny = int(np.floor(y_span / spacing)) + 1
    nx = max(nx, 3)
    ny = max(ny, 3)

    if nx * ny > maximum_cells:
        scale = np.sqrt((nx * ny) / maximum_cells)
        spacing *= scale
        nx = max(3, int(np.floor(x_span / spacing)) + 1)
        ny = max(3, int(np.floor(y_span / spacing)) + 1)

    x = np.linspace(xmin, xmax, nx)
    y = np.linspace(ymin, ymax, ny)
    grid_x, grid_y = np.meshgrid(x, y)
    z = griddata((points[:, 0], points[:, 1]), points[:, 2], (grid_x, grid_y), method="linear")
    valid_mask = np.isfinite(z)
    coverage = float(np.mean(valid_mask)) if valid_mask.size else 0.0
    dx = float(np.mean(np.diff(x)))
    dy = float(np.mean(np.diff(y)))
    return JRCGrid(
        z=z,
        x=x,
        y=y,
        valid_mask=valid_mask,
        dx=dx,
        dy=dy,
        metadata={
            "interpolation": "linear_griddata_no_nearest_fill",
            "coverage_ratio": coverage,
            "source_point_count": int(len(points)),
            "target_spacing": spacing,
            "nx": int(nx),
            "ny": int(ny),
        },
    )


def build_jrc_surface_data(points: np.ndarray, target_spacing: float | None = None, target_nx: int | None = None) -> JRCSurfaceData:
    surface = build_jrc_surface_grid(points, target_spacing=target_spacing, target_nx=target_nx)
    return JRCSurfaceData(
        surface=surface,
        source_point_count=int(len(points)),
        valid_point_count=int(np.sum(surface.valid_mask)),
        preprocessing_note="Input points are assumed to be processed ROI/top-surface points; JRC grid uses linear interpolation only.",
    )


def _contiguous_true_segments(mask: np.ndarray) -> list[slice]:
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    padded = np.r_[False, mask, False]
    changes = np.diff(padded.astype(int))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    return [slice(int(s), int(e)) for s, e in zip(starts, ends) if e > s]


def extract_directional_profiles(
    surface: JRCGrid,
    direction_deg: float,
    profile_spacing: float | None = None,
    sampling_interval: float | None = None,
    requested_profile_count: int | None = None,
    minimum_valid_length_ratio: float = 0.70,
) -> list[DirectionalProfile]:
    validate_jrc_surface(surface)
    theta = np.deg2rad(direction_deg)
    s = np.array([np.cos(theta), np.sin(theta)], dtype=float)
    n = np.array([-np.sin(theta), np.cos(theta)], dtype=float)
    corners = np.array(
        [
            [surface.x[0], surface.y[0]],
            [surface.x[-1], surface.y[0]],
            [surface.x[-1], surface.y[-1]],
            [surface.x[0], surface.y[-1]],
        ],
        dtype=float,
    )
    u_corners = corners @ s
    v_corners = corners @ n
    u_min, u_max = float(np.min(u_corners)), float(np.max(u_corners))
    v_min, v_max = float(np.min(v_corners)), float(np.max(v_corners))

    sampling = float(sampling_interval) if sampling_interval and sampling_interval > 0 else min(surface.dx, surface.dy)
    if requested_profile_count is not None and requested_profile_count > 0:
        count = max(1, int(requested_profile_count))
        offsets = np.linspace(v_min, v_max, count + 2)[1:-1] if count > 1 else np.array([(v_min + v_max) * 0.5])
    else:
        spacing = float(profile_spacing) if profile_spacing and profile_spacing > 0 else max(surface.dx, surface.dy) * 5.0
        offsets = np.arange(v_min + spacing * 0.5, v_max, spacing)
        if offsets.size == 0:
            offsets = np.array([(v_min + v_max) * 0.5])

    u_values = np.arange(u_min, u_max + sampling * 0.5, sampling)
    profiles: list[DirectionalProfile] = []
    z_for_interp = np.where(surface.valid_mask, surface.z, np.nan)
    valid_float = surface.valid_mask.astype(float)

    for offset in offsets:
        xy = u_values[:, None] * s[None, :] + float(offset) * n[None, :]
        xq = xy[:, 0]
        yq = xy[:, 1]
        inside = (xq >= surface.x[0]) & (xq <= surface.x[-1]) & (yq >= surface.y[0]) & (yq <= surface.y[-1])
        cols = (xq - surface.x[0]) / surface.dx
        rows = (yq - surface.y[0]) / surface.dy
        interp_valid = ndimage.map_coordinates(valid_float, [rows, cols], order=1, mode="constant", cval=0.0, prefilter=False) >= 0.999
        heights = ndimage.map_coordinates(z_for_interp, [rows, cols], order=1, mode="constant", cval=np.nan, prefilter=False)
        valid = inside & interp_valid & np.isfinite(heights)
        inside_count = int(np.sum(inside))
        if inside_count < 3:
            continue
        for seg in _contiguous_true_segments(valid):
            distance = u_values[seg] - u_values[seg][0]
            height = heights[seg]
            if distance.size < 3:
                continue
            physical_length = float(distance[-1] - distance[0])
            valid_length_ratio = float(distance.size / max(inside_count, 1))
            if physical_length <= sampling * 2 or valid_length_ratio < minimum_valid_length_ratio:
                continue
            profiles.append(
                DirectionalProfile(
                    direction_deg=float(direction_deg),
                    offset=float(offset),
                    distance=distance.copy(),
                    height=height.copy(),
                    valid_mask=np.ones(distance.shape, dtype=bool),
                    physical_length=physical_length,
                    sampling_interval=float(np.median(np.diff(distance))),
                    valid_length_ratio=valid_length_ratio,
                )
            )
    return profiles


def calculate_profile_z2(distance: np.ndarray, height: np.ndarray) -> float:
    distance = np.asarray(distance, dtype=float)
    height = np.asarray(height, dtype=float)
    mask = np.isfinite(distance) & np.isfinite(height)
    distance = distance[mask]
    height = height[mask]
    if distance.size < 3:
        return float("nan")
    order = np.argsort(distance)
    distance = distance[order]
    height = height[order]
    keep = np.r_[True, np.diff(distance) > EPS]
    distance = distance[keep]
    height = height[keep]
    if distance.size < 3:
        return float("nan")
    delta_s = np.diff(distance)
    delta_z = np.diff(height)
    valid = delta_s > EPS
    if np.sum(valid) < 2:
        return float("nan")
    slope = delta_z[valid] / delta_s[valid]
    return float(np.sqrt(np.mean(slope**2)))


def predict_jrc_from_z2(
    z2: float,
    model_id: str,
    profile_length: float | None = None,
    sampling_interval: float | None = None,
) -> JRCParameterResult:
    model = JRC_MODELS.get(model_id)
    if model is None:
        return JRCParameterResult("JRC", "几何等效JRC", float("nan"), "1", False, model_id, [f"Unknown JRC model: {model_id}"])
    warnings: list[str] = []
    if not np.isfinite(z2) or z2 <= 0:
        return JRCParameterResult("JRC", "几何等效JRC", float("nan"), "1", False, model_id, ["Z2 must be positive for logarithmic/power JRC prediction."])
    if model.expected_z2_range is not None:
        lo, hi = model.expected_z2_range
        if not (lo <= z2 <= hi):
            warnings.append("MODEL_OUT_OF_RANGE")
    if model_id == "legacy_power_model":
        value = 51.85 * (float(z2) ** 0.6) - 10.37
        warnings.append("LEGACY_FORMULA_USED")
    elif model_id == "classic_log_z2_model":
        value = 32.2 + 32.47 * np.log10(float(z2))
    elif model_id == "legacy_z2_length_model":
        if profile_length is None or profile_length <= 0:
            return JRCParameterResult("JRC", "几何等效JRC", float("nan"), "1", False, model_id, ["Profile length is required for legacy_z2_length_model."])
        value = 32.2 + 32.47 * np.log10(abs(float(z2)) / float(profile_length))
        warnings.extend(["LEGACY_FORMULA_USED", "MODEL_OUT_OF_RANGE"])
    else:
        value = float("nan")
    return JRCParameterResult(
        symbol="JRC",
        name_cn="几何等效JRC",
        value=float(value),
        unit="1",
        valid=np.isfinite(value),
        method=model_id,
        warnings=warnings,
        metadata={
            "model_id": model_id,
            "formula_text": model.formula_text,
            "profile_length": profile_length,
            "sampling_interval": sampling_interval,
            "source_note": model.source_note,
        },
    )


def calculate_directional_z2(surface: JRCGrid, direction_deg: float, config: JRCConfig) -> DirectionalZ2Result:
    profiles = extract_directional_profiles(
        surface,
        direction_deg=direction_deg,
        profile_spacing=config.profile_spacing,
        sampling_interval=config.profile_sampling_interval,
        requested_profile_count=config.profile_count,
        minimum_valid_length_ratio=config.minimum_profile_length_ratio,
    )
    z2_values: list[float] = []
    jrc_values: list[float] = []
    lengths: list[float] = []
    intervals: list[float] = []
    warnings: list[str] = []
    for profile in profiles:
        z2 = calculate_profile_z2(profile.distance, profile.height)
        z2_values.append(z2)
        lengths.append(profile.physical_length)
        intervals.append(profile.sampling_interval)
        predicted = predict_jrc_from_z2(z2, config.z2_model_id, profile.physical_length, profile.sampling_interval)
        jrc_values.append(predicted.value if predicted.valid else np.nan)
        warnings.extend(predicted.warnings)

    z2_arr = np.asarray(z2_values, dtype=float)
    jrc_arr = np.asarray(jrc_values, dtype=float)
    valid = np.isfinite(z2_arr) & np.isfinite(jrc_arr)
    valid_count = int(np.sum(valid))
    requested = int(config.profile_count) if config.profile_count else len(profiles)
    rejected = max(requested - valid_count, 0)
    if valid_count < config.minimum_valid_profiles:
        warnings.append("INSUFFICIENT_PROFILES")
    z2_valid = z2_arr[valid]
    jrc_valid = jrc_arr[valid]
    return DirectionalZ2Result(
        direction_deg=float(direction_deg),
        profiles=profiles,
        profile_z2=z2_arr,
        profile_jrc=jrc_arr,
        profile_lengths=np.asarray(lengths, dtype=float),
        profile_sampling_intervals=np.asarray(intervals, dtype=float),
        z2_median=float(np.median(z2_valid)) if z2_valid.size else float("nan"),
        z2_mean=float(np.mean(z2_valid)) if z2_valid.size else float("nan"),
        z2_std=float(np.std(z2_valid, ddof=1)) if z2_valid.size > 1 else float("nan"),
        z2_iqr=finite_iqr(z2_valid),
        jrc_median=float(np.median(jrc_valid)) if jrc_valid.size else float("nan"),
        jrc_mean=float(np.mean(jrc_valid)) if jrc_valid.size else float("nan"),
        jrc_std=float(np.std(jrc_valid, ddof=1)) if jrc_valid.size > 1 else float("nan"),
        jrc_iqr=finite_iqr(jrc_valid),
        valid_profile_count=valid_count,
        rejected_profile_count=rejected,
        valid=valid_count >= config.minimum_valid_profiles,
        warnings=sorted(set(warnings)),
    )


def _facet_from_triangle(points: np.ndarray) -> SurfaceFacet | None:
    v1 = points[1] - points[0]
    v2 = points[2] - points[0]
    normal_raw = np.cross(v1, v2)
    norm = float(np.linalg.norm(normal_raw))
    if norm <= EPS:
        return None
    normal = normal_raw / norm
    if normal[2] < 0:
        normal = -normal
    actual_area = 0.5 * norm
    projected_area = 0.5 * abs(np.cross(v1[:2], v2[:2]))
    a_matrix = np.column_stack([points[:, 0], points[:, 1], np.ones(3)])
    try:
        slope_x, slope_y, _ = np.linalg.solve(a_matrix, points[:, 2])
    except np.linalg.LinAlgError:
        return None
    return SurfaceFacet(
        vertices=points.copy(),
        centroid=np.mean(points, axis=0),
        normal=normal,
        actual_area=float(actual_area),
        projected_area=float(projected_area),
        slope_x=float(slope_x),
        slope_y=float(slope_y),
    )


def triangulate_surface(surface: JRCGrid, diagonal_mode: str = "alternating") -> list[SurfaceFacet]:
    validate_jrc_surface(surface)
    facets: list[SurfaceFacet] = []
    x = surface.x
    y = surface.y
    z = surface.z
    mask = surface.valid_mask
    for r in range(z.shape[0] - 1):
        for c in range(z.shape[1] - 1):
            if not (mask[r, c] and mask[r, c + 1] and mask[r + 1, c] and mask[r + 1, c + 1]):
                continue
            p00 = np.array([x[c], y[r], z[r, c]], dtype=float)
            p10 = np.array([x[c + 1], y[r], z[r, c + 1]], dtype=float)
            p01 = np.array([x[c], y[r + 1], z[r + 1, c]], dtype=float)
            p11 = np.array([x[c + 1], y[r + 1], z[r + 1, c + 1]], dtype=float)
            use_main = True
            if diagonal_mode == "alternating":
                use_main = (r + c) % 2 == 0
            elif diagonal_mode in ("anti", "backslash"):
                use_main = False
            triangles = ((p00, p10, p11), (p00, p11, p01)) if use_main else ((p00, p10, p01), (p10, p11, p01))
            for tri in triangles:
                facet = _facet_from_triangle(np.vstack(tri))
                if facet is not None and facet.projected_area > EPS:
                    facets.append(facet)
    return facets


def grasselli_area_model(alpha: np.ndarray, A0: float, theta_max: float, C: float) -> np.ndarray:
    ratio = np.clip((theta_max - alpha) / max(theta_max, EPS), 0.0, None)
    return A0 * ratio**C


def calculate_directional_grasselli(facets: list[SurfaceFacet], direction_deg: float, config: JRCConfig) -> DirectionalGrasselliResult:
    warnings: list[str] = []
    total_area = float(sum(f.projected_area for f in facets))
    if not facets or total_area <= EPS:
        return DirectionalGrasselliResult(
            direction_deg, np.array([]), np.array([]), np.array([]), np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0.0, np.nan, np.nan, np.nan, np.nan, False, ["LOW_VALID_AREA"]
        )
    theta = np.deg2rad(direction_deg)
    sx, sy = float(np.cos(theta)), float(np.sin(theta))
    gradients = np.array([f.slope_x * sx + f.slope_y * sy for f in facets], dtype=float)
    areas = np.array([f.projected_area for f in facets], dtype=float)
    facing = gradients > 0
    if not np.any(facing):
        thresholds = np.array([0.0])
        observed = np.array([0.0])
        return DirectionalGrasselliResult(
            direction_deg, thresholds, observed, observed.copy(), 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, ["No facing facets for this shear direction."]
        )
    theta_star = np.degrees(np.arctan(gradients[facing]))
    facing_areas = areas[facing]
    theta_max_raw = float(np.max(theta_star))
    theta_max_robust = float(np.quantile(theta_star, config.theta_max_quantile))
    theta_max_used = max(theta_max_robust, config.grasselli_angle_step_deg)
    thresholds = np.arange(0.0, theta_max_used + config.grasselli_angle_step_deg * 0.5, config.grasselli_angle_step_deg)
    observed = np.array([np.sum(facing_areas[theta_star >= alpha]) / total_area for alpha in thresholds], dtype=float)
    A0_initial = float(np.clip(observed[0], 0.0, 1.0))
    facing_area_ratio = A0_initial
    weighted_global = float(np.sum(theta_star * facing_areas) / total_area)
    weighted_facing = float(np.sum(theta_star * facing_areas) / max(np.sum(facing_areas), EPS))

    if thresholds.size < 4 or A0_initial <= EPS or theta_max_used <= EPS:
        warnings.append("POOR_GRASSELLI_FIT")
        return DirectionalGrasselliResult(
            direction_deg, thresholds, observed, np.full_like(observed, np.nan), A0_initial, theta_max_raw, theta_max_robust, np.nan, np.nan, np.nan, np.nan, facing_area_ratio, weighted_global, weighted_facing, np.nan, np.nan, False, warnings
        )
    try:
        lower_theta = max(float(np.max(thresholds)) * 1.001, EPS)
        upper_theta = max(theta_max_raw * 1.25, lower_theta + config.grasselli_angle_step_deg)
        popt, _ = optimize.curve_fit(
            grasselli_area_model,
            thresholds,
            observed,
            p0=(A0_initial, max(theta_max_used, lower_theta), 2.0),
            bounds=([0.0, lower_theta, 0.05], [1.0, upper_theta, 30.0]),
            maxfev=20000,
        )
        A0, theta_max_fit, C = [float(v) for v in popt]
        fitted = grasselli_area_model(thresholds, A0, theta_max_fit, C)
        residual = observed - fitted
        ss_res = float(np.sum(residual**2))
        ss_tot = float(np.sum((observed - np.mean(observed)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > EPS else 1.0
        rmse = float(np.sqrt(np.mean(residual**2)))
    except Exception as exc:
        warnings.extend(["POOR_GRASSELLI_FIT", f"Grasselli fit failed: {exc}"])
        return DirectionalGrasselliResult(
            direction_deg, thresholds, observed, np.full_like(observed, np.nan), A0_initial, theta_max_raw, theta_max_robust, np.nan, np.nan, np.nan, np.nan, facing_area_ratio, weighted_global, weighted_facing, np.nan, np.nan, False, warnings
        )
    if r2 < config.minimum_grasselli_r2:
        warnings.append("POOR_GRASSELLI_FIT")
    grasselli_index = theta_max_fit / (C + 1.0)
    grasselli_index_with_a0 = A0 * theta_max_fit / (C + 1.0)
    return DirectionalGrasselliResult(
        direction_deg=float(direction_deg),
        theta_thresholds=thresholds,
        observed_area_ratio=observed,
        fitted_area_ratio=fitted,
        A0=A0,
        theta_max_raw=theta_max_raw,
        theta_max_robust=theta_max_robust,
        theta_max_fit=theta_max_fit,
        C=C,
        fit_r2=float(r2),
        fit_rmse=rmse,
        facing_area_ratio=facing_area_ratio,
        weighted_apparent_dip_global=weighted_global,
        weighted_apparent_dip_facing=weighted_facing,
        grasselli_index=float(grasselli_index),
        grasselli_index_with_a0=float(grasselli_index_with_a0),
        valid=bool(np.isfinite(r2) and r2 >= config.minimum_grasselli_r2),
        warnings=warnings,
    )


def bootstrap_directional_jrc(directional_result: DirectionalJRCResult, iterations: int, confidence_level: float, seed: int = 42) -> BootstrapResult:
    rng = np.random.default_rng(seed)
    values = np.asarray(directional_result.z2_result.profile_jrc, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0 or iterations <= 0:
        return BootstrapResult(np.nan, np.nan, np.nan, np.nan, 0, int(max(iterations, 0)))
    boot = []
    failed = 0
    for _ in range(iterations):
        try:
            sample = rng.choice(values, size=values.size, replace=True)
            boot.append(float(np.median(sample)))
        except Exception:
            failed += 1
    boot_arr = np.asarray(boot, dtype=float)
    alpha = (1.0 - confidence_level) / 2.0
    return BootstrapResult(
        median=float(np.median(boot_arr)) if boot_arr.size else np.nan,
        std=float(np.std(boot_arr, ddof=1)) if boot_arr.size > 1 else np.nan,
        confidence_low=float(np.quantile(boot_arr, alpha)) if boot_arr.size else np.nan,
        confidence_high=float(np.quantile(boot_arr, 1.0 - alpha)) if boot_arr.size else np.nan,
        valid_iterations=int(boot_arr.size),
        failed_iterations=int(failed),
    )


def _direction_quality(z2: DirectionalZ2Result, grasselli: DirectionalGrasselliResult, ci_low: float, ci_high: float) -> str:
    if not z2.valid:
        return "D"
    if not grasselli.valid:
        return "D"
    if np.isfinite(ci_low) and np.isfinite(ci_high) and abs(ci_high - ci_low) > 8:
        return "D"
    return "C"


def scan_directional_jrc(surface: JRCGrid, facets: list[SurfaceFacet], config: JRCConfig) -> list[DirectionalJRCResult]:
    directions = np.arange(config.direction_start_deg, config.direction_stop_deg, config.direction_step_deg, dtype=float)
    results: list[DirectionalJRCResult] = []
    for direction in directions:
        z2_result = calculate_directional_z2(surface, float(direction), config)
        grasselli_result = calculate_directional_grasselli(facets, float(direction), config)
        jrc_raw = float(z2_result.jrc_median)
        if config.engineering_clip_range is not None and np.isfinite(jrc_raw):
            lo, hi = config.engineering_clip_range
            jrc_clipped = float(np.clip(jrc_raw, lo, hi))
        else:
            jrc_clipped = jrc_raw
        warnings = sorted(set(z2_result.warnings + grasselli_result.warnings + ["MECHANICAL_CALIBRATION_UNAVAILABLE"]))
        preliminary = DirectionalJRCResult(
            direction_deg=float(direction),
            z2_result=z2_result,
            grasselli_result=grasselli_result,
            jrc_z2_raw=jrc_raw,
            jrc_z2_clipped=jrc_clipped,
            geometry_equivalent_jrc=jrc_raw,
            calibrated_jrc=float("nan"),
            confidence_low=float("nan"),
            confidence_high=float("nan"),
            valid=bool(z2_result.valid and np.isfinite(jrc_raw)),
            quality_level="D",
            warnings=warnings,
        )
        bootstrap = bootstrap_directional_jrc(preliminary, config.bootstrap_iterations, config.confidence_level)
        quality = _direction_quality(z2_result, grasselli_result, bootstrap.confidence_low, bootstrap.confidence_high)
        preliminary.confidence_low = bootstrap.confidence_low
        preliminary.confidence_high = bootstrap.confidence_high
        preliminary.quality_level = quality
        preliminary.valid = bool(preliminary.valid and quality != "F")
        results.append(preliminary)
    return results


def evaluate_jrc_quality(result: JRCAnalysisResult) -> str:
    if not result.directional_results:
        return "F"
    valid = [r for r in result.directional_results if r.valid and np.isfinite(r.geometry_equivalent_jrc)]
    if len(valid) < 3:
        return "D"
    if result.resolution_result is not None and not result.resolution_result.converged:
        return "D"
    if result.calibration_result is not None:
        return "B"
    if len(valid) >= 0.6 * len(result.directional_results):
        return "C"
    return "D"


def calculate_local_jrc_map(surface: JRCGrid, direction_deg: float, window_size: float, window_step: float, config: JRCConfig) -> LocalJRCResult:
    validate_jrc_surface(surface)
    x_centers = np.arange(surface.x[0] + window_size / 2.0, surface.x[-1], window_step)
    y_centers = np.arange(surface.y[0] + window_size / 2.0, surface.y[-1], window_step)
    local_map = np.full((len(y_centers), len(x_centers)), np.nan, dtype=float)
    local_valid = np.zeros_like(local_map, dtype=bool)
    warnings: list[str] = []
    for iy, yc in enumerate(y_centers):
        for ix, xc in enumerate(x_centers):
            x_mask = (surface.x >= xc - window_size / 2.0) & (surface.x <= xc + window_size / 2.0)
            y_mask = (surface.y >= yc - window_size / 2.0) & (surface.y <= yc + window_size / 2.0)
            if np.sum(x_mask) < 4 or np.sum(y_mask) < 4:
                continue
            z = surface.z[np.ix_(y_mask, x_mask)]
            mask = surface.valid_mask[np.ix_(y_mask, x_mask)]
            if np.mean(mask) < config.minimum_window_valid_ratio:
                continue
            sub = JRCGrid(z=z, x=surface.x[x_mask], y=surface.y[y_mask], valid_mask=mask, dx=surface.dx, dy=surface.dy)
            z2 = calculate_directional_z2(sub, direction_deg, config)
            if z2.valid and np.isfinite(z2.jrc_median):
                local_map[iy, ix] = z2.jrc_median
                local_valid[iy, ix] = True
    vals = local_map[np.isfinite(local_map)]
    if vals.size == 0:
        warnings.append("HIGH_SPATIAL_HETEROGENEITY")
    return LocalJRCResult(
        local_jrc_map=local_map,
        local_x=x_centers,
        local_y=y_centers,
        local_valid_mask=local_valid,
        local_median=float(np.median(vals)) if vals.size else np.nan,
        local_mean=float(np.mean(vals)) if vals.size else np.nan,
        local_std=float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan,
        local_iqr=finite_iqr(vals),
        local_p05=float(np.percentile(vals, 5)) if vals.size else np.nan,
        local_p95=float(np.percentile(vals, 95)) if vals.size else np.nan,
        coefficient_of_variation=float(np.std(vals) / (abs(np.mean(vals)) + EPS)) if vals.size else np.nan,
        warnings=warnings,
    )


def resample_surface_spacing(surface: JRCGrid, spacing_multiplier: float) -> JRCGrid:
    if spacing_multiplier <= 1.0 + EPS:
        return surface
    sigma = max(0.0, 0.5 * spacing_multiplier)
    z_filled = surface.z.copy()
    mean_z = float(np.nanmean(z_filled[surface.valid_mask])) if np.any(surface.valid_mask) else 0.0
    z_filled[~surface.valid_mask] = mean_z
    smooth = ndimage.gaussian_filter(z_filled, sigma=sigma)
    dx_new = surface.dx * spacing_multiplier
    dy_new = surface.dy * spacing_multiplier
    x_new = np.arange(surface.x[0], surface.x[-1] + dx_new * 0.5, dx_new)
    y_new = np.arange(surface.y[0], surface.y[-1] + dy_new * 0.5, dy_new)
    xx, yy = np.meshgrid(x_new, y_new)
    cols = (xx - surface.x[0]) / surface.dx
    rows = (yy - surface.y[0]) / surface.dy
    z_new = ndimage.map_coordinates(smooth, [rows, cols], order=1, mode="constant", cval=np.nan, prefilter=False)
    mask_float = ndimage.map_coordinates(surface.valid_mask.astype(float), [rows, cols], order=1, mode="constant", cval=0.0, prefilter=False)
    mask_new = mask_float >= 0.999
    z_new[~mask_new] = np.nan
    return JRCGrid(z_new, x_new, y_new, mask_new, float(dx_new), float(dy_new), surface.lateral_unit, surface.height_unit, dict(surface.metadata))


def analyze_jrc_resolution(base_surface: JRCGrid, direction_deg: float, config: JRCConfig) -> ResolutionAnalysisResult:
    multipliers = np.asarray(config.resolution_multipliers, dtype=float)
    rec_jrc = []
    z2_values = []
    grasselli_values = []
    theta_values = []
    c_values = []
    intervals = []
    warnings: list[str] = []
    for multiplier in multipliers:
        sub = resample_surface_spacing(base_surface, float(multiplier))
        sub_config = replace(config, calculate_local_map=False, calculate_resolution_analysis=False, bootstrap_iterations=min(config.bootstrap_iterations, 100))
        facets = triangulate_surface(sub)
        z2 = calculate_directional_z2(sub, direction_deg, sub_config)
        grasselli = calculate_directional_grasselli(facets, direction_deg, sub_config)
        rec_jrc.append(z2.jrc_median)
        z2_values.append(z2.z2_median)
        grasselli_values.append(grasselli.grasselli_index)
        theta_values.append(grasselli.theta_max_fit)
        c_values.append(grasselli.C)
        intervals.append(min(sub.dx, sub.dy))
    rec_arr = np.asarray(rec_jrc, dtype=float)
    changes = np.full_like(rec_arr, np.nan)
    for i in range(1, len(rec_arr)):
        if np.isfinite(rec_arr[i]) and np.isfinite(rec_arr[i - 1]):
            changes[i] = abs(rec_arr[i] - rec_arr[i - 1]) / (abs(rec_arr[i - 1]) + EPS)
    converged = bool(np.sum(np.isfinite(changes[1:]) & (changes[1:] < 0.10)) >= max(1, len(changes) - 2))
    if not converged:
        warnings.append("NO_RESOLUTION_CONVERGENCE")
    stable = None
    stable_idx = np.where(np.isfinite(changes) & (changes < 0.10))[0]
    if stable_idx.size:
        stable = (float(intervals[int(stable_idx[0])]), float(intervals[int(stable_idx[-1])]))
    return ResolutionAnalysisResult(
        spacing_multipliers=multipliers,
        sampling_intervals=np.asarray(intervals, dtype=float),
        recommended_jrc=rec_arr,
        z2_median=np.asarray(z2_values, dtype=float),
        grasselli_index=np.asarray(grasselli_values, dtype=float),
        theta_max_fit=np.asarray(theta_values, dtype=float),
        C=np.asarray(c_values, dtype=float),
        relative_changes=changes,
        converged=converged,
        stable_range=stable,
        current_resolution_sufficient=converged,
        warnings=warnings,
    )


def back_calculate_jrc_from_direct_shear(records: list[DirectShearRecord]) -> DirectShearBackCalculationResult:
    warnings: list[str] = []
    values: list[float] = []
    valid_records: list[DirectShearRecord] = []
    for record in records:
        if record.normal_stress <= 0 or record.peak_shear_stress <= 0 or record.jcs <= 0:
            warnings.append("INVALID_DIRECT_SHEAR_DATA")
            values.append(np.nan)
            continue
        denom = np.log10(record.jcs / record.normal_stress)
        if abs(denom) <= EPS:
            warnings.append("INVALID_DIRECT_SHEAR_DATA")
            values.append(np.nan)
            continue
        friction_total = np.degrees(np.arctan(record.peak_shear_stress / record.normal_stress))
        value = (friction_total - record.basic_friction_angle_deg) / denom
        values.append(float(value))
        valid_records.append(record)
    arr = np.asarray(values, dtype=float)
    summary: dict[str, dict[str, float]] = {}
    for specimen in sorted({r.specimen_id for r in records}):
        idx = [i for i, r in enumerate(records) if r.specimen_id == specimen and np.isfinite(arr[i])]
        vals = arr[idx]
        summary[specimen] = {
            "median": float(np.median(vals)) if vals.size else np.nan,
            "iqr": finite_iqr(vals),
            "count": float(vals.size),
        }
    return DirectShearBackCalculationResult(records, arr, summary, bool(np.any(np.isfinite(arr))), sorted(set(warnings)))


def summarize_jrc_analysis(directional_results: list[DirectionalJRCResult]) -> tuple[float, float, float, float, float]:
    valid_results = [r for r in directional_results if r.valid and np.isfinite(r.geometry_equivalent_jrc)]
    if not valid_results:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    values = np.asarray([r.geometry_equivalent_jrc for r in valid_results], dtype=float)
    directions = np.asarray([r.direction_deg for r in valid_results], dtype=float)
    max_idx = int(np.nanargmax(values))
    min_idx = int(np.nanargmin(values))
    jrc_max = float(values[max_idx])
    jrc_min = float(values[min_idx])
    median = float(np.median(values))
    anisotropy = float((jrc_max - jrc_min) / (abs(jrc_max) + abs(jrc_min) + EPS))
    return float(directions[max_idx]), jrc_max, jrc_min, median, anisotropy


def compute_accurate_3d_jrc(
    points: np.ndarray,
    config: JRCConfig,
    surface: JRCGrid | None = None,
    calibration_model: Any = None,
    direct_shear_records: list[DirectShearRecord] | None = None,
) -> JRCAnalysisResult:
    if surface is None:
        surface = build_jrc_surface_grid(points, target_spacing=config.profile_sampling_interval)
    validate_jrc_surface(surface)
    surface = center_surface(surface)
    valid_area_ratio = float(np.mean(surface.valid_mask))
    warnings: list[str] = []
    if valid_area_ratio < 0.5:
        warnings.append("LOW_VALID_AREA")
    facets = triangulate_surface(surface)
    directional_results = scan_directional_jrc(surface, facets, config)
    rec_dir, jrc_max, jrc_min, jrc_median, anisotropy = summarize_jrc_analysis(directional_results)
    recommended = next((r for r in directional_results if np.isfinite(rec_dir) and abs(r.direction_deg - rec_dir) < EPS), None)
    recommended_jrc = float(recommended.geometry_equivalent_jrc) if recommended is not None else float("nan")
    warnings.append("MECHANICAL_CALIBRATION_UNAVAILABLE")
    if np.isfinite(anisotropy) and anisotropy > 0.5:
        warnings.append("HIGH_DIRECTIONAL_VARIABILITY")
    local_result = None
    if config.calculate_local_map and np.isfinite(rec_dir):
        span = min(float(surface.x[-1] - surface.x[0]), float(surface.y[-1] - surface.y[0]))
        window = config.local_window_size or max(span / 4.0, min(surface.dx, surface.dy) * 8.0)
        step = config.local_window_step or max(window / 2.0, min(surface.dx, surface.dy) * 4.0)
        local_result = calculate_local_jrc_map(surface, rec_dir, window, step, config)
        warnings.extend(local_result.warnings)
    resolution_result = None
    if config.calculate_resolution_analysis and np.isfinite(rec_dir):
        resolution_result = analyze_jrc_resolution(surface, rec_dir, config)
        warnings.extend(resolution_result.warnings)
    calibration_result = None
    if direct_shear_records:
        calibration_result = back_calculate_jrc_from_direct_shear(direct_shear_records)
        warnings.extend(calibration_result.warnings)
    result = JRCAnalysisResult(
        directional_results=directional_results,
        recommended_direction_deg=rec_dir,
        recommended_jrc=recommended_jrc,
        recommended_jrc_type="geometry_equivalent_jrc",
        jrc_max=jrc_max,
        jrc_min=jrc_min,
        jrc_median=jrc_median,
        anisotropy_index=anisotropy,
        local_result=local_result,
        resolution_result=resolution_result,
        calibration_result=calibration_result,
        quality_level="F",
        warnings=sorted(set(warnings + [w for r in directional_results for w in r.warnings])),
        metadata={
            "dx": surface.dx,
            "dy": surface.dy,
            "nx": int(surface.z.shape[1]),
            "ny": int(surface.z.shape[0]),
            "valid_area_ratio": valid_area_ratio,
            "direction_step_deg": config.direction_step_deg,
            "jrc_model_id": config.z2_model_id,
            "profile_count": config.profile_count,
            "profile_sampling_interval": config.profile_sampling_interval or min(surface.dx, surface.dy),
            "software_version": "2026A-directional-jrc",
        },
        intermediate_results={"surface": surface, "facets": facets},
    )
    result.quality_level = evaluate_jrc_quality(result)
    return result


def jrc_analysis_to_compat_metrics(result: JRCAnalysisResult) -> dict[str, float]:
    metrics: dict[str, float] = {
        "JRC综合": float(result.recommended_jrc),
        "Z2综合": float(np.nanmedian([r.z2_result.z2_median for r in result.directional_results])),
        "geometry_equivalent_jrc": float(result.recommended_jrc),
        "recommended_direction_deg": float(result.recommended_direction_deg),
        "jrc_max": float(result.jrc_max),
        "jrc_min": float(result.jrc_min),
        "jrc_median": float(result.jrc_median),
        "anisotropy_index": float(result.anisotropy_index),
        "valid_direction_count": float(sum(r.valid for r in result.directional_results)),
        "confidence_low": float(next((r.confidence_low for r in result.directional_results if abs(r.direction_deg - result.recommended_direction_deg) < EPS), np.nan)),
        "confidence_high": float(next((r.confidence_high for r in result.directional_results if abs(r.direction_deg - result.recommended_direction_deg) < EPS), np.nan)),
    }
    for r in result.directional_results:
        angle = int(round(r.direction_deg))
        metrics[f"Z2_{angle}°"] = r.z2_result.z2_median
        metrics[f"JRC_{angle}°"] = r.geometry_equivalent_jrc
    return metrics


def directional_results_table(result: JRCAnalysisResult) -> list[dict[str, Any]]:
    rows = []
    for r in result.directional_results:
        g = r.grasselli_result
        z = r.z2_result
        rows.append(
            {
                "direction_deg": r.direction_deg,
                "profile_count": z.valid_profile_count,
                "z2_median": z.z2_median,
                "z2_iqr": z.z2_iqr,
                "jrc_z2_raw": r.jrc_z2_raw,
                "jrc_z2_clipped": r.jrc_z2_clipped,
                "A0": g.A0,
                "theta_max_raw": g.theta_max_raw,
                "theta_max_robust": g.theta_max_robust,
                "theta_max_fit": g.theta_max_fit,
                "C": g.C,
                "grasselli_index": g.grasselli_index,
                "facing_area_ratio": g.facing_area_ratio,
                "weighted_apparent_dip_global": g.weighted_apparent_dip_global,
                "geometry_equivalent_jrc": r.geometry_equivalent_jrc,
                "calibrated_jrc": r.calibrated_jrc,
                "confidence_low": r.confidence_low,
                "confidence_high": r.confidence_high,
                "quality_level": r.quality_level,
                "warnings": ";".join(r.warnings),
            }
        )
    return rows


def profile_results_table(result: JRCAnalysisResult) -> list[dict[str, Any]]:
    rows = []
    for r in result.directional_results:
        z = r.z2_result
        for idx, profile in enumerate(z.profiles):
            rows.append(
                {
                    "direction_deg": r.direction_deg,
                    "profile_index": idx,
                    "offset": profile.offset,
                    "physical_length": profile.physical_length,
                    "sampling_interval": profile.sampling_interval,
                    "valid_length_ratio": profile.valid_length_ratio,
                    "z2": z.profile_z2[idx] if idx < len(z.profile_z2) else np.nan,
                    "jrc": z.profile_jrc[idx] if idx < len(z.profile_jrc) else np.nan,
                }
            )
    return rows
