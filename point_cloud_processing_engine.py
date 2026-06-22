import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from scipy import ndimage, optimize, signal
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.interpolate import PchipInterpolator, griddata
from scipy.spatial import cKDTree

from PointCloudProcessingEngine.jrc_core import (
    JRC_MODELS,
    build_jrc_surface_grid,
    calculate_directional_grasselli,
    compute_accurate_3d_jrc,
    directional_results_table,
    jrc_analysis_to_compat_metrics,
    predict_jrc_from_z2,
    profile_results_table,
    triangulate_surface,
)
from PointCloudProcessingEngine.jrc_models import JRCAnalysisResult, JRCConfig


@dataclass
class PointCloudRecord:
    name: str
    path: Path
    raw_points: np.ndarray
    processed_points: np.ndarray


@dataclass
class GrasselliResult:
    dip_sorted: np.ndarray
    cumulative_ratio: np.ndarray
    sampled_theta: np.ndarray
    sampled_ratio: np.ndarray
    theta_fit: np.ndarray
    ratio_fit: np.ndarray
    metrics: dict[str, float]


@dataclass
class SurfaceGrid:
    z: np.ndarray
    x: np.ndarray
    y: np.ndarray
    valid_mask: np.ndarray
    dx: float
    dy: float
    lateral_unit: str = "unit"
    height_unit: str = "unit"


@dataclass
class ParameterResult:
    symbol: str
    name_cn: str
    value: float
    unit: str
    valid: bool
    method: str
    warnings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class SurfaceParameterSet:
    height: dict[str, ParameterResult]
    spatial: dict[str, ParameterResult]
    hybrid: dict[str, ParameterResult]
    functional: dict[str, ParameterResult]
    volume: dict[str, ParameterResult]
    direction: dict[str, ParameterResult]
    feature: dict[str, ParameterResult]
    intermediate_results: dict


@dataclass
class SurfaceMetricConfig:
    center_height: bool = True
    autocorrelation_threshold: float = 0.2
    autocorrelation_angle_step: float = 1.0
    min_overlap_ratio: float = 0.10
    sxp_p: float = 0.025
    sxp_q: float = 0.50
    core_window_width: float = 0.40
    volume_p: float = 0.10
    volume_q: float = 0.80
    direction_angle_step: float = 1.0
    fft_low_frequency_exclusion: float = 0.02
    feature_threshold_ratio: float = 0.05
    minimum_peak_distance: float | None = None
    exclude_boundary_peaks: bool = True
    curvature_window_radius: float | None = None


@dataclass
class AutocorrelationResult:
    acf: np.ndarray
    x_lags: np.ndarray
    y_lags: np.ndarray
    overlap: np.ndarray
    warnings: list[str] = field(default_factory=list)


@dataclass
class DirectionResult:
    std: float
    dominant_frequency_angle: float
    second_direction: float
    third_direction: float
    direction_concentration: float
    angles: np.ndarray
    energy: np.ndarray
    power: np.ndarray
    fx: np.ndarray
    fy: np.ndarray
    warnings: list[str] = field(default_factory=list)


@dataclass
class SurfacePeak:
    row: int
    col: int
    x: float
    y: float
    height: float
    saddle_height: float
    prominence: float
    boundary_peak: bool
    curvature_1: float
    curvature_2: float
    mean_curvature: float
    fit_residual: float = float("nan")


class MplView(FigureCanvas):
    def __init__(self, projection: str | None = None, title: str = "") -> None:
        self.figure = Figure(figsize=(4, 3), tight_layout=True)
        self.ax = self.figure.add_subplot(111, projection=projection)
        super().__init__(self.figure)
        self.title = title

    def clear(self) -> None:
        self.ax.clear()
        self.ax.set_title(self.title)
        self.draw_idle()


def read_xyz(path: Path) -> np.ndarray:
    for kwargs in (
        {"sep": None, "engine": "python"},
        {"sep": r"[\s,;]+", "engine": "python"},
        {"sep": ",", "engine": "python"},
    ):
        try:
            df = pd.read_csv(path, comment="#", header=None, **kwargs)
            numeric = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
            if numeric.shape[1] < 3:
                continue
            points = numeric.iloc[:, :3].dropna().to_numpy(dtype=float)
            points = points[np.isfinite(points).all(axis=1)]
            if len(points) >= 3:
                return points
        except Exception:
            continue
    raise ValueError("文件中没有读到有效的前三列 X Y Z 数值。")


def remove_duplicate_points(points: np.ndarray, decimals: int = 6) -> np.ndarray:
    rounded = np.round(points, decimals=decimals)
    _, index = np.unique(rounded, axis=0, return_index=True)
    return points[np.sort(index)]


def pca_align_xy(points: np.ndarray) -> np.ndarray:
    centered = points.copy()
    xy = centered[:, :2]
    mean_xy = xy.mean(axis=0)
    cov = np.cov((xy - mean_xy).T)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    rot = vectors[:, order]
    centered[:, :2] = (xy - mean_xy) @ rot
    return centered


def plane_level(points: np.ndarray) -> np.ndarray:
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    matrix = np.column_stack([x, y, np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(matrix, z, rcond=None)
    leveled = points.copy()
    leveled[:, 2] = z - matrix @ coef
    return leveled


def statistical_denoise(points: np.ndarray, k: int = 16, std_ratio: float = 2.0) -> np.ndarray:
    if len(points) <= k:
        return points
    tree = cKDTree(points)
    distances, _ = tree.query(points, k=k + 1)
    mean_distances = distances[:, 1:].mean(axis=1)
    threshold = mean_distances.mean() + std_ratio * mean_distances.std()
    return points[mean_distances <= threshold]


def voxel_downsample(points: np.ndarray, voxel_size: float | None = None, target_points: int = 60000) -> np.ndarray:
    if len(points) <= target_points:
        return points
    if voxel_size is None:
        spans = np.ptp(points[:, :3], axis=0)
        volume = max(float(np.prod(np.maximum(spans, 1e-9))), 1e-9)
        voxel_size = (volume / target_points) ** (1.0 / 3.0)
    keys = np.floor(points / voxel_size).astype(np.int64)
    df = pd.DataFrame(points, columns=["x", "y", "z"])
    df["kx"], df["ky"], df["kz"] = keys[:, 0], keys[:, 1], keys[:, 2]
    return df.groupby(["kx", "ky", "kz"], sort=False)[["x", "y", "z"]].mean().to_numpy()


def resize_and_smooth_point_cloud(
    points: np.ndarray,
    target_x: float,
    target_y: float,
    grid_size: int = 240,
    smooth_sigma: float = 1.0,
    scale_z: bool = False,
) -> np.ndarray:
    if len(points) < 3:
        raise ValueError("点数太少，无法拉伸和加密。")
    if target_x <= 0 or target_y <= 0 or grid_size < 8:
        raise ValueError("目标长宽必须大于0，网格数至少为8。")

    source = points.copy()
    x_min, y_min = source[:, 0].min(), source[:, 1].min()
    x_span = float(np.ptp(source[:, 0]))
    y_span = float(np.ptp(source[:, 1]))
    if x_span <= 0 or y_span <= 0:
        raise ValueError("当前点云 X/Y 尺寸无效，无法按长宽拉伸。")

    source[:, 0] = (source[:, 0] - x_min) / x_span * target_x
    source[:, 1] = (source[:, 1] - y_min) / y_span * target_y
    if scale_z:
        z_center = float(np.nanmean(source[:, 2]))
        z_scale = 0.5 * (target_x / x_span + target_y / y_span)
        source[:, 2] = z_center + (source[:, 2] - z_center) * z_scale

    xi = np.linspace(0.0, target_x, grid_size)
    yi = np.linspace(0.0, target_y, grid_size)
    grid_x, grid_y = np.meshgrid(xi, yi)
    grid_z = griddata((source[:, 0], source[:, 1]), source[:, 2], (grid_x, grid_y), method="cubic")
    if np.isnan(grid_z).any():
        linear = griddata((source[:, 0], source[:, 1]), source[:, 2], (grid_x, grid_y), method="linear")
        grid_z = np.where(np.isnan(grid_z), linear, grid_z)
    if np.isnan(grid_z).any():
        nearest = griddata((source[:, 0], source[:, 1]), source[:, 2], (grid_x, grid_y), method="nearest")
        grid_z = np.where(np.isnan(grid_z), nearest, grid_z)
    if smooth_sigma > 0:
        grid_z = ndimage.gaussian_filter(grid_z, sigma=smooth_sigma)
    return np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])


def grid_surface(points: np.ndarray, grid_size: int = 180) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    xi = np.linspace(float(x.min()), float(x.max()), grid_size)
    yi = np.linspace(float(y.min()), float(y.max()), grid_size)
    grid_x, grid_y = np.meshgrid(xi, yi)
    grid_z = griddata((x, y), z, (grid_x, grid_y), method="linear")
    if np.isnan(grid_z).any():
        nearest = griddata((x, y), z, (grid_x, grid_y), method="nearest")
        grid_z = np.where(np.isnan(grid_z), nearest, grid_z)
    return grid_x, grid_y, grid_z


def profile_indices(shape: tuple[int, int], angle_deg: float, count: int = 9) -> list[tuple[np.ndarray, np.ndarray]]:
    rows, cols = shape
    cy, cx = (rows - 1) / 2.0, (cols - 1) / 2.0
    theta = np.deg2rad(angle_deg)
    dx, dy = np.cos(theta), np.sin(theta)
    nx, ny = -dy, dx
    offsets = np.linspace(-0.35, 0.35, count) * min(rows, cols)
    length = int(np.hypot(rows, cols))
    t = np.linspace(-length / 2.0, length / 2.0, length)
    profiles = []
    for offset in offsets:
        xs = cx + offset * nx + t * dx
        ys = cy + offset * ny + t * dy
        rr = np.clip(np.rint(ys).astype(int), 0, rows - 1)
        cc = np.clip(np.rint(xs).astype(int), 0, cols - 1)
        keep = (xs >= 0) & (xs < cols) & (ys >= 0) & (ys < rows)
        if keep.sum() > 5:
            profiles.append((rr[keep], cc[keep]))
    return profiles


def jrc_from_profile(profile: np.ndarray, spacing: float) -> tuple[float, float]:
    profile = profile[np.isfinite(profile)]
    if profile.size < 3 or spacing <= 0:
        return float("nan"), float("nan")
    dz = np.diff(profile)
    z2 = float(np.sqrt(np.mean((dz / spacing) ** 2)))
    if z2 <= 0:
        return z2, float("nan")
    return z2, float(51.85 * (z2 ** 0.6) - 10.37)


def jrc_from_barton_z2_length(z2: float, length: float) -> float:
    if length <= 0:
        raise ValueError("轮廓长度 L 必须大于 0。")
    ratio = abs(z2) / length
    if ratio <= 0:
        raise ValueError("Z2/L 必须大于 0。")
    return float(32.2 + 32.47 * np.log10(ratio))


def estimate_fractal_box_dimension(z_grid: np.ndarray) -> float:
    z = z_grid.copy()
    z = z[np.isfinite(z)]
    if z.size < 16:
        return float("nan")
    size = int(np.sqrt(z.size))
    size = max(16, min(size, 512))
    z2 = z[: size * size].reshape(size, size)
    z2 = (z2 - np.nanmin(z2)) / max(float(np.nanmax(z2) - np.nanmin(z2)), 1e-12)
    counts = []
    scales = []
    for box in (2, 4, 8, 16, 32):
        if box >= min(z2.shape):
            continue
        rows = z2.shape[0] // box
        cols = z2.shape[1] // box
        cropped = z2[: rows * box, : cols * box].reshape(rows, box, cols, box)
        z_range = np.nanmax(cropped, axis=(1, 3)) - np.nanmin(cropped, axis=(1, 3))
        count = np.nansum(np.ceil(z_range * box) + 1)
        if count > 0:
            counts.append(float(count))
            scales.append(float(box))
    if len(counts) < 2:
        return float("nan")
    slope, _ = np.polyfit(np.log(scales), np.log(counts), 1)
    return float(np.clip(2.0 - slope, 2.0, 3.0))


def estimate_lg_g(z_grid: np.ndarray, spacing: float) -> float:
    z = z_grid[np.isfinite(z_grid)]
    if z.size < 8 or spacing <= 0:
        return float("nan")
    dz_x = np.diff(z_grid, axis=1)
    dz_y = np.diff(z_grid, axis=0)
    values = np.concatenate([dz_x[np.isfinite(dz_x)].ravel(), dz_y[np.isfinite(dz_y)].ravel()])
    if values.size == 0:
        return float("nan")
    g = float(np.mean(values**2) / max(spacing, 1e-12))
    return float(np.log10(max(g, 1e-12)))


NUMERIC_EPS = 1e-12
FLAT_TOL = 1e-12


def _nan_result(symbol: str, name_cn: str, unit: str, method: str, warning: str, metadata: dict | None = None) -> ParameterResult:
    return ParameterResult(symbol, name_cn, float("nan"), unit, False, method, [warning], metadata or {})


def _result(
    symbol: str,
    name_cn: str,
    value: float,
    unit: str,
    method: str,
    warnings: list[str] | None = None,
    metadata: dict | None = None,
    valid: bool | None = None,
) -> ParameterResult:
    value = float(value) if value is not None else float("nan")
    if valid is None:
        valid = bool(np.isfinite(value))
    return ParameterResult(symbol, name_cn, value, unit, valid, method, warnings or [], metadata or {})


def validate_surface_grid(surface: SurfaceGrid) -> None:
    z = np.asarray(surface.z)
    valid_mask = np.asarray(surface.valid_mask)
    if z.ndim != 2:
        raise ValueError("z must be a 2D height matrix.")
    if valid_mask.shape != z.shape:
        raise ValueError("valid_mask must have the same shape as z.")
    if surface.dx <= 0 or surface.dy <= 0:
        raise ValueError("dx and dy must be positive.")
    if not np.any(valid_mask):
        raise ValueError("valid_mask contains no valid point.")
    if not np.isfinite(z[valid_mask]).all():
        raise ValueError("z contains NaN or Inf inside valid_mask.")
    x = np.asarray(surface.x, dtype=float)
    y = np.asarray(surface.y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != z.shape[1] or len(y) != z.shape[0]:
        raise ValueError("x and y must be 1D arrays matching z dimensions.")
    if not np.all(np.diff(x) > 0) or not np.all(np.diff(y) > 0):
        raise ValueError("x and y must be strictly increasing.")


def _prepared_surface(surface: SurfaceGrid, center_height: bool = True) -> SurfaceGrid:
    validate_surface_grid(surface)
    z = np.asarray(surface.z, dtype=float).copy()
    mask = np.asarray(surface.valid_mask, dtype=bool).copy()
    if center_height:
        z[mask] = z[mask] - float(np.mean(z[mask]))
    z[~mask] = np.nan
    return SurfaceGrid(z, np.asarray(surface.x, dtype=float).copy(), np.asarray(surface.y, dtype=float).copy(), mask, float(surface.dx), float(surface.dy), surface.lateral_unit, surface.height_unit)


def _projected_cell_mask(valid_mask: np.ndarray) -> np.ndarray:
    return valid_mask[:-1, :-1] & valid_mask[:-1, 1:] & valid_mask[1:, :-1] & valid_mask[1:, 1:]


def _projected_area(valid_mask: np.ndarray, dx: float, dy: float) -> float:
    cell_count = int(np.sum(_projected_cell_mask(valid_mask)))
    if cell_count > 0:
        return float(cell_count * dx * dy)
    return float(np.sum(valid_mask) * dx * dy)


def compute_height_parameters(surface: SurfaceGrid) -> dict[str, ParameterResult]:
    z = surface.z
    mask = surface.valid_mask
    zv = z[mask]
    unit = surface.height_unit
    method = "valid_mask_mean_centered_height_statistics"
    valid_indices = np.argwhere(mask)
    peak_row, peak_col = valid_indices[int(np.argmax(zv))]
    valley_row, valley_col = valid_indices[int(np.argmin(zv))]
    sp = float(np.max(zv))
    sv = float(-np.min(zv))
    sz = float(sp + sv)
    sa = float(np.mean(np.abs(zv)))
    sq = float(np.sqrt(np.mean(zv**2)))
    flat_warning = ""
    if sq <= FLAT_TOL:
        ssk = float("nan")
        sku = float("nan")
        flat_warning = "Surface is approximately flat; Ssk and Sku are undefined."
    else:
        ssk = float(np.mean(zv**3) / sq**3)
        sku = float(np.mean(zv**4) / sq**4)
    metadata = {
        "peak_index": (int(peak_row), int(peak_col)),
        "peak_x": float(surface.x[peak_col]),
        "peak_y": float(surface.y[peak_row]),
        "valley_index": (int(valley_row), int(valley_col)),
        "valley_x": float(surface.x[valley_col]),
        "valley_y": float(surface.y[valley_row]),
    }
    warnings = [] if np.isclose(sz, sp + sv) else ["Sz consistency check failed."]
    return {
        "Sp": _result("Sp", "最大峰高", sp, unit, method, metadata=metadata),
        "Sv": _result("Sv", "最大谷深", sv, unit, method, metadata=metadata),
        "Sz": _result("Sz", "最大高度", sz, unit, method, warnings=warnings),
        "Sa": _result("Sa", "算术平均高度", sa, unit, method),
        "Sq": _result("Sq", "均方根高度", sq, unit, method),
        "Ssk": _result("Ssk", "偏斜度", ssk, "1", method, warnings=[flat_warning] if flat_warning else [], valid=np.isfinite(ssk)),
        "Sku": _result("Sku", "陡峭度", sku, "1", method, warnings=[flat_warning] if flat_warning else [], valid=np.isfinite(sku)),
    }


def _masked_central_gradients(z: np.ndarray, valid_mask: np.ndarray, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dz_dx = np.full_like(z, np.nan, dtype=float)
    dz_dy = np.full_like(z, np.nan, dtype=float)
    mask_x = np.zeros_like(valid_mask, dtype=bool)
    mask_y = np.zeros_like(valid_mask, dtype=bool)
    mask_x[:, 1:-1] = valid_mask[:, :-2] & valid_mask[:, 1:-1] & valid_mask[:, 2:]
    mask_y[1:-1, :] = valid_mask[:-2, :] & valid_mask[1:-1, :] & valid_mask[2:, :]
    dz_dx[:, 1:-1][mask_x[:, 1:-1]] = (z[:, 2:][mask_x[:, 1:-1]] - z[:, :-2][mask_x[:, 1:-1]]) / (2.0 * dx)
    dz_dy[1:-1, :][mask_y[1:-1, :]] = (z[2:, :][mask_y[1:-1, :]] - z[:-2, :][mask_y[1:-1, :]]) / (2.0 * dy)
    gradient_mask = mask_x & mask_y & np.isfinite(dz_dx) & np.isfinite(dz_dy)
    return dz_dx, dz_dy, gradient_mask


def compute_hybrid_parameters(surface: SurfaceGrid) -> tuple[dict[str, ParameterResult], dict]:
    z = surface.z
    mask = surface.valid_mask
    dx, dy = surface.dx, surface.dy
    dz_dx, dz_dy, gradient_mask = _masked_central_gradients(z, mask, dx, dy)
    method_sdq = "masked_central_difference_actual_dx_dy"
    method_sdr = "two_triangle_true_area_per_valid_grid_cell"
    if not np.any(gradient_mask):
        sdq_result = _nan_result("Sdq", "均方根梯度", "1", method_sdq, "No valid complete central-difference neighborhood.")
        sdr_gradient = float("nan")
    else:
        slope_squared = dz_dx**2 + dz_dy**2
        sdq_result = _result("Sdq", "均方根梯度", float(np.sqrt(np.mean(slope_squared[gradient_mask]))), "1", method_sdq)
        sdr_gradient = float((np.mean(np.sqrt(1.0 + slope_squared[gradient_mask])) - 1.0) * 100.0)
    cell_mask = _projected_cell_mask(mask)
    valid_cell_count = int(np.sum(cell_mask))
    if valid_cell_count == 0:
        sdr_result = _nan_result("Sdr", "展开表面面积比", "%", method_sdr, "No complete 2x2 valid grid cell.")
        area_surface = float("nan")
        area_projected = float("nan")
    else:
        z00 = z[:-1, :-1][cell_mask]
        z10 = z[:-1, 1:][cell_mask]
        z01 = z[1:, :-1][cell_mask]
        z11 = z[1:, 1:][cell_mask]
        n = z00.size
        v10 = np.column_stack([np.full(n, dx), np.zeros(n), z10 - z00])
        v11 = np.column_stack([np.full(n, dx), np.full(n, dy), z11 - z00])
        v01 = np.column_stack([np.zeros(n), np.full(n, dy), z01 - z00])
        area_surface = float(np.sum(0.5 * np.linalg.norm(np.cross(v10, v11), axis=1) + 0.5 * np.linalg.norm(np.cross(v11, v01), axis=1)))
        area_projected = float(valid_cell_count * dx * dy)
        sdr = float((area_surface / area_projected - 1.0) * 100.0) if area_projected > NUMERIC_EPS else float("nan")
        if np.isfinite(sdr) and sdr < 0 and abs(sdr) < 1e-9:
            sdr = 0.0
        warnings = ["Sdr became negative; check units and grid geometry."] if np.isfinite(sdr) and sdr < 0 else []
        sdr_result = _result(
            "Sdr",
            "展开表面面积比",
            sdr,
            "%",
            method_sdr,
            warnings=warnings,
            metadata={"A_surface": area_surface, "A_projected": area_projected, "valid_cell_count": valid_cell_count, "Sdr_gradient_percent": sdr_gradient},
            valid=np.isfinite(sdr) and sdr >= -NUMERIC_EPS,
        )
    return {"Sdq": sdq_result, "Sdr": sdr_result}, {"dz_dx": dz_dx, "dz_dy": dz_dy, "gradient_valid_mask": gradient_mask, "A_surface": area_surface, "A_projected": area_projected, "Sdr_gradient_percent": sdr_gradient}


def normalized_autocorrelation_2d(z: np.ndarray, valid_mask: np.ndarray, dx: float, dy: float, min_overlap_ratio: float = 0.10) -> AutocorrelationResult:
    mask = np.asarray(valid_mask, dtype=bool)
    w = mask.astype(float)
    z0 = np.where(mask, z, 0.0)
    numerator = signal.fftconvolve(z0, z0[::-1, ::-1], mode="full")
    overlap = signal.fftconvolve(w, w[::-1, ::-1], mode="full")
    min_overlap = max(1, int(np.ceil(mask.sum() * min_overlap_ratio)))
    acf_raw = np.full_like(numerator, np.nan, dtype=float)
    valid_overlap = overlap >= min_overlap
    acf_raw[valid_overlap] = numerator[valid_overlap] / overlap[valid_overlap]
    center = (z.shape[0] - 1, z.shape[1] - 1)
    center_value = acf_raw[center]
    warnings: list[str] = []
    if not np.isfinite(center_value) or abs(center_value) <= FLAT_TOL:
        acf = np.full_like(acf_raw, np.nan, dtype=float)
        warnings.append("Zero-lag autocorrelation is near zero; surface is flat or has too little variance.")
    else:
        acf = acf_raw / center_value
        acf[center] = 1.0
    x_lags = (np.arange(acf.shape[1]) - center[1]) * dx
    y_lags = (np.arange(acf.shape[0]) - center[0]) * dy
    return AutocorrelationResult(acf, x_lags, y_lags, overlap, warnings)


def compute_sal_str(autocorr: AutocorrelationResult, dx: float, dy: float, threshold: float = 0.2, angle_step: float = 1.0) -> tuple[dict[str, ParameterResult], dict]:
    acf = autocorr.acf
    method = "first_threshold_crossing_from_fft_masked_autocorrelation"
    angles = np.arange(0.0, 180.0, max(angle_step, NUMERIC_EPS))
    lengths = np.full(angles.shape, np.nan, dtype=float)
    cy, cx = (acf.shape[0] - 1) / 2.0, (acf.shape[1] - 1) / 2.0
    step = max(min(dx, dy), NUMERIC_EPS)
    for i, angle in enumerate(angles):
        theta = np.deg2rad(angle)
        ct, st = float(np.cos(theta)), float(np.sin(theta))
        bounds = []
        if ct > NUMERIC_EPS:
            bounds.append((acf.shape[1] - 1 - cx) * dx / ct)
        elif ct < -NUMERIC_EPS:
            bounds.append(cx * dx / -ct)
        if st > NUMERIC_EPS:
            bounds.append((acf.shape[0] - 1 - cy) * dy / st)
        elif st < -NUMERIC_EPS:
            bounds.append(cy * dy / -st)
        if not bounds:
            continue
        distances = np.arange(0.0, max(0.0, min(bounds)) + 0.5 * step, step)
        if distances.size < 2:
            continue
        rows = cy + distances * st / dy
        cols = cx + distances * ct / dx
        values = ndimage.map_coordinates(acf, [rows, cols], order=1, mode="constant", cval=np.nan, prefilter=False)
        values[0] = 1.0
        for j in range(1, len(values)):
            if not (np.isfinite(values[j - 1]) and np.isfinite(values[j])):
                break
            if values[j - 1] > threshold and values[j] <= threshold:
                denom = values[j - 1] - values[j]
                frac = (values[j - 1] - threshold) / denom if abs(denom) > NUMERIC_EPS else 0.0
                lengths[i] = float(distances[j - 1] + frac * (distances[j] - distances[j - 1]))
                break
    valid = np.isfinite(lengths)
    valid_ratio = float(np.mean(valid)) if lengths.size else 0.0
    warnings = list(autocorr.warnings)
    if valid_ratio < 0.8:
        warnings.append("Less than 80% of directions reached the autocorrelation threshold; evaluation area may be too small.")
    if np.sum(valid) < 2:
        sal = lmax = str_value = sal_angle = lmax_angle = float("nan")
        valid_flag = False
        warnings.append("Too few valid autocorrelation directions for Sal/Str.")
    else:
        sal_idx = int(np.nanargmin(lengths))
        lmax_idx = int(np.nanargmax(lengths))
        sal = float(lengths[sal_idx])
        lmax = float(lengths[lmax_idx])
        sal_angle = float(angles[sal_idx])
        lmax_angle = float(angles[lmax_idx])
        str_value = float(sal / lmax) if lmax > NUMERIC_EPS else float("nan")
        valid_flag = bool(np.isfinite(str_value) and 0.0 <= str_value <= 1.0 + 1e-9)
    metadata = {"angles_deg": angles, "correlation_lengths": lengths, "threshold": threshold, "Sal_angle_deg": sal_angle, "Lmax_angle_deg": lmax_angle, "valid_direction_ratio": valid_ratio, "iso_contour_closed_caution": valid_ratio < 1.0}
    return {
        "Sal": _result("Sal", "自相关长度", sal, "lateral_unit", method, warnings=warnings, metadata=metadata, valid=np.isfinite(sal)),
        "Str": _result("Str", "结构方位比", str_value, "1", method, warnings=warnings, metadata={**metadata, "Lmax": lmax}, valid=valid_flag),
    }, metadata


def material_ratio_curve(z: np.ndarray, valid_mask: np.ndarray) -> dict:
    zv = np.asarray(z, dtype=float)[valid_mask]
    if zv.size < 2:
        raise ValueError("At least two valid heights are required for material ratio curve.")
    sorted_z = np.sort(zv)[::-1]
    mr = np.linspace(0.0, 1.0, len(sorted_z), endpoint=True)
    interpolator = PchipInterpolator(mr, sorted_z, extrapolate=False)
    hist_density, hist_edges = np.histogram(zv, bins="auto", density=True)
    cdf_heights = np.sort(zv)
    cdf = np.linspace(0.0, 1.0, len(cdf_heights), endpoint=True)
    return {"mr": mr, "height": sorted_z, "interpolator": interpolator, "density": hist_density, "density_edges": hist_edges, "cdf_height": cdf_heights, "cdf": cdf}


def height_at_material_ratio(mr: np.ndarray, height: np.ndarray, ratio: float) -> float:
    if ratio < 0.0 or ratio > 1.0:
        raise ValueError("Material ratio must be in [0, 1].")
    if len(mr) < 2:
        return float("nan")
    return float(PchipInterpolator(mr, height, extrapolate=False)(ratio))


def _dense_material_curve(mr: np.ndarray, height: np.ndarray, samples: int = 2001) -> tuple[np.ndarray, np.ndarray]:
    count = max(samples, min(10001, len(mr) * 5))
    r = np.linspace(0.0, 1.0, count)
    h = PchipInterpolator(mr, height, extrapolate=False)(r)
    return r, h


def _curve_segment(mr: np.ndarray, height: np.ndarray, start: float, end: float, samples: int = 2001) -> tuple[np.ndarray, np.ndarray]:
    start = float(np.clip(start, 0.0, 1.0))
    end = float(np.clip(end, 0.0, 1.0))
    if end < start:
        start, end = end, start
    count = max(2, int(samples * max(end - start, 0.001)))
    r = np.linspace(start, end, count)
    h = PchipInterpolator(mr, height, extrapolate=False)(r)
    return r, h


def _material_ratio_for_height(r: np.ndarray, h: np.ndarray, target: float, side: str) -> float:
    if target >= h[0]:
        return 0.0
    if target <= h[-1]:
        return 1.0
    crosses = np.where((h[:-1] >= target) & (h[1:] <= target))[0]
    if crosses.size == 0:
        return float("nan")
    idx = int(crosses[0] if side == "first" else crosses[-1])
    h0, h1 = h[idx], h[idx + 1]
    r0, r1 = r[idx], r[idx + 1]
    if abs(h0 - h1) <= NUMERIC_EPS:
        return float(r0 if side == "first" else r1)
    return float(r0 + (h0 - target) / (h0 - h1) * (r1 - r0))


def compute_sxp(mr: np.ndarray, height: np.ndarray, p: float, q: float, unit: str) -> ParameterResult:
    method = "material_ratio_pchip_height_difference"
    if not (0.0 <= p < q <= 1.0):
        return _nan_result("Sxp", "极端峰高", unit, method, "Sxp requires 0 <= p < q <= 1.")
    hp = height_at_material_ratio(mr, height, p)
    hq = height_at_material_ratio(mr, height, q)
    return _result("Sxp", "极端峰高", hp - hq, unit, method, metadata={"p": p, "q": q, "height_p": hp, "height_q": hq})


def compute_sk_family(mr: np.ndarray, height: np.ndarray, window_width: float, unit: str) -> tuple[dict[str, ParameterResult], dict]:
    method = "engineering_iso25178_based_core_linear_fit"
    warnings = ["Engineering ISO 25178 based implementation; not certified against reference software."]
    if not (0.05 <= window_width < 1.0):
        warning = "core window width must be in [0.05, 1)."
        return {s: _nan_result(s, s, unit if s not in ("Smr1", "Smr2") else "%", method, warning) for s in ("Sk", "Spk", "Svk", "Smr1", "Smr2")}, {}
    r_dense, h_dense = _dense_material_curve(mr, height, samples=3001)
    starts = r_dense[r_dense <= 1.0 - window_width]
    best = None
    for start in starts:
        end = float(start + window_width)
        seg = (r_dense >= start) & (r_dense <= end)
        if np.sum(seg) < 4:
            continue
        rr, hh = r_dense[seg], h_dense[seg]
        a, b = np.polyfit(rr, hh, 1)
        fit = a * rr + b
        ss_res = float(np.sum((hh - fit) ** 2))
        ss_tot = float(np.sum((hh - np.mean(hh)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > NUMERIC_EPS else 1.0
        score = abs(float(a))
        if best is None or score < best["score"]:
            best = {"score": score, "start": float(start), "end": end, "slope": float(a), "intercept": float(b), "r2": float(r2), "residual": ss_res}
    if best is None:
        warning = "No valid core fitting interval found."
        return {s: _nan_result(s, s, unit if s not in ("Smr1", "Smr2") else "%", method, warning) for s in ("Sk", "Spk", "Svk", "Smr1", "Smr2")}, {}
    a, b = best["slope"], best["intercept"]
    z_upper, z_lower = float(b), float(a + b)
    sk = float(z_upper - z_lower)
    if sk <= NUMERIC_EPS:
        warnings.append("Sk is not positive; core fit may be unstable.")
    if best["r2"] < 0.90:
        warnings.append("Core linear fit R2 is below 0.90.")
    if 1.0 - np.unique(np.round(height, decimals=12)).size / max(len(height), 1) > 0.05:
        warnings.append("Repeated heights detected; Smr intersections use first/last stable rule.")
    smr1 = _material_ratio_for_height(r_dense, h_dense, z_upper, "first")
    smr2 = _material_ratio_for_height(r_dense, h_dense, z_lower, "last")
    if not (np.isfinite(smr1) and np.isfinite(smr2) and 0.0 <= smr1 < smr2 <= 1.0):
        warnings.append("Smr1/Smr2 intersection constraint failed.")
    r_peak, h_peak = _curve_segment(mr, height, 0.0, smr1)
    a_peak = float(trapezoid(np.maximum(h_peak - z_upper, 0.0), r_peak)) if np.isfinite(smr1) and smr1 > NUMERIC_EPS else float("nan")
    spk = float(2.0 * a_peak / smr1) if np.isfinite(a_peak) and smr1 > NUMERIC_EPS else float("nan")
    r_valley, h_valley = _curve_segment(mr, height, smr2, 1.0)
    a_valley = float(trapezoid(np.maximum(z_lower - h_valley, 0.0), r_valley)) if np.isfinite(smr2) and 1.0 - smr2 > NUMERIC_EPS else float("nan")
    svk = float(2.0 * a_valley / (1.0 - smr2)) if np.isfinite(a_valley) and 1.0 - smr2 > NUMERIC_EPS else float("nan")
    metadata = {"best_interval": (best["start"], best["end"]), "best_slope": a, "best_intercept": b, "best_r2": best["r2"], "z_upper_ref": z_upper, "z_lower_ref": z_lower, "Smr1": smr1, "Smr2": smr2, "A_peak": a_peak, "A_valley": a_valley, "core_line_r": r_dense, "core_line_h": a * r_dense + b, "peak_integral_r": r_peak, "peak_integral_h": h_peak, "valley_integral_r": r_valley, "valley_integral_h": h_valley}
    return {
        "Sk": _result("Sk", "核心高度", sk, unit, method, warnings=warnings, metadata=metadata, valid=np.isfinite(sk) and sk > 0.0),
        "Spk": _result("Spk", "去除的峰值高度", spk, unit, method, warnings=warnings, metadata=metadata, valid=np.isfinite(spk) and spk >= 0.0),
        "Svk": _result("Svk", "去除的谷值深度", svk, unit, method, warnings=warnings, metadata=metadata, valid=np.isfinite(svk) and svk >= 0.0),
        "Smr1": _result("Smr1", "峰区与核心区分界支承率", smr1 * 100.0 if np.isfinite(smr1) else float("nan"), "%", method, warnings=warnings, metadata=metadata),
        "Smr2": _result("Smr2", "核心区与谷区分界支承率", smr2 * 100.0 if np.isfinite(smr2) else float("nan"), "%", method, warnings=warnings, metadata=metadata),
    }, metadata


def material_volume_at_ratio(ratio: float, mr: np.ndarray, height: np.ndarray) -> float:
    if not (0.0 <= ratio <= 1.0):
        raise ValueError("ratio must be in [0, 1].")
    r, h = _curve_segment(mr, height, 0.0, ratio)
    hr = height_at_material_ratio(mr, height, ratio)
    return float(max(trapezoid(np.maximum(h - hr, 0.0), r), 0.0))


def void_volume_at_ratio(ratio: float, mr: np.ndarray, height: np.ndarray) -> float:
    if not (0.0 <= ratio <= 1.0):
        raise ValueError("ratio must be in [0, 1].")
    r, h = _curve_segment(mr, height, ratio, 1.0)
    hr = height_at_material_ratio(mr, height, ratio)
    return float(max(trapezoid(np.maximum(hr - h, 0.0), r), 0.0))


def compute_volume_parameters(mr: np.ndarray, height: np.ndarray, p: float, q: float, unit: str) -> tuple[dict[str, ParameterResult], dict]:
    method = "material_and_void_volume_integrated_on_ratio_0_to_1"
    if not (0.0 < p < q < 1.0):
        warning = "volume parameters require 0 < p < q < 1."
        return {s: _nan_result(s, s, unit, method, warning) for s in ("Vmp", "Vmc", "Vvc", "Vvv")}, {}
    vm_p, vm_q = material_volume_at_ratio(p, mr, height), material_volume_at_ratio(q, mr, height)
    vv_p, vv_q = void_volume_at_ratio(p, mr, height), void_volume_at_ratio(q, mr, height)
    values = {"Vmp": vm_p, "Vmc": max(vm_q - vm_p, 0.0), "Vvc": max(vv_p - vv_q, 0.0), "Vvv": vv_q}
    r_dense, h_dense = _dense_material_curve(mr, height)
    cumulative_area = cumulative_trapezoid(h_dense, r_dense, initial=0.0)
    total_area = float(cumulative_area[-1])
    vm_curve = np.maximum(cumulative_area - r_dense * h_dense, 0.0)
    vv_curve = np.maximum(h_dense * (1.0 - r_dense) - (total_area - cumulative_area), 0.0)
    metadata = {"p": p, "q": q, "ratio": r_dense, "height": h_dense, "material_volume": vm_curve, "void_volume": vv_curve}
    names = {"Vmp": "峰区支承体积", "Vmc": "核心支承体积", "Vvc": "核心空体积", "Vvv": "谷区空体积"}
    return {k: _result(k, names[k], v, unit, method, metadata=metadata, valid=np.isfinite(v) and v >= 0.0) for k, v in values.items()}, metadata


def compute_structure_direction(z: np.ndarray, valid_mask: np.ndarray, dx: float, dy: float, window: str = "hann", low_frequency_exclusion: float = 0.02, angular_resolution_deg: float = 1.0) -> DirectionResult:
    mask = np.asarray(valid_mask, dtype=bool)
    ny, nx = z.shape
    centered = np.where(mask, z - float(np.mean(z[mask])), 0.0)
    win = np.outer(np.hanning(ny), np.hanning(nx)) * mask.astype(float) if window == "hann" else mask.astype(float)
    power = np.abs(np.fft.fftshift(np.fft.fft2(centered * win))) ** 2
    fx = np.fft.fftshift(np.fft.fftfreq(nx, d=dx))
    fy = np.fft.fftshift(np.fft.fftfreq(ny, d=dy))
    fxx, fyy = np.meshgrid(fx, fy)
    radius = np.sqrt(fxx**2 + fyy**2)
    theta = np.mod(np.degrees(np.arctan2(fyy, fxx)), 180.0)
    valid = radius > float(np.nanmax(radius)) * low_frequency_exclusion
    if np.nanmax(power) > 0:
        valid &= power > np.nanmax(power) * 1e-12
    bins = np.arange(0.0, 180.0 + angular_resolution_deg, angular_resolution_deg)
    energy, edges = np.histogram(theta[valid], bins=bins, weights=power[valid])
    angles = 0.5 * (edges[:-1] + edges[1:])
    if energy.size > 3:
        energy = ndimage.gaussian_filter1d(energy.astype(float), sigma=max(1.0 / max(angular_resolution_deg, NUMERIC_EPS), 0.0), mode="wrap")
    warnings: list[str] = []
    if not np.any(energy > 0):
        warnings.append("No usable FFT directional energy after low-frequency exclusion.")
        return DirectionResult(float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), angles, energy, power, fx, fy, warnings)
    order = np.argsort(energy)[::-1]
    selected: list[int] = []
    for idx in order:
        angle = angles[idx]
        if all(min(abs(angle - angles[j]), 180.0 - abs(angle - angles[j])) >= 5.0 for j in selected):
            selected.append(int(idx))
        if len(selected) == 3:
            break
    while len(selected) < 3:
        selected.append(selected[-1] if selected else int(order[0]))
    freq_angle = float(angles[selected[0]] % 180.0)
    directions = [float((angles[i] + 90.0) % 180.0) for i in selected]
    concentration = float(energy[selected[0]] / np.sum(energy)) if np.sum(energy) > NUMERIC_EPS else float("nan")
    return DirectionResult(directions[0], freq_angle, directions[1], directions[2], concentration, angles, energy, power, fx, fy, warnings)


def _fit_peak_curvature(z: np.ndarray, valid_mask: np.ndarray, row: int, col: int, dx: float, dy: float, radius: float | None) -> tuple[float, float, float, float]:
    rx = max(1, int(np.ceil(radius / dx))) if radius is not None else 2
    ry = max(1, int(np.ceil(radius / dy))) if radius is not None else 2
    r0, r1 = max(0, row - ry), min(z.shape[0], row + ry + 1)
    c0, c1 = max(0, col - rx), min(z.shape[1], col + rx + 1)
    local_mask = valid_mask[r0:r1, c0:c1] & np.isfinite(z[r0:r1, c0:c1])
    if int(np.sum(local_mask)) < 6:
        return float("nan"), float("nan"), float("nan"), float("nan")
    rr, cc = np.nonzero(local_mask)
    yy = (rr + r0 - row) * dy
    xx = (cc + c0 - col) * dx
    zz = z[r0:r1, c0:c1][local_mask]
    a_matrix = np.column_stack([xx**2, xx * yy, yy**2, xx, yy, np.ones_like(xx)])
    if np.linalg.cond(a_matrix) > 1e10:
        return float("nan"), float("nan"), float("nan"), float("nan")
    coef, *_ = np.linalg.lstsq(a_matrix, zz, rcond=None)
    residual = float(np.sqrt(np.mean((zz - a_matrix @ coef) ** 2)))
    hessian = np.array([[2.0 * coef[0], coef[1]], [coef[1], 2.0 * coef[2]]], dtype=float)
    k1, k2 = np.linalg.eigvalsh(hessian)
    return float(k1), float(k2), float(0.5 * (abs(k1) + abs(k2))), residual


def _detect_surface_extrema(surface: SurfaceGrid, threshold: float, minimum_distance: float | None, exclude_boundary: bool, curvature_radius: float | None, sign: float = 1.0) -> list[SurfacePeak]:
    z = surface.z
    mask = surface.valid_mask & np.isfinite(z)
    if threshold <= FLAT_TOL or not np.any(mask):
        return []
    work = np.where(mask, sign * z, -np.inf)
    min_pix = max(1, int(round(0.02 * min(z.shape)))) if minimum_distance is None else max(1, int(np.ceil(minimum_distance / max(min(surface.dx, surface.dy), NUMERIC_EPS))))
    try:
        from skimage.feature import peak_local_max
        from skimage.segmentation import watershed

        coords = peak_local_max(work, labels=mask.astype(np.uint8), min_distance=min_pix, exclude_border=False)
        if coords.size == 0:
            return []
        markers = np.zeros(z.shape, dtype=np.int32)
        for idx, (row, col) in enumerate(coords, start=1):
            markers[int(row), int(col)] = idx
        finite_work = np.where(mask, work, np.nanmin(work[mask]))
        labels = watershed(np.where(mask, -finite_work, np.nanmax(-finite_work[mask]) + 1.0), markers, mask=mask)
        saddle = {label: -np.inf for label in range(1, len(coords) + 1)}
        for a_slice, b_slice in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
            la, lb = labels[a_slice], labels[b_slice]
            wa, wb = work[a_slice], work[b_slice]
            diff = (la != lb) & (la > 0) & (lb > 0)
            for lab_a, lab_b, pass_height in zip(la[diff], lb[diff], np.minimum(wa[diff], wb[diff])):
                saddle[int(lab_a)] = max(saddle[int(lab_a)], float(pass_height))
                saddle[int(lab_b)] = max(saddle[int(lab_b)], float(pass_height))
        edge = np.zeros_like(mask, dtype=bool)
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        mask_boundary = mask & ~ndimage.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
        peaks: list[SurfacePeak] = []
        for idx, (row, col) in enumerate(coords, start=1):
            row, col = int(row), int(col)
            region = labels == idx
            boundary_peak = bool(edge[row, col] or mask_boundary[row, col] or row < min_pix or col < min_pix or row >= z.shape[0] - min_pix or col >= z.shape[1] - min_pix)
            saddle_height = float(np.nanmin(work[region]) if saddle[idx] == -np.inf else saddle[idx])
            prominence = float(work[row, col] - saddle_height)
            if prominence + NUMERIC_EPS < threshold or (exclude_boundary and boundary_peak):
                continue
            k1, k2, curvature, residual = _fit_peak_curvature(work, mask, row, col, surface.dx, surface.dy, curvature_radius)
            peaks.append(SurfacePeak(row, col, float(surface.x[col]), float(surface.y[row]), float(z[row, col]), float(saddle_height / sign), prominence, boundary_peak, k1, k2, curvature, residual))
        return peaks
    except Exception:
        footprint = np.ones((max(3, 2 * min_pix + 1), max(3, 2 * min_pix + 1)), dtype=bool)
        local_max = (work == ndimage.maximum_filter(work, footprint=footprint, mode="constant", cval=-np.inf)) & mask
        peaks = []
        for row, col in np.argwhere(local_max):
            row, col = int(row), int(col)
            r0, r1 = max(0, row - min_pix), min(z.shape[0], row + min_pix + 1)
            c0, c1 = max(0, col - min_pix), min(z.shape[1], col + min_pix + 1)
            local = work[r0:r1, c0:c1]
            saddle_height = float(np.nanmin(local[np.isfinite(local)]))
            prominence = float(work[row, col] - saddle_height)
            boundary_peak = row < min_pix or col < min_pix or row >= z.shape[0] - min_pix or col >= z.shape[1] - min_pix
            if prominence + NUMERIC_EPS < threshold or (exclude_boundary and boundary_peak):
                continue
            k1, k2, curvature, residual = _fit_peak_curvature(work, mask, row, col, surface.dx, surface.dy, curvature_radius)
            peaks.append(SurfacePeak(row, col, float(surface.x[col]), float(surface.y[row]), float(z[row, col]), float(saddle_height / sign), prominence, boundary_peak, k1, k2, curvature, residual))
        return peaks


def compute_feature_parameters(surface: SurfaceGrid, sz: float, config: SurfaceMetricConfig) -> tuple[dict[str, ParameterResult], dict]:
    method = "local_extrema_watershed_prominence_engineering"
    threshold = float(config.feature_threshold_ratio * sz)
    peaks = _detect_surface_extrema(surface, threshold, config.minimum_peak_distance, config.exclude_boundary_peaks, config.curvature_window_radius, sign=1.0)
    valleys = _detect_surface_extrema(surface, threshold, config.minimum_peak_distance, config.exclude_boundary_peaks, config.curvature_window_radius, sign=-1.0)
    area = _projected_area(surface.valid_mask, surface.dx, surface.dy)
    warnings = ["Feature parameters use an engineering watershed/prominence implementation, not certified ISO reference software."]
    spd = float(len(peaks) / area) if area > NUMERIC_EPS else float("nan")
    curvatures = np.array([p.mean_curvature for p in peaks if np.isfinite(p.mean_curvature)], dtype=float)
    spc = float(np.mean(curvatures)) if curvatures.size else float("nan")
    peak_heights = np.array(sorted((p.height for p in peaks), reverse=True), dtype=float)
    valley_depths = np.array(sorted((-p.height for p in valleys), reverse=True), dtype=float)
    s5p = float(np.mean(peak_heights[:5])) if peak_heights.size >= 5 else float("nan")
    s5v = float(np.mean(valley_depths[:5])) if valley_depths.size >= 5 else float("nan")
    s10z = float(s5p + s5v) if np.isfinite(s5p) and np.isfinite(s5v) else float("nan")
    metadata = {"threshold": threshold, "peaks": peaks, "valleys": valleys, "peak_coordinates": np.array([(p.x, p.y, p.height) for p in peaks], dtype=float) if peaks else np.empty((0, 3)), "valley_coordinates": np.array([(p.x, p.y, p.height) for p in valleys], dtype=float) if valleys else np.empty((0, 3)), "peak_prominence": np.array([p.prominence for p in peaks], dtype=float), "valley_prominence": np.array([p.prominence for p in valleys], dtype=float), "peak_curvature": curvatures, "valid_curvature_peak_count": int(curvatures.size)}
    return {
        "Spd": _result("Spd", "峰密度", spd, f"{surface.lateral_unit}^-2", method, warnings=warnings, metadata=metadata, valid=np.isfinite(spd)),
        "Spc": _result("Spc", "峰曲率算术平均值", spc, f"{surface.height_unit}^-1", method, warnings=warnings, metadata=metadata, valid=np.isfinite(spc)),
        "S5p": _result("S5p", "五点峰高", s5p, surface.height_unit, method, warnings=warnings + ([] if peak_heights.size >= 5 else ["Fewer than five independent peaks."]), metadata=metadata, valid=np.isfinite(s5p)),
        "S5v": _result("S5v", "五点谷深", s5v, surface.height_unit, method, warnings=warnings + ([] if valley_depths.size >= 5 else ["Fewer than five independent valleys."]), metadata=metadata, valid=np.isfinite(s5v)),
        "S10z": _result("S10z", "表面十点高度", s10z, surface.height_unit, method, warnings=warnings, metadata=metadata, valid=np.isfinite(s10z)),
    }, metadata


def compute_surface_parameters(surface: SurfaceGrid, config: SurfaceMetricConfig | None = None) -> SurfaceParameterSet:
    config = config or SurfaceMetricConfig()
    surface = _prepared_surface(surface, center_height=config.center_height)
    all_warnings: list[str] = []
    height = compute_height_parameters(surface)
    hybrid, hybrid_intermediate = compute_hybrid_parameters(surface)
    autocorr = normalized_autocorrelation_2d(surface.z, surface.valid_mask, surface.dx, surface.dy, config.min_overlap_ratio)
    spatial, spatial_meta = compute_sal_str(autocorr, surface.dx, surface.dy, config.autocorrelation_threshold, config.autocorrelation_angle_step)
    if "Sal" in spatial:
        spatial["Sal"].unit = surface.lateral_unit
    functional: dict[str, ParameterResult] = {}
    volume: dict[str, ParameterResult] = {}
    material_meta = {}
    sk_meta = {}
    volume_meta = {}
    try:
        material = material_ratio_curve(surface.z, surface.valid_mask)
        mr, material_height = material["mr"], material["height"]
        functional = {"Sxp": compute_sxp(mr, material_height, config.sxp_p, config.sxp_q, surface.height_unit)}
        sk_family, sk_meta = compute_sk_family(mr, material_height, config.core_window_width, surface.height_unit)
        functional.update(sk_family)
        volume, volume_meta = compute_volume_parameters(mr, material_height, config.volume_p, config.volume_q, surface.height_unit)
        material_meta = material
    except Exception as exc:
        warning = f"Material ratio based parameters failed: {exc}"
        all_warnings.append(warning)
        for symbol in ("Sxp", "Sk", "Spk", "Svk", "Smr1", "Smr2"):
            functional[symbol] = _nan_result(symbol, symbol, "%" if symbol in ("Smr1", "Smr2") else surface.height_unit, "material_ratio", warning)
        for symbol in ("Vmp", "Vmc", "Vvc", "Vvv"):
            volume[symbol] = _nan_result(symbol, symbol, surface.height_unit, "material_ratio_volume", warning)
    direction_result = compute_structure_direction(surface.z, surface.valid_mask, surface.dx, surface.dy, low_frequency_exclusion=config.fft_low_frequency_exclusion, angular_resolution_deg=config.direction_angle_step)
    direction = {"Std": _result("Std", "结构方向", direction_result.std, "deg", "fft_directional_power_spectrum", warnings=direction_result.warnings, metadata={"dominant_frequency_angle": direction_result.dominant_frequency_angle, "second_direction": direction_result.second_direction, "third_direction": direction_result.third_direction, "direction_concentration": direction_result.direction_concentration}, valid=np.isfinite(direction_result.std))}
    feature, feature_meta = compute_feature_parameters(surface, height["Sz"].value, config)
    groups = (height, spatial, hybrid, functional, volume, direction, feature)
    intermediate = {
        "centered_z": surface.z,
        "valid_mask": surface.valid_mask,
        "autocorrelation": autocorr.acf,
        "autocorrelation_x_lags": autocorr.x_lags,
        "autocorrelation_y_lags": autocorr.y_lags,
        "autocorrelation_overlap": autocorr.overlap,
        "correlation_lengths": spatial_meta.get("correlation_lengths"),
        "correlation_length_angles": spatial_meta.get("angles_deg"),
        "material_ratio": material_meta.get("mr"),
        "material_height": material_meta.get("height"),
        "height_density": material_meta.get("density"),
        "height_density_edges": material_meta.get("density_edges"),
        "height_cdf": material_meta.get("cdf"),
        "height_cdf_values": material_meta.get("cdf_height"),
        "core_fit": sk_meta,
        "volume_curves": volume_meta,
        "fft_power": direction_result.power,
        "fft_fx": direction_result.fx,
        "fft_fy": direction_result.fy,
        "direction_angles": direction_result.angles,
        "direction_energy": direction_result.energy,
        "peaks": feature_meta.get("peaks", []),
        "valleys": feature_meta.get("valleys", []),
        "peak_coordinates": feature_meta.get("peak_coordinates"),
        "valley_coordinates": feature_meta.get("valley_coordinates"),
        "peak_prominence": feature_meta.get("peak_prominence"),
        "valley_prominence": feature_meta.get("valley_prominence"),
        "peak_curvature": feature_meta.get("peak_curvature"),
        "warnings": all_warnings + autocorr.warnings + direction_result.warnings + [w for group in groups for r in group.values() for w in r.warnings],
        **hybrid_intermediate,
    }
    return SurfaceParameterSet(height, spatial, hybrid, functional, volume, direction, feature, intermediate)


def _surface_grid_from_points(points: np.ndarray, grid_size: int = 180, level_grid: bool = True) -> tuple[SurfaceGrid, np.ndarray, np.ndarray]:
    grid_x, grid_y, grid_z = grid_surface(points, grid_size=grid_size)
    valid_mask = np.isfinite(grid_z)
    if level_grid:
        grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
        valid_points = grid_points[np.isfinite(grid_points[:, 2])]
        if len(valid_points) >= 3:
            leveled_points = plane_level(valid_points)
            leveled_grid = griddata((leveled_points[:, 0], leveled_points[:, 1]), leveled_points[:, 2], (grid_x, grid_y), method="linear")
            nearest = griddata((leveled_points[:, 0], leveled_points[:, 1]), leveled_points[:, 2], (grid_x, grid_y), method="nearest")
            grid_z = np.where(np.isfinite(leveled_grid), leveled_grid, nearest)
            valid_mask = np.isfinite(grid_z)
    dx = abs(float(np.nanmean(np.diff(grid_x, axis=1))))
    dy = abs(float(np.nanmean(np.diff(grid_y, axis=0))))
    return SurfaceGrid(grid_z, grid_x[0, :], grid_y[:, 0], valid_mask, dx, dy, "unit", "unit"), grid_x, grid_y


def _flatten_surface_parameter_set(parameters: SurfaceParameterSet) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for group in (parameters.height, parameters.spatial, parameters.hybrid, parameters.functional, parameters.volume, parameters.direction, parameters.feature):
        for symbol, result in group.items():
            metrics[symbol] = float(result.value)
            metrics[f"{symbol}_valid"] = 1.0 if result.valid else 0.0
    std_meta = parameters.direction.get("Std").metadata if "Std" in parameters.direction else {}
    metrics["Std_frequency_angle"] = float(std_meta.get("dominant_frequency_angle", float("nan")))
    metrics["Std_second_direction"] = float(std_meta.get("second_direction", float("nan")))
    metrics["Std_third_direction"] = float(std_meta.get("third_direction", float("nan")))
    metrics["Std_concentration"] = float(std_meta.get("direction_concentration", float("nan")))
    metrics["Peak_count"] = float(len(parameters.intermediate_results.get("peaks", [])))
    metrics["Valley_count"] = float(len(parameters.intermediate_results.get("valleys", [])))
    metrics["Surface_warning_count"] = float(len(parameters.intermediate_results.get("warnings", [])))
    return metrics


def calculate_roughness_metrics(points: np.ndarray) -> dict[str, float]:
    surface, _, _ = _surface_grid_from_points(points, grid_size=180, level_grid=True)
    parameters = compute_surface_parameters(surface, SurfaceMetricConfig())
    metrics = _flatten_surface_parameter_set(parameters)
    leveled = parameters.intermediate_results["centered_z"]
    dz_dx = parameters.intermediate_results.get("dz_dx")
    dz_dy = parameters.intermediate_results.get("dz_dy")
    gradient_mask = parameters.intermediate_results.get("gradient_valid_mask")
    slope = np.sqrt(dz_dx**2 + dz_dy**2) if dz_dx is not None and dz_dy is not None else np.full_like(leveled, np.nan)
    metrics.update(
        {
            "点数": float(len(points)),
            "X跨度": float(np.ptp(points[:, 0])),
            "Y跨度": float(np.ptp(points[:, 1])),
            "Ra": metrics.get("Sa", float("nan")),
            "Sq/RMS": metrics.get("Sq", float("nan")),
            "Rz": metrics.get("Sz", float("nan")),
            "平均坡度(°)": float(np.degrees(np.nanmean(np.arctan(slope[gradient_mask])))) if gradient_mask is not None and np.any(gradient_mask) else float("nan"),
            "最大坡度(°)": float(np.degrees(np.nanmax(np.arctan(slope[gradient_mask])))) if gradient_mask is not None and np.any(gradient_mask) else float("nan"),
            "Sdr_ratio": metrics.get("Sdr", float("nan")) / 100.0 if np.isfinite(metrics.get("Sdr", float("nan"))) else float("nan"),
        }
    )

    spacing = float(np.sqrt(abs(surface.dx * surface.dy)))
    z2_values = []
    jrc_values = []
    for angle in (0, 45, 90, 135):
        angle_z2 = []
        angle_jrc = []
        for rr, cc in profile_indices(leveled.shape, angle):
            z2, jrc = jrc_from_profile(leveled[rr, cc], spacing)
            if np.isfinite(z2):
                angle_z2.append(z2)
            if np.isfinite(jrc):
                angle_jrc.append(jrc)
        metrics[f"Z2_{angle}°"] = float(np.mean(angle_z2)) if angle_z2 else float("nan")
        metrics[f"JRC_{angle}°"] = float(np.mean(angle_jrc)) if angle_jrc else float("nan")
        z2_values.extend(angle_z2)
        jrc_values.extend(angle_jrc)
    metrics["Z2综合"] = float(np.mean(z2_values)) if z2_values else float("nan")
    metrics["JRC综合"] = float(np.mean(jrc_values)) if jrc_values else float("nan")
    metrics["lgG"] = estimate_lg_g(leveled, spacing)
    metrics["分形维数D(盒维近似)"] = estimate_fractal_box_dimension(leveled)
    return metrics


def crop_xyz_box(
    points: np.ndarray,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    zmin: float,
    zmax: float,
) -> np.ndarray:
    lo_x, hi_x = sorted((xmin, xmax))
    lo_y, hi_y = sorted((ymin, ymax))
    lo_z, hi_z = sorted((zmin, zmax))
    mask = (
        (points[:, 0] >= lo_x)
        & (points[:, 0] <= hi_x)
        & (points[:, 1] >= lo_y)
        & (points[:, 1] <= hi_y)
        & (points[:, 2] >= lo_z)
        & (points[:, 2] <= hi_z)
    )
    return points[mask]


def crop_xy_rect(points: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float) -> np.ndarray:
    return crop_xyz_box(points, xmin, xmax, ymin, ymax, points[:, 2].min(), points[:, 2].max())


def extract_top_surface(
    points: np.ndarray,
    bins: int = 420,
    z_tolerance: float | None = None,
    edge_erosion: int = 2,
) -> np.ndarray:
    """Keep the upper envelope of a block-shaped point cloud.

    For each XY bin, only points close to the local maximum Z are retained.
    This removes the bottom and vertical side faces before JRC analysis.
    """
    if len(points) < 3:
        return points

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    x_span = float(np.ptp(x))
    y_span = float(np.ptp(y))
    z_span = float(np.ptp(z))
    if x_span <= 0 or y_span <= 0:
        cutoff = np.nanpercentile(z, 95.0)
        return points[z >= cutoff]

    max_bins = max(12, min(int(bins), int(np.sqrt(len(points)))))
    nx = max(12, max_bins)
    ny = max(12, int(round(max_bins * y_span / max(x_span, 1e-12))))
    ny = min(max(ny, 12), max_bins * 2)

    ix = np.floor((x - x.min()) / x_span * (nx - 1)).astype(np.int64)
    iy = np.floor((y - y.min()) / y_span * (ny - 1)).astype(np.int64)
    cell = iy * nx + ix

    cell_max = np.full(nx * ny, -np.inf, dtype=float)
    np.maximum.at(cell_max, cell, z)
    local_max = cell_max[cell]

    if z_tolerance is None:
        xy_step = max(x_span / max(nx - 1, 1), y_span / max(ny - 1, 1))
        z_tolerance = max(z_span * 0.001, xy_step * 0.05, 1e-9)

    occupied = np.isfinite(cell_max).reshape(ny, nx)
    if edge_erosion > 0 and occupied.sum() > 0:
        interior = ndimage.binary_erosion(occupied, structure=np.ones((3, 3), dtype=bool), iterations=edge_erosion)
        if interior.sum() >= max(20, occupied.sum() * 0.25):
            interior_cell = interior.reshape(-1)[cell]
        else:
            interior_cell = np.ones(len(points), dtype=bool)
    else:
        interior_cell = np.ones(len(points), dtype=bool)

    top = points[interior_cell & (z >= local_max - z_tolerance)]
    if len(top) < max(20, len(points) * 0.002):
        top = points[z >= np.nanpercentile(z, 95.0)]

    if len(top) > 30:
        k = min(24, len(top))
        tree = cKDTree(top[:, :2])
        _, neighbors = tree.query(top[:, :2], k=k)
        neighbor_z = top[neighbors, 2] if k > 1 else top[:, 2][:, None]
        local_median = np.median(neighbor_z, axis=1)
        residual_tol = max(z_tolerance * 3.0, float(np.nanstd(top[:, 2])) * 0.25, z_span * 0.003, 1e-9)
        cleaned = top[top[:, 2] >= local_median - residual_tol]
        if len(cleaned) >= max(20, len(top) * 0.60):
            top = cleaned
    return top


def generate_random_surface(
    length_x: float,
    length_y: float,
    nx: int,
    ny: int,
    amplitude: float,
    seed: int = 42,
    roughness_exp: float = 1.15,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=(ny, nx))
    spectrum = np.fft.rfft2(noise)
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.rfftfreq(nx)[None, :]
    radius = np.sqrt(fx**2 + fy**2)
    radius[0, 0] = 1.0
    spectrum *= 1.0 / (radius**roughness_exp)
    z = np.fft.irfft2(spectrum, s=noise.shape)
    z = z - np.mean(z)
    z = z / max(np.std(z), 1e-9) * amplitude
    x = np.linspace(0.0, length_x, nx)
    y = np.linspace(0.0, length_y, ny)
    grid_x, grid_y = np.meshgrid(x, y)
    return np.column_stack([grid_x.ravel(), grid_y.ravel(), z.ravel()])


def profile_from_points(points: np.ndarray, direction: str = "U", samples: int = 220) -> tuple[np.ndarray, np.ndarray]:
    grid_x, grid_y, grid_z = grid_surface(points, grid_size=samples)
    grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
    z = plane_level(grid_points).reshape(grid_z.shape[0], grid_z.shape[1], 3)[:, :, 2]
    if direction.upper() == "V":
        col = z.shape[1] // 2
        distance = grid_y[:, col]
        height = z[:, col]
    else:
        row = z.shape[0] // 2
        distance = grid_x[row]
        height = z[row]
    return distance, height


def offset_profile_from_points(
    points: np.ndarray,
    direction: str = "U",
    samples: int = 220,
    offset_ratio: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    grid_x, grid_y, grid_z = grid_surface(points, grid_size=samples)
    grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
    z = plane_level(grid_points).reshape(grid_z.shape[0], grid_z.shape[1], 3)[:, :, 2]
    offset_ratio = float(np.clip(offset_ratio, -0.45, 0.45))
    if direction.upper() == "V":
        col = int(np.clip(round((0.5 + offset_ratio) * (z.shape[1] - 1)), 0, z.shape[1] - 1))
        distance = grid_y[:, col]
        height = z[:, col]
        fixed_coord = float(grid_x[0, col])
        spacing = float(np.nanmean(np.diff(grid_y[:, col])))
    else:
        row = int(np.clip(round((0.5 + offset_ratio) * (z.shape[0] - 1)), 0, z.shape[0] - 1))
        distance = grid_x[row]
        height = z[row]
        fixed_coord = float(grid_y[row, 0])
        spacing = float(np.nanmean(np.diff(grid_x[row])))
    return distance, height, fixed_coord, abs(spacing)


def coordinate_profile_from_points(
    points: np.ndarray,
    direction: str = "U",
    fixed_coordinate: float | None = None,
    samples: int = 220,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    grid_x, grid_y, grid_z = grid_surface(points, grid_size=samples)
    grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
    z = plane_level(grid_points).reshape(grid_z.shape[0], grid_z.shape[1], 3)[:, :, 2]
    if direction.upper() == "V":
        x_values = grid_x[0]
        target = float(np.nanmean(x_values)) if fixed_coordinate is None else fixed_coordinate
        col = int(np.nanargmin(np.abs(x_values - target)))
        distance = grid_y[:, col]
        height = z[:, col]
        fixed = float(grid_x[0, col])
        spacing = float(np.nanmean(np.diff(grid_y[:, col])))
    else:
        y_values = grid_y[:, 0]
        target = float(np.nanmean(y_values)) if fixed_coordinate is None else fixed_coordinate
        row = int(np.nanargmin(np.abs(y_values - target)))
        distance = grid_x[row]
        height = z[row]
        fixed = float(grid_y[row, 0])
        spacing = float(np.nanmean(np.diff(grid_x[row])))
    return distance, height, fixed, abs(spacing)


def export_ascii_stl(points: np.ndarray, path: Path, grid_size: int = 180) -> None:
    grid_x, grid_y, grid_z = grid_surface(points, grid_size=grid_size)
    vertices = np.stack([grid_x, grid_y, grid_z], axis=-1)

    def normal(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        return n / length if length > 0 else np.array([0.0, 0.0, 1.0])

    lines = ["solid rough_surface"]
    rows, cols = grid_z.shape
    for r in range(rows - 1):
        for c in range(cols - 1):
            quad = [vertices[r, c], vertices[r, c + 1], vertices[r + 1, c + 1], vertices[r + 1, c]]
            for tri in ((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])):
                n = normal(*tri)
                lines.append(f"  facet normal {n[0]:.8e} {n[1]:.8e} {n[2]:.8e}")
                lines.append("    outer loop")
                for vertex in tri:
                    lines.append(f"      vertex {vertex[0]:.8e} {vertex[1]:.8e} {vertex[2]:.8e}")
                lines.append("    endloop")
                lines.append("  endfacet")
    lines.append("endsolid rough_surface")
    path.write_text("\n".join(lines), encoding="utf-8")


def read_two_column_curve(path: Path) -> np.ndarray:
    df = pd.read_csv(path, comment="#", header=None, sep=None, engine="python")
    numeric = df.apply(pd.to_numeric, errors="coerce").dropna()
    if numeric.shape[1] < 2 or len(numeric) < 3:
        raise ValueError("CSV 至少需要两列数值和三行数据。")
    return numeric.iloc[:, :2].to_numpy(dtype=float)


def linear_stiffness_from_curve(curve: np.ndarray, area: float = 1.0) -> float:
    x = curve[:, 0]
    y = curve[:, 1] / max(area, 1e-12)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    lo = int(len(x) * 0.2)
    hi = max(lo + 3, int(len(x) * 0.8))
    slope, _ = np.polyfit(x[lo:hi], y[lo:hi], 1)
    return float(slope)


def grasselli_model(theta: np.ndarray, l0: float, theta_max: float, c_value: float) -> np.ndarray:
    ratio = np.clip((theta_max - theta) / max(theta_max, 1e-12), 0.0, None)
    return l0 * ratio**c_value


def calculate_grasselli_analysis(
    points: np.ndarray,
    grid_spacing: float | None = None,
    grid_size: int | None = None,
    bin_width: float = 1.0,
) -> GrasselliResult:
    if len(points) < 3:
        raise ValueError("点数太少，无法进行 Grasselli 分析。")

    source = statistical_denoise(points) if len(points) > 24 else points.copy()
    if grid_spacing is not None and grid_spacing > 0:
        x_span = float(np.ptp(source[:, 0]))
        y_span = float(np.ptp(source[:, 1]))
        nx = int(np.clip(np.ceil(x_span / grid_spacing) + 1, 30, 420))
        ny = int(np.clip(np.ceil(y_span / grid_spacing) + 1, 30, 420))
        grid_size = max(nx, ny)
    else:
        grid_size = int(np.clip(grid_size or 180, 30, 420))

    grid_x, grid_y, grid_z = grid_surface(source, grid_size=grid_size)
    grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
    dem = plane_level(grid_points).reshape(grid_z.shape[0], grid_z.shape[1], 3)[:, :, 2]
    dx = abs(float(np.nanmean(np.diff(grid_x, axis=1))))
    dy = abs(float(np.nanmean(np.diff(grid_y, axis=0))))
    if dx <= 0 or dy <= 0:
        raise ValueError("网格间距无效，无法计算视倾角。")

    dz_dy, dz_dx = np.gradient(dem, dy, dx)
    dip = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))
    dip_flat = dip[np.isfinite(dip)]
    dip_flat = dip_flat[dip_flat >= 0]
    if dip_flat.size < 8:
        raise ValueError("有效视倾角数据太少，无法拟合。")

    dip_sorted = np.sort(dip_flat)
    cumulative_ratio = np.array([np.mean(dip_flat >= theta) for theta in dip_sorted], dtype=float)

    bin_width = max(float(bin_width), 0.1)
    theta_max_data = float(np.nanmax(dip_flat))
    theta_bins = np.arange(0.0, np.ceil(theta_max_data / bin_width) * bin_width + bin_width, bin_width)
    sampled_theta = []
    sampled_ratio = []
    for theta in theta_bins:
        ratio = float(np.mean(dip_flat >= theta))
        if ratio > 0:
            sampled_theta.append(theta)
            sampled_ratio.append(ratio)
    sampled_theta = np.asarray(sampled_theta, dtype=float)
    sampled_ratio = np.asarray(sampled_ratio, dtype=float)
    if sampled_theta.size < 4:
        raise ValueError("1°采样点太少，无法拟合 Grasselli 曲线。")

    fit_mask = (sampled_ratio > 0) & (sampled_ratio <= 1.05)
    theta_data = sampled_theta[fit_mask]
    ratio_data = sampled_ratio[fit_mask]
    lower_theta_max = max(theta_max_data * 0.98, theta_data.max() + bin_width)
    upper_theta_max = max(theta_max_data * 1.35, lower_theta_max + bin_width)
    try:
        popt, _ = optimize.curve_fit(
            grasselli_model,
            theta_data,
            ratio_data,
            p0=(1.0, max(theta_max_data * 1.05, theta_data.max() + bin_width), 2.0),
            bounds=([0.5, lower_theta_max, 0.05], [1.5, upper_theta_max, 20.0]),
            maxfev=20000,
        )
    except Exception:
        popt = np.array([1.0, max(theta_max_data, theta_data.max() + bin_width), 1.0], dtype=float)

    l0, theta_max, c_value = (float(v) for v in popt)
    theta_fit = np.linspace(0.0, theta_max, 300)
    ratio_fit = grasselli_model(theta_fit, l0, theta_max, c_value)
    prediction = grasselli_model(theta_data, l0, theta_max, c_value)
    residual = ratio_data - prediction
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((ratio_data - np.mean(ratio_data)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    dof = max(len(theta_data) - 3, 1)

    metrics = {
        "L0": l0,
        "theta_max(deg)": theta_max,
        "C": c_value,
        "A*_theta_max": float(grasselli_model(np.array([theta_max]), l0, theta_max, c_value)[0]),
        "mean_dip(deg)": float(np.mean(dip_flat)),
        "max_dip(deg)": theta_max_data,
        "std_dip(deg)": float(np.std(dip_flat)),
        "sample_count": float(len(sampled_theta)),
        "grid_size": float(grid_size),
        "reduced_chi_square": ss_res / dof,
        "R2": float(r2),
    }
    return GrasselliResult(dip_sorted, cumulative_ratio, sampled_theta, sampled_ratio, theta_fit, ratio_fit, metrics)


def calculate_joint_mechanics(
    jrc0: float,
    jcs: float,
    phi_b_deg: float,
    sigma_n: float,
    length_n: float,
    length_0: float,
    area: float,
    normal_curve: np.ndarray | None = None,
    shear_curve: np.ndarray | None = None,
    kn_manual: float | None = None,
    ks_manual: float | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    if jrc0 <= 0 or jcs <= 0 or sigma_n <= 0 or length_n <= 0 or length_0 <= 0 or area <= 0:
        raise ValueError("JRC、JCS、法向应力、长度和面积都必须大于 0。")

    jrcn = jrc0 * (length_n / length_0) ** (-0.02 * jrc0)
    ratio = max(jcs / sigma_n, 1.000001)
    phi_peak = phi_b_deg + jrcn * np.log10(ratio)
    phi_peak = float(np.clip(phi_peak, 0.0, 89.0))
    tau_peak = float(sigma_n * np.tan(np.deg2rad(phi_peak)))

    stress_max = max(sigma_n * 3.0, min(jcs * 0.6, sigma_n + 1.0))
    sigma_curve = np.linspace(max(0.01, sigma_n * 0.05), stress_max, 120)
    phi_curve = phi_b_deg + jrcn * np.log10(np.maximum(jcs / sigma_curve, 1.000001))
    phi_curve = np.clip(phi_curve, 0.0, 89.0)
    tau_curve = sigma_curve * np.tan(np.deg2rad(phi_curve))
    slope, intercept = np.polyfit(sigma_curve, tau_curve, 1)
    phi_eq = float(np.rad2deg(np.arctan(slope)))
    c_eq = float(intercept)

    if normal_curve is not None:
        kn = linear_stiffness_from_curve(normal_curve, area)
    elif kn_manual is not None and kn_manual > 0:
        kn = float(kn_manual)
    else:
        kn = float((jcs / sigma_n) ** 0.35 * (100.0 / (1.0 + jrcn)))

    if shear_curve is not None:
        ks = linear_stiffness_from_curve(shear_curve, area)
    elif ks_manual is not None and ks_manual > 0:
        ks = float(ks_manual)
    else:
        ks = float(max(kn * 0.25, kn * np.tan(np.deg2rad(phi_peak)) * 0.12))

    displacement = np.linspace(0.0, 10.0, 120)
    tau_displacement = tau_peak * (1.0 - np.exp(-displacement / max(tau_peak / max(ks, 1e-9), 0.1)))
    normal_closure = sigma_n * (1.0 - np.exp(-displacement / max(sigma_n / max(kn, 1e-9), 0.1)))

    metrics = {
        "JRC0": float(jrc0),
        "JRCn": float(jrcn),
        "JCS(MPa)": float(jcs),
        "sigma_n(MPa)": float(sigma_n),
        "phi_b(deg)": float(phi_b_deg),
        "phi_peak(deg)": phi_peak,
        "tau_peak(MPa)": tau_peak,
        "phi_eq(deg)": phi_eq,
        "c_eq(MPa)": c_eq,
        "Kn(MPa/mm)": float(kn),
        "Ks(MPa/mm)": float(ks),
    }
    return metrics, np.column_stack([sigma_curve, tau_curve]), np.column_stack([displacement, tau_displacement]), np.column_stack([displacement, normal_closure])


class PointCloudProcessingEngine(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("粗糙点云处理引擎 2026A")
        self.resize(1280, 820)
        self.records: list[PointCloudRecord] = []
        self.current_index: int | None = None
        self.last_metrics: dict[str, float] | None = None
        self.last_jrc_analysis: JRCAnalysisResult | None = None
        self.last_jrc_metrics: dict[str, object] | None = None
        self.last_area_result: SurfaceParameterSet | None = None
        self.last_area_points: np.ndarray | None = None
        self.last_jrc_points: np.ndarray | None = None
        self.last_grasselli_result: GrasselliResult | None = None
        self.last_directional_grasselli = None
        self.last_grasselli_points: np.ndarray | None = None
        self.mech_jrc_source: dict | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        main = QWidget()
        self.setCentralWidget(main)
        root = QVBoxLayout(main)
        root.setContentsMargins(10, 10, 10, 10)

        header = QLabel("粗糙点云处理引擎   ENGINE for POINT CLOUD PROCESSING")
        header.setObjectName("Header")
        root.addWidget(header)

        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter, stretch=1)

        self.pages = QStackedWidget()
        workbench = QWidget()
        workbench_layout = QHBoxLayout(workbench)
        workbench_layout.setContentsMargins(0, 0, 0, 0)
        center = self._build_center_panel()
        right = self._build_right_panel()
        workbench_layout.addWidget(center, stretch=4)
        workbench_layout.addWidget(right, stretch=2)
        self.pages.addWidget(workbench)
        self.pages.addWidget(self._build_jrc_page())
        self.pages.addWidget(self._build_grasselli_page())
        self.pages.addWidget(self._build_area_method_page())
        self.pages.addWidget(self._build_surface_post_page())
        self.pages.addWidget(self._build_profile_post_page())
        self.pages.addWidget(self._build_random_surface_page())
        self.pages.addWidget(self._build_mechanics_page())

        left = self._build_left_panel()
        splitter.addWidget(left)
        splitter.addWidget(self.pages)
        splitter.setSizes([170, 1090])

        self.status = QLabel("就绪：导入 .xyz 文件开始处理。")
        root.addWidget(self.status)

        self.setStyleSheet(
            """
            QMainWindow { background: #f6f7f9; }
            QLabel#Header {
                background: #090909; color: white; font-size: 22px;
                font-weight: 700; padding: 12px 18px;
            }
            QGroupBox {
                border: 1px solid #c9cdd2; margin-top: 12px;
                font-weight: 700; background: white;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
            QPushButton {
                min-height: 30px; background: #b9925e; color: white;
                border: 0; padding: 5px 8px; font-weight: 600;
            }
            QPushButton:hover { background: #9e7a4a; }
            QPushButton#Danger { background: #d33c32; }
            QPushButton#Danger:hover { background: #b72f27; }
            QTableWidget { background: white; gridline-color: #d8dce0; }
            """
        )

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 8, 0)
        modules = (
            "点云预处理",
            "JRC节理面粗糙度计算",
            "Grasselli Aθ拟合",
            "区域法三维粗糙度参数",
            "粗糙面后处理",
            "剖面线后处理",
            "随机粗糙面生成",
            "结构面力学参数",
        )
        for index, text in enumerate(modules):
            button = QPushButton(text)
            button.clicked.connect(lambda _, page=index, value=text: self.switch_module(page, value))
            layout.addWidget(button)
        layout.addStretch()
        return panel

    def switch_module(self, page: int, name: str) -> None:
        if page < self.pages.count():
            self.pages.setCurrentIndex(page)
        else:
            self.pages.setCurrentIndex(0)
        self.status.setText(f"当前模块：{name}")

    def _build_center_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["序号", "数据名", "原始点数", "处理后点数", "文件路径", "状态"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.itemSelectionChanged.connect(self.select_from_table)
        layout.addWidget(self.table, stretch=2)

        previews = QGridLayout()
        self.view_3d = MplView("3d", "三维视图")
        self.view_top = MplView(None, "俯视图")
        self.view_front = MplView(None, "前视图")
        self.view_left = MplView(None, "左视图")
        previews.addWidget(self.view_3d, 0, 0)
        previews.addWidget(self.view_top, 0, 1)
        previews.addWidget(self.view_front, 1, 0)
        previews.addWidget(self.view_left, 1, 1)
        layout.addLayout(previews, stretch=5)
        return panel

    def _build_jrc_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 8, 0)

        data_box = QGroupBox("1 数据输入")
        data_form = QFormLayout(data_box)
        self.jrc_data_combo = QComboBox()
        self.jrc_data_combo.currentIndexChanged.connect(self.select_jrc_dataset)
        data_form.addRow("数据", self.jrc_data_combo)
        self.jrc_import_button = QPushButton("导入点云")
        self.jrc_import_button.clicked.connect(self.import_xyz)
        data_form.addRow(self.jrc_import_button)
        controls_layout.addWidget(data_box)

        region_box = QGroupBox("2 区域与顶面")
        region_form = QFormLayout(region_box)
        self.jrc_region_mode = QComboBox()
        self.jrc_region_mode.addItems(["全部区域", "矩形区域"])
        self.jrc_xmin = QLineEdit("")
        self.jrc_xmax = QLineEdit("")
        self.jrc_ymin = QLineEdit("")
        self.jrc_ymax = QLineEdit("")
        region_form.addRow("区域", self.jrc_region_mode)
        region_form.addRow("X min", self.jrc_xmin)
        region_form.addRow("X max", self.jrc_xmax)
        region_form.addRow("Y min", self.jrc_ymin)
        region_form.addRow("Y max", self.jrc_ymax)
        self.jrc_fill_bounds_button = QPushButton("读取范围")
        self.jrc_fill_bounds_button.clicked.connect(self.fill_jrc_bounds)
        region_form.addRow(self.jrc_fill_bounds_button)
        self.jrc_top_check = QCheckBox("只分析顶面")
        self.jrc_top_check.setChecked(True)
        region_form.addRow(self.jrc_top_check)
        controls_layout.addWidget(region_box)

        profile_box = QGroupBox("3 剖面参数")
        profile_form = QFormLayout(profile_box)
        self.jrc_profile_count = QLineEdit("9")
        self.jrc_grid_size = QLineEdit("180")
        self.jrc_direction_start = QLineEdit("0")
        self.jrc_direction_stop = QLineEdit("180")
        self.jrc_direction_step = QLineEdit("5")
        self.jrc_sampling_interval = QLineEdit("")
        self.jrc_model_combo = QComboBox()
        self.jrc_model_combo.addItems(list(JRC_MODELS.keys()))
        self.jrc_local_map_check = QCheckBox("计算局部JRC")
        self.jrc_resolution_check = QCheckBox("执行分辨率分析")
        self.jrc_resolution_check.setChecked(True)
        self.jrc_local_window = QLineEdit("")
        self.jrc_u_coord = QLineEdit("")
        self.jrc_v_coord = QLineEdit("")
        profile_form.addRow("剖面条数", self.jrc_profile_count)
        profile_form.addRow("网格精度", self.jrc_grid_size)
        profile_form.addRow("方向起点(°)", self.jrc_direction_start)
        profile_form.addRow("方向终点(°)", self.jrc_direction_stop)
        profile_form.addRow("方向步长(°)", self.jrc_direction_step)
        profile_form.addRow("剖面采样间距", self.jrc_sampling_interval)
        profile_form.addRow("Z2经验模型", self.jrc_model_combo)
        profile_form.addRow(self.jrc_local_map_check)
        profile_form.addRow("局部窗口尺寸", self.jrc_local_window)
        profile_form.addRow(self.jrc_resolution_check)
        profile_form.addRow("U坐标(V剖面)", self.jrc_u_coord)
        profile_form.addRow("V坐标(U剖面)", self.jrc_v_coord)
        controls_layout.addWidget(profile_box)

        actions_box = QGroupBox("4 计算与导出")
        actions_layout = QVBoxLayout(actions_box)
        self.jrc_preview_button = QPushButton("预览区域")
        self.jrc_preview_button.clicked.connect(self.preview_jrc_region)
        self.jrc_calculate_button = QPushButton("一键计算JRC")
        self.jrc_calculate_button.clicked.connect(self.calculate_jrc_page)
        self.jrc_export_button = QPushButton("导出报告")
        self.jrc_export_button.clicked.connect(self.export_jrc_page_report)
        actions_layout.addWidget(self.jrc_preview_button)
        actions_layout.addWidget(self.jrc_calculate_button)
        actions_layout.addWidget(self.jrc_export_button)
        self.jrc_result_label = QLabel("JRC: -\nZ2: -\nD: -\nlgG: -")
        self.jrc_result_label.setWordWrap(True)
        actions_layout.addWidget(self.jrc_result_label)
        controls_layout.addWidget(actions_box)
        controls_layout.addStretch()

        plots = QWidget()
        plots_layout = QGridLayout(plots)
        self.jrc_view_raw = MplView("3d", "原始/区域点云")
        self.jrc_view_surface = MplView("3d", "粗糙面")
        self.jrc_view_region = MplView(None, "区域俯视")
        self.jrc_view_profile = MplView(None, "剖面轮廓")
        plots_layout.addWidget(self.jrc_view_raw, 0, 0)
        plots_layout.addWidget(self.jrc_view_surface, 0, 1)
        plots_layout.addWidget(self.jrc_view_region, 1, 0)
        plots_layout.addWidget(self.jrc_view_profile, 1, 1)

        layout.addWidget(controls, stretch=1)
        layout.addWidget(plots, stretch=4)
        return page

    def _build_grasselli_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 8, 0)

        data_box = QGroupBox("1 数据输入")
        data_form = QFormLayout(data_box)
        self.grasselli_data_combo = QComboBox()
        self.grasselli_data_combo.currentIndexChanged.connect(self.select_grasselli_dataset)
        data_form.addRow("数据", self.grasselli_data_combo)
        self.grasselli_import_button = QPushButton("导入点云")
        self.grasselli_import_button.clicked.connect(self.import_xyz)
        data_form.addRow(self.grasselli_import_button)
        controls_layout.addWidget(data_box)

        region_box = QGroupBox("2 区域与顶面")
        region_form = QFormLayout(region_box)
        self.grasselli_region_mode = QComboBox()
        self.grasselli_region_mode.addItems(["全部区域", "矩形区域"])
        self.grasselli_xmin = QLineEdit("")
        self.grasselli_xmax = QLineEdit("")
        self.grasselli_ymin = QLineEdit("")
        self.grasselli_ymax = QLineEdit("")
        region_form.addRow("区域", self.grasselli_region_mode)
        region_form.addRow("X min", self.grasselli_xmin)
        region_form.addRow("X max", self.grasselli_xmax)
        region_form.addRow("Y min", self.grasselli_ymin)
        region_form.addRow("Y max", self.grasselli_ymax)
        self.grasselli_fill_bounds_button = QPushButton("读取范围")
        self.grasselli_fill_bounds_button.clicked.connect(self.fill_grasselli_bounds)
        region_form.addRow(self.grasselli_fill_bounds_button)
        self.grasselli_top_check = QCheckBox("只分析顶面")
        self.grasselli_top_check.setChecked(True)
        region_form.addRow(self.grasselli_top_check)
        controls_layout.addWidget(region_box)

        param_box = QGroupBox("3 计算参数")
        param_form = QFormLayout(param_box)
        self.grasselli_grid_size = QLineEdit("180")
        self.grasselli_grid_spacing = QLineEdit("")
        self.grasselli_bin_width = QLineEdit("1.0")
        self.grasselli_direction = QLineEdit("0")
        self.grasselli_scan_all_check = QCheckBox("扫描全部方向")
        self.grasselli_direction_step = QLineEdit("5")
        self.grasselli_theta_quantile = QLineEdit("0.995")
        param_form.addRow("网格精度", self.grasselli_grid_size)
        param_form.addRow("网格间距(可空)", self.grasselli_grid_spacing)
        param_form.addRow("采样间隔(°)", self.grasselli_bin_width)
        param_form.addRow("剪切方向θ(°)", self.grasselli_direction)
        param_form.addRow(self.grasselli_scan_all_check)
        param_form.addRow("方向步长(°)", self.grasselli_direction_step)
        param_form.addRow("theta_max分位数", self.grasselli_theta_quantile)
        controls_layout.addWidget(param_box)

        actions_box = QGroupBox("4 计算与导出")
        actions_layout = QVBoxLayout(actions_box)
        self.grasselli_preview_button = QPushButton("预览区域")
        self.grasselli_preview_button.clicked.connect(self.preview_grasselli_region)
        self.grasselli_calculate_button = QPushButton("计算Grasselli拟合")
        self.grasselli_calculate_button.clicked.connect(self.calculate_grasselli_page)
        self.grasselli_export_button = QPushButton("导出图表/数据")
        self.grasselli_export_button.clicked.connect(self.export_grasselli_page)
        actions_layout.addWidget(self.grasselli_preview_button)
        actions_layout.addWidget(self.grasselli_calculate_button)
        actions_layout.addWidget(self.grasselli_export_button)
        self.grasselli_result_label = QLabel("theta_max: -\nC: -\nR2: -")
        self.grasselli_result_label.setWordWrap(True)
        actions_layout.addWidget(self.grasselli_result_label)
        controls_layout.addWidget(actions_box)
        controls_layout.addStretch()

        preview = QWidget()
        preview_layout = QGridLayout(preview)
        self.grasselli_relation_view = MplView(None, "Grasselli Aθ")
        self.grasselli_region_view = MplView(None, "分析区域")
        self.grasselli_dip_view = MplView(None, "视倾角分布")
        self.grasselli_table = QTableWidget(0, 2)
        self.grasselli_table.setHorizontalHeaderLabels(["参数", "值"])
        self.grasselli_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        preview_layout.addWidget(self.grasselli_relation_view, 0, 0, 1, 2)
        preview_layout.addWidget(self.grasselli_region_view, 1, 0)
        preview_layout.addWidget(self.grasselli_dip_view, 1, 1)
        preview_layout.addWidget(self.grasselli_table, 2, 0, 1, 2)

        layout.addWidget(controls, stretch=1)
        layout.addWidget(preview, stretch=4)
        return page

    def _build_area_method_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 8, 0)

        data_box = QGroupBox("1 数据输入")
        data_form = QFormLayout(data_box)
        self.area_data_combo = QComboBox()
        self.area_data_combo.currentIndexChanged.connect(self.select_area_dataset)
        data_form.addRow("数据", self.area_data_combo)
        self.area_import_button = QPushButton("导入点云")
        self.area_import_button.clicked.connect(self.import_xyz)
        data_form.addRow(self.area_import_button)
        controls_layout.addWidget(data_box)

        region_box = QGroupBox("2 区域与顶面")
        region_form = QFormLayout(region_box)
        self.area_region_mode = QComboBox()
        self.area_region_mode.addItems(["全部区域", "矩形区域"])
        self.area_xmin = QLineEdit("")
        self.area_xmax = QLineEdit("")
        self.area_ymin = QLineEdit("")
        self.area_ymax = QLineEdit("")
        region_form.addRow("区域", self.area_region_mode)
        region_form.addRow("X min", self.area_xmin)
        region_form.addRow("X max", self.area_xmax)
        region_form.addRow("Y min", self.area_ymin)
        region_form.addRow("Y max", self.area_ymax)
        self.area_fill_bounds_button = QPushButton("读取范围")
        self.area_fill_bounds_button.clicked.connect(self.fill_area_bounds)
        region_form.addRow(self.area_fill_bounds_button)
        self.area_top_check = QCheckBox("只分析顶面")
        self.area_top_check.setChecked(True)
        self.area_center_check = QCheckBox("高度均值归零")
        self.area_center_check.setChecked(True)
        region_form.addRow(self.area_top_check)
        region_form.addRow(self.area_center_check)
        controls_layout.addWidget(region_box)

        param_box = QGroupBox("3 区域法参数")
        param_form = QFormLayout(param_box)
        self.area_grid_size = QLineEdit("180")
        self.area_acf_threshold = QLineEdit("0.2")
        self.area_angle_step = QLineEdit("1.0")
        self.area_overlap_ratio = QLineEdit("0.10")
        self.area_sxp_p = QLineEdit("0.025")
        self.area_sxp_q = QLineEdit("0.50")
        self.area_core_width = QLineEdit("0.40")
        self.area_volume_p = QLineEdit("0.10")
        self.area_volume_q = QLineEdit("0.80")
        self.area_feature_ratio = QLineEdit("0.05")
        param_form.addRow("网格精度", self.area_grid_size)
        param_form.addRow("ACF阈值", self.area_acf_threshold)
        param_form.addRow("方向步长(°)", self.area_angle_step)
        param_form.addRow("最小重叠比例", self.area_overlap_ratio)
        param_form.addRow("Sxp p", self.area_sxp_p)
        param_form.addRow("Sxp q", self.area_sxp_q)
        param_form.addRow("核心窗口宽度", self.area_core_width)
        param_form.addRow("体积 p", self.area_volume_p)
        param_form.addRow("体积 q", self.area_volume_q)
        param_form.addRow("峰谷阈值比例", self.area_feature_ratio)
        controls_layout.addWidget(param_box)

        actions_box = QGroupBox("4 计算与导出")
        actions_layout = QVBoxLayout(actions_box)
        self.area_preview_button = QPushButton("预览区域")
        self.area_preview_button.clicked.connect(self.preview_area_method_region)
        self.area_calculate_button = QPushButton("计算全部区域参数")
        self.area_calculate_button.clicked.connect(self.calculate_area_method_page)
        self.area_export_button = QPushButton("导出参数明细")
        self.area_export_button.clicked.connect(self.export_area_method_report)
        actions_layout.addWidget(self.area_preview_button)
        actions_layout.addWidget(self.area_calculate_button)
        actions_layout.addWidget(self.area_export_button)
        self.area_result_label = QLabel("Sp: -\nSv: -\nSa: -\nSq: -\nSdr: -\nStd: -")
        self.area_result_label.setWordWrap(True)
        actions_layout.addWidget(self.area_result_label)
        controls_layout.addWidget(actions_box)
        controls_layout.addStretch()

        results = QWidget()
        results_layout = QGridLayout(results)
        self.area_height_view = MplView(None, "高度场与峰谷")
        self.area_material_view = MplView(None, "材料支承率曲线")
        self.area_acf_view = MplView(None, "二维自相关")
        self.area_direction_view = MplView(None, "方向能量谱")
        self.area_parameter_table = QTableWidget(0, 7)
        self.area_parameter_table.setHorizontalHeaderLabels(["类别", "符号", "中文名称", "值", "单位", "有效", "方法/警告"])
        self.area_parameter_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.area_parameter_table.setSelectionBehavior(QTableWidget.SelectRows)
        results_layout.addWidget(self.area_height_view, 0, 0)
        results_layout.addWidget(self.area_material_view, 0, 1)
        results_layout.addWidget(self.area_acf_view, 1, 0)
        results_layout.addWidget(self.area_direction_view, 1, 1)
        results_layout.addWidget(self.area_parameter_table, 2, 0, 1, 2)
        results_layout.setRowStretch(0, 2)
        results_layout.setRowStretch(1, 2)
        results_layout.setRowStretch(2, 3)

        layout.addWidget(controls, stretch=1)
        layout.addWidget(results, stretch=4)
        return page

    def _build_surface_post_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 8, 0)

        data_box = QGroupBox("1 数据输入")
        data_form = QFormLayout(data_box)
        self.post_data_combo = QComboBox()
        self.post_data_combo.currentIndexChanged.connect(self.select_post_dataset)
        data_form.addRow("数据", self.post_data_combo)
        self.post_top_check = QCheckBox("使用顶面")
        self.post_top_check.setChecked(True)
        data_form.addRow(self.post_top_check)
        controls_layout.addWidget(data_box)

        display_box = QGroupBox("2 显示模式")
        display_form = QFormLayout(display_box)
        self.post_mode_combo = QComboBox()
        self.post_mode_combo.addItems(["Surface", "Point cloud", "Wireframe", "Contour"])
        self.post_cmap_combo = QComboBox()
        self.post_cmap_combo.addItems(["turbo", "viridis", "terrain", "plasma", "jet", "cividis", "gray"])
        self.post_contour_check = QCheckBox("显示等高线")
        self.post_contour_check.setChecked(True)
        self.post_axis_check = QCheckBox("显示坐标轴")
        self.post_axis_check.setChecked(True)
        self.post_colorbar_check = QCheckBox("显示高程色标")
        self.post_colorbar_check.setChecked(True)
        display_form.addRow("模式", self.post_mode_combo)
        display_form.addRow("配色", self.post_cmap_combo)
        display_form.addRow(self.post_contour_check)
        display_form.addRow(self.post_axis_check)
        display_form.addRow(self.post_colorbar_check)
        controls_layout.addWidget(display_box)

        style_box = QGroupBox("3 图形参数")
        style_form = QFormLayout(style_box)
        self.post_grid_size = QLineEdit("220")
        self.post_smooth_sigma = QLineEdit("0.8")
        self.post_font_size = QLineEdit("10")
        self.post_elev = QLineEdit("28")
        self.post_azim = QLineEdit("-55")
        self.post_dpi = QLineEdit("300")
        self.post_xmin = QLineEdit("")
        self.post_xmax = QLineEdit("")
        self.post_ymin = QLineEdit("")
        self.post_ymax = QLineEdit("")
        self.post_zmin = QLineEdit("")
        self.post_zmax = QLineEdit("")
        self.post_aspect_x = QLineEdit("")
        self.post_aspect_y = QLineEdit("")
        self.post_aspect_z = QLineEdit("")
        style_form.addRow("网格精度", self.post_grid_size)
        style_form.addRow("曲面平滑σ", self.post_smooth_sigma)
        style_form.addRow("字体大小", self.post_font_size)
        style_form.addRow("仰角", self.post_elev)
        style_form.addRow("方位角", self.post_azim)
        style_form.addRow("导出DPI", self.post_dpi)
        style_form.addRow("X min", self.post_xmin)
        style_form.addRow("X max", self.post_xmax)
        style_form.addRow("Y min", self.post_ymin)
        style_form.addRow("Y max", self.post_ymax)
        style_form.addRow("Z min", self.post_zmin)
        style_form.addRow("Z max", self.post_zmax)
        style_form.addRow("X比例", self.post_aspect_x)
        style_form.addRow("Y比例", self.post_aspect_y)
        style_form.addRow("Z比例", self.post_aspect_z)
        controls_layout.addWidget(style_box)

        export_box = QGroupBox("4 预览与导出")
        export_layout = QVBoxLayout(export_box)
        self.post_preview_button = QPushButton("刷新预览")
        self.post_preview_button.clicked.connect(self.preview_surface_post)
        self.post_png_button = QPushButton("导出高清图")
        self.post_png_button.clicked.connect(self.export_post_figure)
        self.post_txt_button = QPushButton("导出坐标TXT")
        self.post_txt_button.clicked.connect(self.export_post_txt)
        self.post_stl_button = QPushButton("导出STL")
        self.post_stl_button.clicked.connect(self.export_post_stl)
        export_layout.addWidget(self.post_preview_button)
        export_layout.addWidget(self.post_png_button)
        export_layout.addWidget(self.post_txt_button)
        export_layout.addWidget(self.post_stl_button)
        controls_layout.addWidget(export_box)
        controls_layout.addStretch()

        preview = QWidget()
        preview_layout = QVBoxLayout(preview)
        self.post_view = MplView("3d", "粗糙面后处理预览")
        self.post_map_view = MplView(None, "二维高程/等高线")
        self.post_map_colorbar = None
        preview_layout.addWidget(self.post_view, stretch=3)
        preview_layout.addWidget(self.post_map_view, stretch=2)

        layout.addWidget(controls, stretch=1)
        layout.addWidget(preview, stretch=4)
        return page

    def _build_profile_post_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 8, 0)

        data_box = QGroupBox("1 数据输入")
        data_form = QFormLayout(data_box)
        self.profile_data_combo = QComboBox()
        self.profile_data_combo.currentIndexChanged.connect(self.select_profile_dataset)
        data_form.addRow("数据", self.profile_data_combo)
        self.profile_top_check = QCheckBox("使用顶面")
        self.profile_top_check.setChecked(True)
        data_form.addRow(self.profile_top_check)
        controls_layout.addWidget(data_box)

        line_box = QGroupBox("2 剖面参数")
        line_form = QFormLayout(line_box)
        self.profile_direction_combo = QComboBox()
        self.profile_direction_combo.addItems(["U+V", "U", "V"])
        self.profile_grid_size = QLineEdit("220")
        self.profile_offset = QLineEdit("0.0")
        line_form.addRow("方向", self.profile_direction_combo)
        line_form.addRow("网格精度", self.profile_grid_size)
        line_form.addRow("偏移比例", self.profile_offset)
        controls_layout.addWidget(line_box)

        style_box = QGroupBox("3 曲线样式")
        style_form = QFormLayout(style_box)
        self.profile_fill_check = QCheckBox("阴影填充")
        self.profile_fill_check.setChecked(True)
        self.profile_grid_check = QCheckBox("显示网格")
        self.profile_grid_check.setChecked(True)
        self.profile_line_width = QLineEdit("1.6")
        self.profile_color_u = QLineEdit("#d65f45")
        self.profile_color_v = QLineEdit("#4f78a8")
        style_form.addRow(self.profile_fill_check)
        style_form.addRow(self.profile_grid_check)
        style_form.addRow("线宽", self.profile_line_width)
        style_form.addRow("U颜色", self.profile_color_u)
        style_form.addRow("V颜色", self.profile_color_v)
        controls_layout.addWidget(style_box)

        action_box = QGroupBox("4 分析与导出")
        action_layout = QVBoxLayout(action_box)
        self.profile_preview_button = QPushButton("刷新剖面")
        self.profile_preview_button.clicked.connect(self.preview_profile_post)
        self.profile_export_button = QPushButton("导出剖面图/CSV")
        self.profile_export_button.clicked.connect(self.export_profile_post)
        action_layout.addWidget(self.profile_preview_button)
        action_layout.addWidget(self.profile_export_button)
        self.profile_result_label = QLabel("U JRC: -\nV JRC: -\nU Z2: -\nV Z2: -")
        self.profile_result_label.setWordWrap(True)
        action_layout.addWidget(self.profile_result_label)
        controls_layout.addWidget(action_box)
        controls_layout.addStretch()

        preview = QWidget()
        preview_layout = QGridLayout(preview)
        self.profile_curve_view = MplView(None, "二维剖面轮廓")
        self.profile_surface_view = MplView("3d", "三维局部点云")
        self.profile_table = QTableWidget(4, 3)
        self.profile_table.setHorizontalHeaderLabels(["指标", "U", "V"])
        self.profile_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        preview_layout.addWidget(self.profile_curve_view, 0, 0, 1, 2)
        preview_layout.addWidget(self.profile_surface_view, 1, 0)
        preview_layout.addWidget(self.profile_table, 1, 1)

        layout.addWidget(controls, stretch=1)
        layout.addWidget(preview, stretch=4)
        return page

    def _build_random_surface_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 8, 0)

        algo_box = QGroupBox("1 生成算法")
        algo_form = QFormLayout(algo_box)
        self.rand_algo_combo = QComboBox()
        self.rand_algo_combo.addItems(["WM/Fourier", "分形频谱"])
        algo_form.addRow("算法", self.rand_algo_combo)
        controls_layout.addWidget(algo_box)

        geom_box = QGroupBox("2 几何参数")
        geom_form = QFormLayout(geom_box)
        self.rand_lx = QLineEdit("100")
        self.rand_ly = QLineEdit("100")
        self.rand_nx = QLineEdit("120")
        self.rand_ny = QLineEdit("120")
        geom_form.addRow("X长度", self.rand_lx)
        geom_form.addRow("Y长度", self.rand_ly)
        geom_form.addRow("X网格", self.rand_nx)
        geom_form.addRow("Y网格", self.rand_ny)
        controls_layout.addWidget(geom_box)

        target_box = QGroupBox("3 粗糙度目标")
        target_form = QFormLayout(target_box)
        self.rand_amp = QLineEdit("1.0")
        self.rand_target_jrc = QLineEdit("")
        self.rand_fractal_d = QLineEdit("2.25")
        self.rand_lgg = QLineEdit("")
        self.rand_seed = QLineEdit("42")
        target_form.addRow("幅值", self.rand_amp)
        target_form.addRow("目标JRC", self.rand_target_jrc)
        target_form.addRow("分形D", self.rand_fractal_d)
        target_form.addRow("lgG", self.rand_lgg)
        target_form.addRow("随机种子", self.rand_seed)
        controls_layout.addWidget(target_box)

        style_box = QGroupBox("4 显示/导出")
        style_form = QFormLayout(style_box)
        self.rand_cmap_combo = QComboBox()
        self.rand_cmap_combo.addItems(["turbo", "viridis", "terrain", "plasma", "jet", "cividis"])
        style_form.addRow("配色", self.rand_cmap_combo)
        self.rand_generate_button = QPushButton("生成并预览")
        self.rand_generate_button.clicked.connect(self.generate_random_page_surface)
        self.rand_add_button = QPushButton("加入工作台")
        self.rand_add_button.clicked.connect(self.add_random_page_to_workspace)
        self.rand_export_txt_button = QPushButton("导出TXT")
        self.rand_export_txt_button.clicked.connect(self.export_random_page_txt)
        self.rand_export_stl_button = QPushButton("导出STL")
        self.rand_export_stl_button.clicked.connect(self.export_random_page_stl)
        style_form.addRow(self.rand_generate_button)
        style_form.addRow(self.rand_add_button)
        style_form.addRow(self.rand_export_txt_button)
        style_form.addRow(self.rand_export_stl_button)
        controls_layout.addWidget(style_box)

        self.rand_result_label = QLabel("JRC: -\nD: -\nlgG: -")
        self.rand_result_label.setWordWrap(True)
        controls_layout.addWidget(self.rand_result_label)
        controls_layout.addStretch()

        preview = QWidget()
        preview_layout = QGridLayout(preview)
        self.rand_surface_view = MplView("3d", "3D粗糙面")
        self.rand_profile_view = MplView(None, "二维剖面")
        self.rand_map_view = MplView(None, "二维高程")
        self.rand_metric_table = QTableWidget(5, 2)
        self.rand_metric_table.setHorizontalHeaderLabels(["指标", "值"])
        self.rand_metric_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        preview_layout.addWidget(self.rand_surface_view, 0, 0, 1, 2)
        preview_layout.addWidget(self.rand_profile_view, 1, 0)
        preview_layout.addWidget(self.rand_map_view, 1, 1)
        preview_layout.addWidget(self.rand_metric_table, 2, 0, 1, 2)

        layout.addWidget(controls, stretch=1)
        layout.addWidget(preview, stretch=4)
        self.random_page_points: np.ndarray | None = None
        self.random_page_metrics: dict[str, float] | None = None
        return page

    def _build_mechanics_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 8, 0)

        roughness_box = QGroupBox("1 粗糙度与尺寸修正")
        roughness_form = QFormLayout(roughness_box)
        self.mech_jrc = QLineEdit("10")
        self.mech_barton_z2 = QLineEdit("")
        self.mech_barton_z2.setReadOnly(True)
        self.mech_barton_length = QLineEdit("1.0")
        self.mech_length0 = QLineEdit("100")
        self.mech_lengthn = QLineEdit("100")
        self.mech_use_jrc_button = QPushButton("读取当前JRC")
        self.mech_use_jrc_button.clicked.connect(self.load_current_jrc_to_mechanics)
        self.mech_convert_jrc_button = QPushButton("读取点云Z2并换算JRC")
        self.mech_convert_jrc_button.clicked.connect(self.convert_barton_jrc_to_mechanics)
        roughness_form.addRow("JRC0", self.mech_jrc)
        roughness_form.addRow("Z2", self.mech_barton_z2)
        roughness_form.addRow("L", self.mech_barton_length)
        roughness_form.addRow(self.mech_convert_jrc_button)
        roughness_form.addRow("标准长度L0(mm)", self.mech_length0)
        roughness_form.addRow("结构面长度Ln(mm)", self.mech_lengthn)
        roughness_form.addRow(self.mech_use_jrc_button)
        controls_layout.addWidget(roughness_box)

        strength_box = QGroupBox("2 强度与应力")
        strength_form = QFormLayout(strength_box)
        self.mech_jcs = QLineEdit("50")
        self.mech_phi_b = QLineEdit("30")
        self.mech_sigma_n = QLineEdit("1.0")
        self.mech_area = QLineEdit("1.0")
        strength_form.addRow("JCS(MPa)", self.mech_jcs)
        strength_form.addRow("基本摩擦角φb(°)", self.mech_phi_b)
        strength_form.addRow("法向应力σn(MPa)", self.mech_sigma_n)
        strength_form.addRow("面积A", self.mech_area)
        controls_layout.addWidget(strength_box)

        stiffness_box = QGroupBox("3 刚度数据")
        stiffness_form = QFormLayout(stiffness_box)
        self.mech_kn = QLineEdit("")
        self.mech_ks = QLineEdit("")
        self.mech_normal_button = QPushButton("导入Fn-δn CSV")
        self.mech_normal_button.clicked.connect(self.import_normal_curve)
        self.mech_shear_button = QPushButton("导入Fs-δs CSV")
        self.mech_shear_button.clicked.connect(self.import_shear_curve)
        stiffness_form.addRow("手动Kn(MPa/mm)", self.mech_kn)
        stiffness_form.addRow("手动Ks(MPa/mm)", self.mech_ks)
        stiffness_form.addRow(self.mech_normal_button)
        stiffness_form.addRow(self.mech_shear_button)
        controls_layout.addWidget(stiffness_box)

        action_box = QGroupBox("4 计算与导出")
        action_layout = QVBoxLayout(action_box)
        self.mech_calculate_button = QPushButton("计算力学参数")
        self.mech_calculate_button.clicked.connect(self.calculate_mechanics_page)
        self.mech_export_button = QPushButton("导出报告/曲线")
        self.mech_export_button.clicked.connect(self.export_mechanics_report)
        action_layout.addWidget(self.mech_calculate_button)
        action_layout.addWidget(self.mech_export_button)
        self.mech_result_label = QLabel("JRCn: -\nτpeak: -\nKn: -\nKs: -")
        self.mech_result_label.setWordWrap(True)
        action_layout.addWidget(self.mech_result_label)
        controls_layout.addWidget(action_box)
        controls_layout.addStretch()

        preview = QWidget()
        preview_layout = QGridLayout(preview)
        self.mech_strength_view = MplView(None, "剪切强度包络")
        self.mech_shear_view = MplView(None, "剪切/闭合曲线")
        self.mech_table = QTableWidget(10, 2)
        self.mech_table.setHorizontalHeaderLabels(["参数", "值"])
        self.mech_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        preview_layout.addWidget(self.mech_strength_view, 0, 0)
        preview_layout.addWidget(self.mech_shear_view, 0, 1)
        preview_layout.addWidget(self.mech_table, 1, 0, 1, 2)

        layout.addWidget(controls, stretch=1)
        layout.addWidget(preview, stretch=4)
        self.normal_curve: np.ndarray | None = None
        self.shear_curve: np.ndarray | None = None
        self.mech_metrics: dict[str, float] | None = None
        self.mech_strength_curve: np.ndarray | None = None
        self.mech_shear_curve: np.ndarray | None = None
        self.mech_closure_curve: np.ndarray | None = None
        return page

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        layout = QGridLayout(panel)
        layout.setContentsMargins(8, 0, 0, 0)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(8)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 1)

        file_box = QGroupBox("数据管理")
        file_layout = QVBoxLayout(file_box)
        self.import_button = QPushButton("导入XYZ")
        self.import_button.clicked.connect(self.import_xyz)
        file_layout.addWidget(self.import_button)
        self.export_button = QPushButton("导出处理后XYZ")
        self.export_button.clicked.connect(self.export_processed)
        file_layout.addWidget(self.export_button)
        layout.addWidget(file_box, 0, 0)

        transform_box = QGroupBox("几何变换")
        form = QFormLayout(transform_box)
        self.unit_combo = QComboBox()
        self.unit_combo.addItems(["保持单位", "m -> mm", "cm -> mm", "mm -> m"])
        form.addRow("单位换算", self.unit_combo)
        self.align_check = QCheckBox("方向对齐")
        self.level_check = QCheckBox("坐标校平")
        self.mirror_check = QCheckBox("Z轴镜像")
        self.dedup_check = QCheckBox("去重")
        self.dedup_check.setChecked(True)
        form.addRow(self.align_check)
        form.addRow(self.level_check)
        form.addRow(self.mirror_check)
        form.addRow(self.dedup_check)
        layout.addWidget(transform_box, 0, 1)

        top_box = QGroupBox("顶面提取")
        top_layout = QVBoxLayout(top_box)
        self.top_surface_check = QCheckBox("一键处理时只保留顶面")
        self.top_surface_button = QPushButton("立即提取顶面")
        self.top_surface_button.clicked.connect(self.extract_top_current)
        top_layout.addWidget(self.top_surface_check)
        top_layout.addWidget(self.top_surface_button)
        layout.addWidget(top_box, 1, 0)

        crop_box = QGroupBox("区域裁剪")
        crop_form = QFormLayout(crop_box)
        self.crop_xmin = QLineEdit("")
        self.crop_xmax = QLineEdit("")
        self.crop_ymin = QLineEdit("")
        self.crop_ymax = QLineEdit("")
        self.crop_zmin = QLineEdit("")
        self.crop_zmax = QLineEdit("")
        crop_form.addRow("X min", self.crop_xmin)
        crop_form.addRow("X max", self.crop_xmax)
        crop_form.addRow("Y min", self.crop_ymin)
        crop_form.addRow("Y max", self.crop_ymax)
        crop_form.addRow("Z min", self.crop_zmin)
        crop_form.addRow("Z max", self.crop_zmax)
        self.crop_fill_button = QPushButton("读取当前范围")
        self.crop_fill_button.clicked.connect(self.fill_crop_bounds)
        self.crop_button = QPushButton("裁剪当前区域")
        self.crop_button.clicked.connect(self.crop_current_region)
        crop_form.addRow(self.crop_fill_button)
        crop_form.addRow(self.crop_button)
        layout.addWidget(crop_box, 1, 1)

        resize_box = QGroupBox("尺寸拉伸/平滑加密")
        resize_form = QFormLayout(resize_box)
        self.resize_target_x = QLineEdit("")
        self.resize_target_y = QLineEdit("")
        self.resize_grid = QLineEdit("240")
        self.resize_sigma = QLineEdit("1.0")
        self.resize_scale_z = QCheckBox("Z轴随比例缩放")
        self.resize_fill_button = QPushButton("读取当前尺寸")
        self.resize_fill_button.clicked.connect(self.fill_resize_dimensions)
        self.resize_button = QPushButton("拉伸并加密")
        self.resize_button.clicked.connect(self.resize_current_point_cloud)
        resize_form.addRow("目标长X", self.resize_target_x)
        resize_form.addRow("目标宽Y", self.resize_target_y)
        resize_form.addRow("网格数", self.resize_grid)
        resize_form.addRow("平滑σ", self.resize_sigma)
        resize_form.addRow(self.resize_scale_z)
        resize_form.addRow(self.resize_fill_button)
        resize_form.addRow(self.resize_button)
        layout.addWidget(resize_box, 2, 0)

        clean_box = QGroupBox("清洗瘦身")
        clean_layout = QVBoxLayout(clean_box)
        self.denoise_check = QCheckBox("统计去噪")
        self.downsample_check = QCheckBox("体素下采样")
        self.downsample_check.setChecked(True)
        clean_layout.addWidget(self.denoise_check)
        clean_layout.addWidget(self.downsample_check)
        layout.addWidget(clean_box, 2, 1)

        self.apply_button = QPushButton("一键处理")
        self.apply_button.clicked.connect(self.apply_processing)
        layout.addWidget(self.apply_button, 3, 0)

        calc_box = QGroupBox("JRC计算")
        calc_layout = QVBoxLayout(calc_box)
        self.calc_button = QPushButton("计算JRC/粗糙度")
        self.calc_button.clicked.connect(self.calculate_current_metrics)
        calc_layout.addWidget(self.calc_button)
        self.report_button = QPushButton("导出计算报告")
        self.report_button.clicked.connect(self.export_report)
        calc_layout.addWidget(self.report_button)
        self.metric_label = QLabel("JRC: -\nZ2: -\nSq: -")
        self.metric_label.setWordWrap(True)
        calc_layout.addWidget(self.metric_label)
        layout.addWidget(calc_box, 3, 1)

        post_box = QGroupBox("后处理/导出")
        post_layout = QVBoxLayout(post_box)
        self.figure_button = QPushButton("导出论文图PNG")
        self.figure_button.clicked.connect(self.export_publication_figure)
        self.profile_button = QPushButton("导出U/V剖面")
        self.profile_button.clicked.connect(self.export_profiles)
        self.stl_button = QPushButton("导出STL模型")
        self.stl_button.clicked.connect(self.export_stl_current)
        post_layout.addWidget(self.figure_button)
        post_layout.addWidget(self.profile_button)
        post_layout.addWidget(self.stl_button)
        layout.addWidget(post_box, 4, 0)

        random_box = QGroupBox("随机粗糙面")
        random_form = QFormLayout(random_box)
        self.random_lx = QLineEdit("100")
        self.random_ly = QLineEdit("100")
        self.random_grid = QLineEdit("120")
        self.random_amp = QLineEdit("1.0")
        random_form.addRow("X长度", self.random_lx)
        random_form.addRow("Y长度", self.random_ly)
        random_form.addRow("网格数", self.random_grid)
        random_form.addRow("幅值", self.random_amp)
        self.random_button = QPushButton("生成随机面")
        self.random_button.clicked.connect(self.generate_random_current)
        random_form.addRow(self.random_button)
        layout.addWidget(random_box, 4, 1)

        self.delete_button = QPushButton("删除当前数据")
        self.delete_button.setObjectName("Danger")
        self.delete_button.clicked.connect(self.delete_current)
        layout.addWidget(self.delete_button, 5, 0)
        self.clear_button = QPushButton("清空工作台")
        self.clear_button.setObjectName("Danger")
        self.clear_button.clicked.connect(self.clear_workspace)
        layout.addWidget(self.clear_button, 5, 1)
        layout.setRowStretch(6, 1)
        return panel

    def import_xyz(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择点云文件",
            str(Path.cwd()),
            "Point cloud (*.xyz *.txt *.csv);;All files (*.*)",
        )
        for filename in paths:
            path = Path(filename)
            try:
                points = read_xyz(path)
            except Exception as exc:
                QMessageBox.warning(self, "导入失败", f"{path.name}\n{exc}")
                continue
            self.records.append(PointCloudRecord(path.stem, path, points, points.copy()))
            self.last_grasselli_result = None
            self.last_grasselli_points = None
            self.last_jrc_analysis = None
            self.last_jrc_metrics = None
            self.last_area_result = None
            self.last_area_points = None
        self.refresh_table()
        if self.records:
            self.current_index = len(self.records) - 1
            self.table.selectRow(self.current_index)
            self.draw_current()

    def refresh_table(self) -> None:
        self.table.setRowCount(len(self.records))
        for row, record in enumerate(self.records):
            values = [
                str(row + 1),
                record.name,
                str(len(record.raw_points)),
                str(len(record.processed_points)),
                str(record.path),
                "已处理" if len(record.raw_points) != len(record.processed_points) or not np.array_equal(record.raw_points, record.processed_points) else "原始",
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() ^ Qt.ItemIsEditable)
                self.table.setItem(row, col, item)
        self.refresh_jrc_dataset_combo()

    def select_from_table(self) -> None:
        selected = self.table.selectionModel().selectedRows()
        if not selected:
            return
        self.current_index = selected[0].row()
        self.draw_current()

    def current_record(self) -> PointCloudRecord | None:
        if self.current_index is None or self.current_index >= len(self.records):
            return None
        return self.records[self.current_index]

    def refresh_jrc_dataset_combo(self) -> None:
        if not hasattr(self, "jrc_data_combo"):
            return
        self.jrc_data_combo.blockSignals(True)
        self.jrc_data_combo.clear()
        for record in self.records:
            self.jrc_data_combo.addItem(record.name)
        if self.current_index is not None and self.current_index < self.jrc_data_combo.count():
            self.jrc_data_combo.setCurrentIndex(self.current_index)
        self.jrc_data_combo.blockSignals(False)
        self.refresh_grasselli_dataset_combo()

    def refresh_grasselli_dataset_combo(self) -> None:
        if not hasattr(self, "grasselli_data_combo"):
            self.refresh_area_dataset_combo()
            return
        self.grasselli_data_combo.blockSignals(True)
        self.grasselli_data_combo.clear()
        for record in self.records:
            self.grasselli_data_combo.addItem(record.name)
        if self.current_index is not None and self.current_index < self.grasselli_data_combo.count():
            self.grasselli_data_combo.setCurrentIndex(self.current_index)
        self.grasselli_data_combo.blockSignals(False)
        self.refresh_area_dataset_combo()

    def refresh_area_dataset_combo(self) -> None:
        if not hasattr(self, "area_data_combo"):
            self.refresh_post_dataset_combo()
            return
        self.area_data_combo.blockSignals(True)
        self.area_data_combo.clear()
        for record in self.records:
            self.area_data_combo.addItem(record.name)
        if self.current_index is not None and self.current_index < self.area_data_combo.count():
            self.area_data_combo.setCurrentIndex(self.current_index)
        self.area_data_combo.blockSignals(False)
        self.refresh_post_dataset_combo()

    def refresh_post_dataset_combo(self) -> None:
        if not hasattr(self, "post_data_combo"):
            return
        self.post_data_combo.blockSignals(True)
        self.post_data_combo.clear()
        for record in self.records:
            self.post_data_combo.addItem(record.name)
        if self.current_index is not None and self.current_index < self.post_data_combo.count():
            self.post_data_combo.setCurrentIndex(self.current_index)
        self.post_data_combo.blockSignals(False)
        self.refresh_profile_dataset_combo()

    def refresh_profile_dataset_combo(self) -> None:
        if not hasattr(self, "profile_data_combo"):
            return
        self.profile_data_combo.blockSignals(True)
        self.profile_data_combo.clear()
        for record in self.records:
            self.profile_data_combo.addItem(record.name)
        if self.current_index is not None and self.current_index < self.profile_data_combo.count():
            self.profile_data_combo.setCurrentIndex(self.current_index)
        self.profile_data_combo.blockSignals(False)

    def select_jrc_dataset(self, index: int) -> None:
        if 0 <= index < len(self.records):
            self.current_index = index
            self.table.selectRow(index)
            self.draw_current()
            self.preview_jrc_region()

    def select_grasselli_dataset(self, index: int) -> None:
        if 0 <= index < len(self.records):
            self.current_index = index
            self.table.selectRow(index)
            self.draw_current()
            self.preview_grasselli_region()

    def select_area_dataset(self, index: int) -> None:
        if 0 <= index < len(self.records):
            self.current_index = index
            self.table.selectRow(index)
            self.draw_current()
            self.preview_area_method_region()

    def select_post_dataset(self, index: int) -> None:
        if 0 <= index < len(self.records):
            self.current_index = index
            self.table.selectRow(index)
            self.draw_current()
            self.preview_surface_post()

    def select_profile_dataset(self, index: int) -> None:
        if 0 <= index < len(self.records):
            self.current_index = index
            self.table.selectRow(index)
            self.draw_current()
            self.preview_profile_post()

    def _jrc_source_points(self) -> np.ndarray | None:
        record = self.current_record()
        if record is None:
            return None
        points = record.processed_points.copy()
        if self.jrc_region_mode.currentIndex() == 1:
            try:
                points = crop_xy_rect(
                    points,
                    float(self.jrc_xmin.text()),
                    float(self.jrc_xmax.text()),
                    float(self.jrc_ymin.text()),
                    float(self.jrc_ymax.text()),
                )
            except ValueError:
                QMessageBox.warning(self, "参数错误", "矩形区域范围必须是数字。")
                return None
        if self.jrc_top_check.isChecked():
            points = extract_top_surface(points)
        if len(points) < 3:
            QMessageBox.warning(self, "数据不足", "当前区域点数太少，无法计算。")
            return None
        return points

    def fill_jrc_bounds(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条数据。")
            return
        points = record.processed_points
        self.jrc_xmin.setText(f"{points[:, 0].min():.6g}")
        self.jrc_xmax.setText(f"{points[:, 0].max():.6g}")
        self.jrc_ymin.setText(f"{points[:, 1].min():.6g}")
        self.jrc_ymax.setText(f"{points[:, 1].max():.6g}")
        self.jrc_u_coord.setText(f"{np.nanmean(points[:, 0]):.6g}")
        self.jrc_v_coord.setText(f"{np.nanmean(points[:, 1]):.6g}")
        self.jrc_region_mode.setCurrentIndex(1)

    def _jrc_profile_coordinates(self, points: np.ndarray) -> tuple[float, float]:
        try:
            u_coord = float(self.jrc_u_coord.text()) if self.jrc_u_coord.text().strip() else float(np.nanmean(points[:, 0]))
        except ValueError:
            u_coord = float(np.nanmean(points[:, 0]))
        try:
            v_coord = float(self.jrc_v_coord.text()) if self.jrc_v_coord.text().strip() else float(np.nanmean(points[:, 1]))
        except ValueError:
            v_coord = float(np.nanmean(points[:, 1]))
        u_coord = float(np.clip(u_coord, np.nanmin(points[:, 0]), np.nanmax(points[:, 0])))
        v_coord = float(np.clip(v_coord, np.nanmin(points[:, 1]), np.nanmax(points[:, 1])))
        self.jrc_u_coord.setText(f"{u_coord:.6g}")
        self.jrc_v_coord.setText(f"{v_coord:.6g}")
        return u_coord, v_coord

    def _jrc_grid_size(self) -> int:
        try:
            return int(np.clip(float(self.jrc_grid_size.text()), 40, 350))
        except ValueError:
            self.jrc_grid_size.setText("180")
            return 180

    def _jrc_optional_float(self, widget: QLineEdit) -> float | None:
        text = widget.text().strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            widget.setText("")
            return None
        return value if value > 0 else None

    def _jrc_config(self) -> JRCConfig:
        def read_float(widget: QLineEdit, default: float, lo: float, hi: float) -> float:
            try:
                value = float(widget.text())
            except ValueError:
                value = default
            value = float(np.clip(value, lo, hi))
            widget.setText(f"{value:g}")
            return value

        def read_int(widget: QLineEdit, default: int, lo: int, hi: int) -> int:
            try:
                value = int(float(widget.text()))
            except ValueError:
                value = default
            value = int(np.clip(value, lo, hi))
            widget.setText(str(value))
            return value

        local_window = self._jrc_optional_float(self.jrc_local_window)
        return JRCConfig(
            direction_start_deg=read_float(self.jrc_direction_start, 0.0, -360.0, 360.0),
            direction_stop_deg=read_float(self.jrc_direction_stop, 180.0, -360.0, 360.0),
            direction_step_deg=read_float(self.jrc_direction_step, 5.0, 1.0, 45.0),
            profile_count=read_int(self.jrc_profile_count, 15, 3, 101),
            profile_sampling_interval=self._jrc_optional_float(self.jrc_sampling_interval),
            z2_model_id=self.jrc_model_combo.currentText() or "classic_log_z2_model",
            calculate_local_map=self.jrc_local_map_check.isChecked(),
            local_window_size=local_window,
            local_window_step=None if local_window is None else local_window / 2.0,
            calculate_resolution_analysis=self.jrc_resolution_check.isChecked(),
            bootstrap_iterations=500,
        )

    def preview_jrc_region(self) -> None:
        points = self._jrc_source_points()
        if points is None:
            return
        self.last_jrc_points = points
        self._draw_jrc_page(points)
        self.status.setText(f"JRC区域预览：{len(points)} 点。")

    def calculate_jrc_page(self) -> None:
        points = self._jrc_source_points()
        if points is None:
            return
        self.last_jrc_points = points
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            config = self._jrc_config()
            surface = build_jrc_surface_grid(points, target_spacing=config.profile_sampling_interval, target_nx=self._jrc_grid_size())
            self.last_jrc_analysis = compute_accurate_3d_jrc(points, config, surface=surface)
            self.last_jrc_metrics = jrc_analysis_to_compat_metrics(self.last_jrc_analysis)
            centered_z = self.last_jrc_analysis.intermediate_results["surface"].z
            valid = self.last_jrc_analysis.intermediate_results["surface"].valid_mask
            self.last_jrc_metrics["Sq/RMS"] = float(np.sqrt(np.mean(centered_z[valid] ** 2))) if np.any(valid) else float("nan")
            self.last_jrc_metrics["JRC推荐类型"] = self.last_jrc_analysis.recommended_jrc_type
            self.last_jrc_metrics["JRC质量等级"] = self.last_jrc_analysis.quality_level
        except Exception as exc:
            QMessageBox.warning(self, "计算失败", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._draw_jrc_page(points)
        result = self.last_jrc_analysis
        valid_count = sum(r.valid for r in result.directional_results)
        self.jrc_result_label.setText(
            f"推荐类型: {result.recommended_jrc_type}\n"
            f"推荐JRC: {result.recommended_jrc:.3f} "
            f"[{self.last_jrc_metrics['confidence_low']:.3f}, {self.last_jrc_metrics['confidence_high']:.3f}]\n"
            f"主方向: {result.recommended_direction_deg:.1f}°\n"
            f"方向最大JRC: {result.jrc_max:.3f}\n"
            f"方向最小JRC: {result.jrc_min:.3f}\n"
            f"各向异性指数: {result.anisotropy_index:.3f}\n"
            f"有效方向数: {valid_count}/{len(result.directional_results)}\n"
            f"质量等级: {result.quality_level}\n"
            f"旧版兼容JRC综合: {self.last_jrc_metrics['JRC综合']:.3f}\n"
            f"Z2中位综合: {self.last_jrc_metrics['Z2综合']:.6f}"
        )
        self.status.setText(f"方向JRC计算完成：{result.recommended_jrc_type}={result.recommended_jrc:.3f}，方向={result.recommended_direction_deg:.1f}°，质量={result.quality_level}")

    def export_jrc_page_report(self) -> None:
        if self.last_jrc_metrics is None:
            self.calculate_jrc_page()
            if self.last_jrc_metrics is None:
                return
        record = self.current_record()
        name = record.name if record else "jrc_result"
        default = Path.cwd() / "results" / f"{name}_jrc_full_report.csv"
        filename, _ = QFileDialog.getSaveFileName(self, "导出JRC报告", str(default), "CSV (*.csv);;Text (*.txt)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".csv":
            pd.DataFrame(self.last_jrc_metrics.items(), columns=["metric", "value"]).to_csv(out_path, index=False, encoding="utf-8-sig")
        else:
            lines = [f"JRC full report: {name}", f"time: {datetime.now():%Y-%m-%d %H:%M:%S}", ""]
            for key, value in self.last_jrc_metrics.items():
                try:
                    number = float(value)
                    lines.append(f"{key}: {number:.8g}" if np.isfinite(number) else f"{key}: nan")
                except (TypeError, ValueError):
                    lines.append(f"{key}: {value}")
            out_path.write_text("\n".join(lines), encoding="utf-8")
        if self.last_jrc_analysis is not None:
            result = self.last_jrc_analysis
            summary = {
                "recommended_jrc_type": result.recommended_jrc_type,
                "recommended_jrc": result.recommended_jrc,
                "recommended_direction_deg": result.recommended_direction_deg,
                "jrc_max": result.jrc_max,
                "jrc_min": result.jrc_min,
                "jrc_median": result.jrc_median,
                "anisotropy_index": result.anisotropy_index,
                "quality_level": result.quality_level,
                "valid_direction_count": sum(r.valid for r in result.directional_results),
                "dx": result.metadata.get("dx"),
                "dy": result.metadata.get("dy"),
                "nx": result.metadata.get("nx"),
                "ny": result.metadata.get("ny"),
                "valid_area_ratio": result.metadata.get("valid_area_ratio"),
                "profile_sampling_interval": result.metadata.get("profile_sampling_interval"),
                "direction_step_deg": result.metadata.get("direction_step_deg"),
                "jrc_model_id": result.metadata.get("jrc_model_id"),
                "software_version": result.metadata.get("software_version"),
                "calculation_time": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            }
            pd.DataFrame(summary.items(), columns=["metric", "value"]).to_csv(out_path.with_name(out_path.stem + "_jrc_summary.csv"), index=False, encoding="utf-8-sig")
            directional_rows = directional_results_table(result)
            pd.DataFrame(directional_rows).to_csv(out_path.with_name(out_path.stem + "_jrc_directional.csv"), index=False, encoding="utf-8-sig")
            pd.DataFrame(profile_results_table(result)).to_csv(out_path.with_name(out_path.stem + "_jrc_profiles.csv"), index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "direction_deg": row["direction_deg"],
                        "A0": row["A0"],
                        "theta_max_raw": row["theta_max_raw"],
                        "theta_max_robust": row["theta_max_robust"],
                        "theta_max_fit": row["theta_max_fit"],
                        "C": row["C"],
                        "grasselli_index": row["grasselli_index"],
                        "facing_area_ratio": row["facing_area_ratio"],
                        "weighted_apparent_dip_global": row["weighted_apparent_dip_global"],
                        "quality_level": row["quality_level"],
                        "warnings": row["warnings"],
                    }
                    for row in directional_rows
                ]
            ).to_csv(out_path.with_name(out_path.stem + "_grasselli_directional.csv"), index=False, encoding="utf-8-sig")
            if result.local_result is not None:
                local = result.local_result
                xx, yy = np.meshgrid(local.local_x, local.local_y)
                pd.DataFrame(
                    {
                        "x": xx.ravel(),
                        "y": yy.ravel(),
                        "local_jrc": local.local_jrc_map.ravel(),
                        "valid": local.local_valid_mask.ravel(),
                    }
                ).to_csv(out_path.with_name(out_path.stem + "_local_jrc_map.csv"), index=False, encoding="utf-8-sig")
            if result.resolution_result is not None:
                res = result.resolution_result
                pd.DataFrame(
                    {
                        "spacing_multiplier": res.spacing_multipliers,
                        "sampling_interval": res.sampling_intervals,
                        "recommended_jrc": res.recommended_jrc,
                        "z2_median": res.z2_median,
                        "grasselli_index": res.grasselli_index,
                        "theta_max_fit": res.theta_max_fit,
                        "C": res.C,
                        "relative_change": res.relative_changes,
                    }
                ).to_csv(out_path.with_name(out_path.stem + "_resolution_analysis.csv"), index=False, encoding="utf-8-sig")
            out_path.with_name(out_path.stem + "_jrc_warnings.txt").write_text("\n".join(result.warnings), encoding="utf-8")
        if self.last_jrc_points is not None:
            np.savetxt(out_path.with_name(out_path.stem + "_points.xyz"), self.last_jrc_points, fmt="%.8f %.8f %.8f")
            try:
                grid_size = self._jrc_grid_size()
                u_coord, v_coord = self._jrc_profile_coordinates(self.last_jrc_points)
                u_d, u_h, _, _ = coordinate_profile_from_points(self.last_jrc_points, "U", v_coord, samples=grid_size)
                v_d, v_h, _, _ = coordinate_profile_from_points(self.last_jrc_points, "V", u_coord, samples=grid_size)
                n = min(len(u_d), len(v_d))
                pd.DataFrame(
                    {
                        "u_distance": u_d[:n],
                        "u_height": u_h[:n],
                        "v_distance": v_d[:n],
                        "v_height": v_h[:n],
                    }
                ).to_csv(out_path.with_name(out_path.stem + "_uv_profiles.csv"), index=False, encoding="utf-8-sig")
            except Exception:
                pass
        self.status.setText(f"JRC报告已导出：{out_path}")

    def _draw_jrc_page(self, points: np.ndarray) -> None:
        step = max(1, len(points) // 30000)
        sample = points[::step]
        x, y, z = sample[:, 0], sample[:, 1], sample[:, 2]

        self.jrc_view_raw.ax.clear()
        self.jrc_view_raw.ax.scatter(x, y, z, c=z, cmap="copper", s=1)
        self.jrc_view_raw.ax.set_title("原始/区域点云")
        self.jrc_view_raw.ax.set_xlabel("X")
        self.jrc_view_raw.ax.set_ylabel("Y")
        self.jrc_view_raw.ax.set_zlabel("Z")
        self.jrc_view_raw.draw_idle()

        if self.last_jrc_analysis is not None:
            jrc_surface = self.last_jrc_analysis.intermediate_results["surface"]
            grid_x, grid_y = np.meshgrid(jrc_surface.x, jrc_surface.y)
            surface_z = jrc_surface.z
        else:
            grid_size = self._jrc_grid_size()
            grid_x, grid_y, grid_z = grid_surface(points, grid_size=grid_size)
            grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
            surface_z = plane_level(grid_points).reshape(grid_z.shape[0], grid_z.shape[1], 3)[:, :, 2]

        self.jrc_view_surface.ax.clear()
        self.jrc_view_surface.ax.plot_surface(grid_x, grid_y, surface_z, cmap="turbo", linewidth=0, antialiased=True)
        self.jrc_view_surface.ax.set_title("粗糙面")
        self.jrc_view_surface.ax.set_xlabel("U")
        self.jrc_view_surface.ax.set_ylabel("V")
        self.jrc_view_surface.ax.set_zlabel("Z")
        self.jrc_view_surface.draw_idle()

        self.jrc_view_region.ax.clear()
        self.jrc_view_region.ax.scatter(x, y, c=z, cmap="copper", s=1)
        self.jrc_view_region.ax.set_title("区域俯视")
        self.jrc_view_region.ax.set_xlabel("U")
        self.jrc_view_region.ax.set_ylabel("V")
        self.jrc_view_region.ax.set_aspect("equal", adjustable="box")
        self.jrc_view_region.draw_idle()

        self.jrc_view_profile.ax.clear()
        if self.last_jrc_analysis is not None:
            dirs = np.array([r.direction_deg for r in self.last_jrc_analysis.directional_results], dtype=float)
            jrcs = np.array([r.geometry_equivalent_jrc for r in self.last_jrc_analysis.directional_results], dtype=float)
            lows = np.array([r.confidence_low for r in self.last_jrc_analysis.directional_results], dtype=float)
            highs = np.array([r.confidence_high for r in self.last_jrc_analysis.directional_results], dtype=float)
            self.jrc_view_profile.ax.plot(dirs, jrcs, color="#7a4f25", marker="o", markersize=3, linewidth=1.2, label="geometry equivalent JRC")
            finite_ci = np.isfinite(lows) & np.isfinite(highs)
            if np.any(finite_ci):
                self.jrc_view_profile.ax.fill_between(dirs[finite_ci], lows[finite_ci], highs[finite_ci], color="#c08a45", alpha=0.22, label="95% CI")
            self.jrc_view_profile.ax.axvline(self.last_jrc_analysis.recommended_direction_deg, color="#d32f2f", linestyle="--", linewidth=1.1, label="recommended direction")
            self.jrc_view_profile.ax.set_title("Directional JRC curve")
            self.jrc_view_profile.ax.set_xlabel("Shear direction (deg)")
            self.jrc_view_profile.ax.set_ylabel("JRC")
            self.jrc_view_profile.ax.legend(fontsize=8)
            self.jrc_view_profile.ax.grid(True, alpha=0.25)
            self.jrc_view_profile.draw_idle()
            return
        grid_size = self._jrc_grid_size()
        u_coord, v_coord = self._jrc_profile_coordinates(points)
        distance_u, height_u, actual_v, _ = coordinate_profile_from_points(points, "U", v_coord, samples=grid_size)
        distance_v, height_v, actual_u, _ = coordinate_profile_from_points(points, "V", u_coord, samples=grid_size)
        self.jrc_view_region.ax.axhline(actual_v, color="#d65f45", linewidth=1.2, label=f"U @ V={actual_v:.4g}")
        self.jrc_view_region.ax.axvline(actual_u, color="#4f78a8", linewidth=1.2, label=f"V @ U={actual_u:.4g}")
        self.jrc_view_region.ax.legend(loc="best", fontsize=8)
        self.jrc_view_region.draw_idle()
        self.jrc_view_profile.ax.plot(distance_u, height_u, label=f"U profile (V={actual_v:.4g})", linewidth=1.2)
        self.jrc_view_profile.ax.plot(distance_v, height_v, label=f"V profile (U={actual_u:.4g})", linewidth=1.2)
        self.jrc_view_profile.ax.set_title("坐标剖面二维粗糙面")
        self.jrc_view_profile.ax.set_xlabel("Distance")
        self.jrc_view_profile.ax.set_ylabel("Z")
        self.jrc_view_profile.ax.grid(True, alpha=0.25)
        self.jrc_view_profile.ax.legend()
        self.jrc_view_profile.draw_idle()

    def _area_source_points(self) -> np.ndarray | None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条点云数据。")
            return None
        points = record.processed_points.copy()
        if self.area_top_check.isChecked():
            points = extract_top_surface(points)
        if self.area_region_mode.currentIndex() == 1:
            try:
                xmin = float(self.area_xmin.text())
                xmax = float(self.area_xmax.text())
                ymin = float(self.area_ymin.text())
                ymax = float(self.area_ymax.text())
            except ValueError:
                QMessageBox.warning(self, "参数错误", "矩形区域范围必须是数字。")
                return None
            points = crop_xy_rect(points, xmin, xmax, ymin, ymax)
        if len(points) < 6:
            QMessageBox.warning(self, "数据不足", "区域法计算至少需要足够的有效点构建规则高度场。")
            return None
        return points

    def fill_area_bounds(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条点云数据。")
            return
        points = record.processed_points
        self.area_xmin.setText(f"{points[:, 0].min():.6g}")
        self.area_xmax.setText(f"{points[:, 0].max():.6g}")
        self.area_ymin.setText(f"{points[:, 1].min():.6g}")
        self.area_ymax.setText(f"{points[:, 1].max():.6g}")

    def _area_grid_size(self) -> int:
        try:
            return int(np.clip(float(self.area_grid_size.text()), 40, 420))
        except ValueError:
            self.area_grid_size.setText("180")
            return 180

    def _area_float(self, widget: QLineEdit, default: float, lo: float | None = None, hi: float | None = None) -> float:
        try:
            value = float(widget.text())
        except ValueError:
            value = default
            widget.setText(f"{default:g}")
        if lo is not None or hi is not None:
            value = float(np.clip(value, -np.inf if lo is None else lo, np.inf if hi is None else hi))
            widget.setText(f"{value:g}")
        return value

    def _area_config(self) -> SurfaceMetricConfig:
        angle_step = self._area_float(self.area_angle_step, 1.0, 0.5, 15.0)
        return SurfaceMetricConfig(
            center_height=self.area_center_check.isChecked(),
            autocorrelation_threshold=self._area_float(self.area_acf_threshold, 0.2, 0.01, 0.95),
            autocorrelation_angle_step=angle_step,
            min_overlap_ratio=self._area_float(self.area_overlap_ratio, 0.10, 0.01, 0.90),
            sxp_p=self._area_float(self.area_sxp_p, 0.025, 0.0, 0.95),
            sxp_q=self._area_float(self.area_sxp_q, 0.50, 0.01, 1.0),
            core_window_width=self._area_float(self.area_core_width, 0.40, 0.05, 0.95),
            volume_p=self._area_float(self.area_volume_p, 0.10, 0.001, 0.95),
            volume_q=self._area_float(self.area_volume_q, 0.80, 0.01, 0.999),
            direction_angle_step=angle_step,
            feature_threshold_ratio=self._area_float(self.area_feature_ratio, 0.05, 0.001, 0.50),
        )

    def _area_parameter_rows(self, result: SurfaceParameterSet) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        groups = [
            ("高度参数", result.height),
            ("空间参数", result.spatial),
            ("混合参数", result.hybrid),
            ("功能参数", result.functional),
            ("体积参数", result.volume),
            ("方向参数", result.direction),
            ("特征峰谷参数", result.feature),
        ]
        for category, group in groups:
            for symbol, item in group.items():
                value = f"{item.value:.8g}" if np.isfinite(item.value) else "nan"
                warnings = "; ".join(w for w in item.warnings if w)
                rows.append(
                    {
                        "category": category,
                        "symbol": symbol,
                        "name": item.name_cn,
                        "value": value,
                        "unit": item.unit,
                        "valid": "是" if item.valid else "否",
                        "method_warning": item.method + (f" | {warnings}" if warnings else ""),
                    }
                )
        return rows

    def _populate_area_parameter_table(self, result: SurfaceParameterSet) -> None:
        rows = self._area_parameter_rows(result)
        self.area_parameter_table.setRowCount(len(rows))
        columns = ["category", "symbol", "name", "value", "unit", "valid", "method_warning"]
        for row, data in enumerate(rows):
            for col, key in enumerate(columns):
                item = QTableWidgetItem(data[key])
                item.setFlags(item.flags() ^ Qt.ItemIsEditable)
                self.area_parameter_table.setItem(row, col, item)

    def _draw_area_method_page(self, result: SurfaceParameterSet | None = None, surface: SurfaceGrid | None = None) -> None:
        if result is not None:
            z = result.intermediate_results["centered_z"]
            mask = result.intermediate_results["valid_mask"]
            if surface is None:
                rows, cols = z.shape
                surface = SurfaceGrid(z, np.arange(cols), np.arange(rows), mask, 1.0, 1.0)
        elif surface is not None:
            z = surface.z
            mask = surface.valid_mask
        else:
            return

        extent = [float(surface.x[0]), float(surface.x[-1]), float(surface.y[0]), float(surface.y[-1])]
        self.area_height_view.ax.clear()
        self.area_height_view.ax.imshow(np.where(mask, z, np.nan), extent=extent, origin="lower", aspect="auto", cmap="viridis")
        if result is not None:
            peaks = result.intermediate_results.get("peak_coordinates")
            valleys = result.intermediate_results.get("valley_coordinates")
            if isinstance(peaks, np.ndarray) and peaks.size:
                self.area_height_view.ax.scatter(peaks[:, 0], peaks[:, 1], c="#d32f2f", s=18, marker="^", label="peaks")
            if isinstance(valleys, np.ndarray) and valleys.size:
                self.area_height_view.ax.scatter(valleys[:, 0], valleys[:, 1], c="#1565c0", s=18, marker="v", label="valleys")
            if (isinstance(peaks, np.ndarray) and peaks.size) or (isinstance(valleys, np.ndarray) and valleys.size):
                self.area_height_view.ax.legend(loc="upper right", fontsize=8)
        self.area_height_view.ax.set_title("Height field / peaks and valleys")
        self.area_height_view.ax.set_xlabel("X")
        self.area_height_view.ax.set_ylabel("Y")
        self.area_height_view.draw_idle()

        self.area_material_view.ax.clear()
        if result is not None:
            mr = result.intermediate_results.get("material_ratio")
            mh = result.intermediate_results.get("material_height")
            if isinstance(mr, np.ndarray) and isinstance(mh, np.ndarray) and mr.size:
                self.area_material_view.ax.plot(mr * 100.0, mh, color="#222222", lw=1.4, label="Abbott-Firestone")
            core = result.intermediate_results.get("core_fit", {})
            if isinstance(core, dict) and isinstance(core.get("core_line_r"), np.ndarray):
                self.area_material_view.ax.plot(core["core_line_r"] * 100.0, core["core_line_h"], color="#c08a45", lw=1.2, label="core line")
                for key, color in (("Smr1", "#d32f2f"), ("Smr2", "#1565c0")):
                    value = core.get(key)
                    if value is not None and np.isfinite(value):
                        self.area_material_view.ax.axvline(value * 100.0, color=color, ls="--", lw=1.0)
                self.area_material_view.ax.legend(loc="best", fontsize=8)
        self.area_material_view.ax.set_title("Material ratio curve")
        self.area_material_view.ax.set_xlabel("Material ratio (%)")
        self.area_material_view.ax.set_ylabel("Height")
        self.area_material_view.draw_idle()

        self.area_acf_view.ax.clear()
        if result is not None:
            acf = result.intermediate_results.get("autocorrelation")
            x_lags = result.intermediate_results.get("autocorrelation_x_lags")
            y_lags = result.intermediate_results.get("autocorrelation_y_lags")
            if isinstance(acf, np.ndarray) and isinstance(x_lags, np.ndarray) and isinstance(y_lags, np.ndarray):
                acf_extent = [float(x_lags[0]), float(x_lags[-1]), float(y_lags[0]), float(y_lags[-1])]
                self.area_acf_view.ax.imshow(acf, extent=acf_extent, origin="lower", aspect="auto", cmap="coolwarm", vmin=-1.0, vmax=1.0)
                try:
                    xx, yy = np.meshgrid(x_lags, y_lags)
                    self.area_acf_view.ax.contour(xx, yy, acf, levels=[self._area_float(self.area_acf_threshold, 0.2, 0.01, 0.95)], colors="black", linewidths=0.8)
                except Exception:
                    pass
        self.area_acf_view.ax.set_title("2D autocorrelation")
        self.area_acf_view.ax.set_xlabel("X lag")
        self.area_acf_view.ax.set_ylabel("Y lag")
        self.area_acf_view.draw_idle()

        self.area_direction_view.ax.clear()
        if result is not None:
            angles = result.intermediate_results.get("direction_angles")
            energy = result.intermediate_results.get("direction_energy")
            if isinstance(angles, np.ndarray) and isinstance(energy, np.ndarray) and angles.size:
                self.area_direction_view.ax.plot(angles, energy, color="#7a4f25", lw=1.4)
                std = result.direction.get("Std")
                if std is not None and np.isfinite(std.value):
                    self.area_direction_view.ax.axvline(std.value, color="#d32f2f", ls="--", lw=1.0, label=f"Std={std.value:.1f}°")
                    self.area_direction_view.ax.legend(loc="best", fontsize=8)
        self.area_direction_view.ax.set_title("Directional energy spectrum")
        self.area_direction_view.ax.set_xlabel("Surface texture direction (deg)")
        self.area_direction_view.ax.set_ylabel("Energy")
        self.area_direction_view.draw_idle()

    def preview_area_method_region(self) -> None:
        points = self._area_source_points()
        if points is None:
            return
        self.last_area_points = points
        try:
            surface, _, _ = _surface_grid_from_points(points, grid_size=self._area_grid_size(), level_grid=True)
            if self.area_center_check.isChecked():
                surface = _prepared_surface(surface, center_height=True)
        except Exception as exc:
            QMessageBox.warning(self, "预览失败", str(exc))
            return
        self._draw_area_method_page(surface=surface)
        self.status.setText(f"区域法预览完成：{len(points)} 点。")

    def calculate_area_method_page(self) -> None:
        points = self._area_source_points()
        if points is None:
            return
        self.last_area_points = points
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            surface, _, _ = _surface_grid_from_points(points, grid_size=self._area_grid_size(), level_grid=True)
            result = compute_surface_parameters(surface, self._area_config())
        except Exception as exc:
            QMessageBox.warning(self, "区域法计算失败", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.last_area_result = result
        self._populate_area_parameter_table(result)
        self._draw_area_method_page(result=result, surface=surface)
        self.area_result_label.setText(
            f"Sp: {result.height['Sp'].value:.6g}\n"
            f"Sv: {result.height['Sv'].value:.6g}\n"
            f"Sa: {result.height['Sa'].value:.6g}\n"
            f"Sq: {result.height['Sq'].value:.6g}\n"
            f"Sz: {result.height['Sz'].value:.6g}\n"
            f"Sdr(%): {result.hybrid['Sdr'].value:.6g}\n"
            f"Sal: {result.spatial['Sal'].value:.6g}\n"
            f"Str: {result.spatial['Str'].value:.6g}\n"
            f"Std(°): {result.direction['Std'].value:.3f}\n"
            f"峰/谷: {len(result.intermediate_results.get('peaks', []))}/{len(result.intermediate_results.get('valleys', []))}"
        )
        warning_count = len(result.intermediate_results.get("warnings", []))
        total_count = sum(len(group) for group in (result.height, result.spatial, result.hybrid, result.functional, result.volume, result.direction, result.feature))
        self.status.setText(f"区域法参数计算完成：共 {total_count} 项，警告 {warning_count} 条。")

    def export_area_method_report(self) -> None:
        if self.last_area_result is None:
            self.calculate_area_method_page()
            if self.last_area_result is None:
                return
        record = self.current_record()
        name = record.name if record else "surface"
        default = Path.cwd() / "results" / f"{name}_area_surface_parameters.csv"
        filename, _ = QFileDialog.getSaveFileName(self, "导出区域法参数", str(default), "CSV (*.csv);;Text (*.txt)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rows = self._area_parameter_rows(self.last_area_result)
        if out_path.suffix.lower() == ".csv":
            pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
        else:
            lines = [f"Area surface parameters: {name}", f"time: {datetime.now():%Y-%m-%d %H:%M:%S}", ""]
            for row in rows:
                lines.append(f"{row['category']} | {row['symbol']} | {row['name']} = {row['value']} {row['unit']} | valid={row['valid']} | {row['method_warning']}")
            warnings = self.last_area_result.intermediate_results.get("warnings", [])
            if warnings:
                lines.extend(["", "Warnings:"])
                lines.extend(f"- {warning}" for warning in warnings if warning)
            out_path.write_text("\n".join(lines), encoding="utf-8")
        self.status.setText(f"区域法参数明细已导出：{out_path}")

    def _grasselli_source_points(self) -> np.ndarray | None:
        record = self.current_record()
        if record is None:
            return None
        points = record.processed_points.copy()
        if self.grasselli_region_mode.currentIndex() == 1:
            try:
                points = crop_xy_rect(
                    points,
                    float(self.grasselli_xmin.text()),
                    float(self.grasselli_xmax.text()),
                    float(self.grasselli_ymin.text()),
                    float(self.grasselli_ymax.text()),
                )
            except ValueError:
                QMessageBox.warning(self, "参数错误", "矩形区域范围必须是数字。")
                return None
        if self.grasselli_top_check.isChecked():
            points = extract_top_surface(points)
        if len(points) < 3:
            QMessageBox.warning(self, "数据不足", "当前区域点数太少，无法进行 Grasselli 分析。")
            return None
        return points

    def fill_grasselli_bounds(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条数据。")
            return
        points = record.processed_points
        self.grasselli_xmin.setText(f"{points[:, 0].min():.6g}")
        self.grasselli_xmax.setText(f"{points[:, 0].max():.6g}")
        self.grasselli_ymin.setText(f"{points[:, 1].min():.6g}")
        self.grasselli_ymax.setText(f"{points[:, 1].max():.6g}")
        self.grasselli_region_mode.setCurrentIndex(1)

    def _grasselli_grid_size(self) -> int:
        try:
            return int(np.clip(float(self.grasselli_grid_size.text()), 30, 420))
        except ValueError:
            self.grasselli_grid_size.setText("180")
            return 180

    def _grasselli_grid_spacing(self) -> float | None:
        text = self.grasselli_grid_spacing.text().strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            QMessageBox.warning(self, "参数错误", "网格间距必须是数字，或留空使用网格精度。")
            return None
        return value if value > 0 else None

    def _grasselli_bin_width(self) -> float:
        try:
            return float(np.clip(float(self.grasselli_bin_width.text()), 0.1, 10.0))
        except ValueError:
            self.grasselli_bin_width.setText("1.0")
            return 1.0

    def _grasselli_directional_config(self) -> JRCConfig:
        try:
            direction = float(self.grasselli_direction.text())
        except ValueError:
            direction = 0.0
            self.grasselli_direction.setText("0")
        try:
            step = float(self.grasselli_direction_step.text())
        except ValueError:
            step = 5.0
            self.grasselli_direction_step.setText("5")
        try:
            quantile = float(self.grasselli_theta_quantile.text())
        except ValueError:
            quantile = 0.995
            self.grasselli_theta_quantile.setText("0.995")
        quantile = float(np.clip(quantile, 0.90, 1.0))
        self.grasselli_theta_quantile.setText(f"{quantile:g}")
        if self.grasselli_scan_all_check.isChecked():
            return JRCConfig(
                direction_start_deg=0.0,
                direction_stop_deg=180.0,
                direction_step_deg=float(np.clip(step, 1.0, 45.0)),
                grasselli_angle_step_deg=self._grasselli_bin_width(),
                theta_max_quantile=quantile,
                calculate_local_map=False,
                calculate_resolution_analysis=False,
                bootstrap_iterations=50,
            )
        return JRCConfig(
            direction_start_deg=direction,
            direction_stop_deg=direction + 1.0,
            direction_step_deg=1.0,
            grasselli_angle_step_deg=self._grasselli_bin_width(),
            theta_max_quantile=quantile,
            calculate_local_map=False,
            calculate_resolution_analysis=False,
            bootstrap_iterations=50,
        )

    def preview_grasselli_region(self) -> None:
        points = self._grasselli_source_points()
        if points is None:
            return
        self.last_grasselli_points = points
        self.grasselli_region_view.ax.clear()
        step = max(1, len(points) // 40000)
        sample = points[::step]
        self.grasselli_region_view.ax.scatter(sample[:, 0], sample[:, 1], c=sample[:, 2], cmap="copper", s=1)
        self.grasselli_region_view.ax.set_title("Grasselli分析区域")
        self.grasselli_region_view.ax.set_xlabel("X")
        self.grasselli_region_view.ax.set_ylabel("Y")
        self.grasselli_region_view.ax.set_aspect("equal", adjustable="box")
        self.grasselli_region_view.draw_idle()
        self.status.setText(f"Grasselli区域预览：{len(points)} 点。")

    def _draw_directional_grasselli_result(self, result, all_results, points: np.ndarray | None = None) -> None:
        self.grasselli_relation_view.ax.clear()
        self.grasselli_relation_view.ax.plot(result.theta_thresholds, result.observed_area_ratio, "o", markersize=3, label="observed")
        if np.any(np.isfinite(result.fitted_area_ratio)):
            self.grasselli_relation_view.ax.plot(result.theta_thresholds, result.fitted_area_ratio, "-", linewidth=1.4, label="fit")
        self.grasselli_relation_view.ax.set_title(f"Directional Grasselli Atheta, shear={result.direction_deg:.1f} deg")
        self.grasselli_relation_view.ax.set_xlabel("apparent dip threshold alpha (deg)")
        self.grasselli_relation_view.ax.set_ylabel("facing projected area ratio")
        self.grasselli_relation_view.ax.grid(True, alpha=0.25)
        self.grasselli_relation_view.ax.legend(fontsize=8)
        self.grasselli_relation_view.draw_idle()

        self.grasselli_region_view.ax.clear()
        if points is not None and len(points):
            step = max(1, len(points) // 40000)
            sample = points[::step]
            self.grasselli_region_view.ax.scatter(sample[:, 0], sample[:, 1], c=sample[:, 2], cmap="copper", s=1)
            theta = np.deg2rad(result.direction_deg)
            cx, cy = float(np.mean(sample[:, 0])), float(np.mean(sample[:, 1]))
            length = max(float(np.ptp(sample[:, 0])), float(np.ptp(sample[:, 1]))) * 0.35
            self.grasselli_region_view.ax.arrow(cx, cy, length * np.cos(theta), length * np.sin(theta), color="#d32f2f", head_width=max(length * 0.08, 1e-9))
        self.grasselli_region_view.ax.set_title("analysis region and shear direction")
        self.grasselli_region_view.ax.set_aspect("equal", adjustable="box")
        self.grasselli_region_view.draw_idle()

        self.grasselli_dip_view.ax.clear()
        directions = np.array([r.direction_deg for r in all_results], dtype=float)
        indices = np.array([r.grasselli_index for r in all_results], dtype=float)
        self.grasselli_dip_view.ax.plot(directions, indices, marker="o", markersize=3, linewidth=1.1)
        self.grasselli_dip_view.ax.axvline(result.direction_deg, color="#d32f2f", linestyle="--", linewidth=1.0)
        self.grasselli_dip_view.ax.set_title("Grasselli index by direction")
        self.grasselli_dip_view.ax.set_xlabel("shear direction (deg)")
        self.grasselli_dip_view.ax.set_ylabel("Grasselli index")
        self.grasselli_dip_view.ax.grid(True, alpha=0.25)
        self.grasselli_dip_view.draw_idle()

        rows = [
            ("direction_deg", result.direction_deg),
            ("A0", result.A0),
            ("theta_max_raw", result.theta_max_raw),
            ("theta_max_robust", result.theta_max_robust),
            ("theta_max_fit", result.theta_max_fit),
            ("C", result.C),
            ("Grasselli_index", result.grasselli_index),
            ("Grasselli_index_with_A0", result.grasselli_index_with_a0),
            ("facing_area_ratio", result.facing_area_ratio),
            ("weighted_dip_global", result.weighted_apparent_dip_global),
            ("weighted_dip_facing", result.weighted_apparent_dip_facing),
            ("R2", result.fit_r2),
            ("RMSE", result.fit_rmse),
        ]
        self.grasselli_table.setRowCount(len(rows))
        for row, (key, value) in enumerate(rows):
            self.grasselli_table.setItem(row, 0, QTableWidgetItem(str(key)))
            self.grasselli_table.setItem(row, 1, QTableWidgetItem(f"{value:.6g}" if np.isfinite(value) else "nan"))

    def calculate_grasselli_page(self) -> None:
        points = self._grasselli_source_points()
        if points is None:
            return
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            config = self._grasselli_directional_config()
            surface = build_jrc_surface_grid(points, target_spacing=self._grasselli_grid_spacing(), target_nx=self._grasselli_grid_size())
            facets = triangulate_surface(surface)
            directions = np.arange(config.direction_start_deg, config.direction_stop_deg, config.direction_step_deg)
            results = [calculate_directional_grasselli(facets, float(direction), config) for direction in directions]
            self.last_directional_grasselli = results
            valid_results = [r for r in results if r.valid and np.isfinite(r.grasselli_index)]
            best = max(valid_results, key=lambda r: r.grasselli_index) if valid_results else results[0]
            self.last_grasselli_result = None
            self.last_grasselli_points = points
        except Exception as exc:
            QMessageBox.warning(self, "计算失败", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()

        self._draw_directional_grasselli_result(best, self.last_directional_grasselli, points)
        self.grasselli_result_label.setText(
            f"direction: {best.direction_deg:.1f}°\n"
            f"A0: {best.A0:.4f}\n"
            f"theta_raw: {best.theta_max_raw:.4f}°\n"
            f"theta_robust: {best.theta_max_robust:.4f}°\n"
            f"theta_fit: {best.theta_max_fit:.4f}°\n"
            f"C: {best.C:.4f}\n"
            f"Grasselli_index: {best.grasselli_index:.4f}\n"
            f"A0_index: {best.grasselli_index_with_a0:.4f}\n"
            f"facing area: {best.facing_area_ratio:.4f}\n"
            f"R2: {best.fit_r2:.5f}\n"
            f"RMSE: {best.fit_rmse:.5f}\n"
            f"valid: {best.valid}"
        )
        self.status.setText(f"定向Grasselli完成：direction={best.direction_deg:.1f}°, theta_max={best.theta_max_fit:.3f}°, C={best.C:.3f}。")

    def _draw_grasselli_result(self, result: GrasselliResult, points: np.ndarray | None = None, figure: Figure | None = None) -> Figure:
        target_figure = figure or self.grasselli_relation_view.figure
        target_figure.clear()
        ax = target_figure.add_subplot(111)
        bar_width = max(self._grasselli_bin_width() * 0.82, 0.08) if hasattr(self, "grasselli_bin_width") else 0.82
        ax.bar(
            result.sampled_theta,
            result.sampled_ratio,
            width=bar_width,
            align="edge",
            color="#ffd49a",
            edgecolor="black",
            linewidth=0.65,
            alpha=0.95,
            label="1° sampled Aθ",
        )
        ax.plot(result.theta_fit, result.ratio_fit, color="red", linewidth=1.6, label="Grasselli fit")
        ax.set_xlim(left=0, right=max(float(np.nanmax(result.theta_fit)) * 1.05, 1.0))
        ax.set_ylim(bottom=0, top=max(1.05, float(np.nanmax(result.sampled_ratio)) * 1.08))
        ax.set_xlabel("θ °")
        ax.set_ylabel("A θ")
        ax.tick_params(direction="in", width=1.2, length=6)
        ax.minorticks_on()
        ax.tick_params(which="minor", direction="in", width=0.9, length=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", fontsize=8)

        metrics = result.metrics
        table_rows = [
            ["模型", "Grasselli"],
            ["方程", "L0*((θmax-θ)/θmax)^C"],
            ["L0", f"{metrics['L0']:.5f}"],
            ["θmax", f"{metrics['theta_max(deg)']:.5f}"],
            ["C", f"{metrics['C']:.5f}"],
            ["Reduced Chi-Sqr", f"{metrics['reduced_chi_square']:.4g}"],
            ["R平方(COD)", f"{metrics['R2']:.5f}"],
        ]
        table = ax.table(cellText=table_rows, cellLoc="center", colWidths=[0.35, 0.62], bbox=[0.22, 0.56, 0.40, 0.30])
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        for cell in table.get_celld().values():
            cell.set_linewidth(0.55)
            cell.set_edgecolor("black")
            cell.set_facecolor("white")
        target_figure.tight_layout()
        if figure is None:
            self.grasselli_relation_view.draw_idle()

        self.grasselli_dip_view.ax.clear()
        self.grasselli_dip_view.ax.hist(result.dip_sorted, bins=40, color="#8fb7d8", edgecolor="white")
        self.grasselli_dip_view.ax.set_title("视倾角分布")
        self.grasselli_dip_view.ax.set_xlabel("θ °")
        self.grasselli_dip_view.ax.set_ylabel("Count")
        self.grasselli_dip_view.ax.grid(True, alpha=0.22)
        self.grasselli_dip_view.draw_idle()

        if points is not None:
            self.grasselli_region_view.ax.clear()
            step = max(1, len(points) // 40000)
            sample = points[::step]
            self.grasselli_region_view.ax.scatter(sample[:, 0], sample[:, 1], c=sample[:, 2], cmap="copper", s=1)
            self.grasselli_region_view.ax.set_title("Grasselli分析区域")
            self.grasselli_region_view.ax.set_xlabel("X")
            self.grasselli_region_view.ax.set_ylabel("Y")
            self.grasselli_region_view.ax.set_aspect("equal", adjustable="box")
            self.grasselli_region_view.draw_idle()

        rows = list(metrics.items())
        self.grasselli_table.setRowCount(len(rows))
        for row, (key, value) in enumerate(rows):
            self.grasselli_table.setItem(row, 0, QTableWidgetItem(key))
            self.grasselli_table.setItem(row, 1, QTableWidgetItem(f"{value:.6g}" if np.isfinite(value) else "-"))
        return target_figure

    def export_grasselli_page(self) -> None:
        if self.last_directional_grasselli is None and self.last_grasselli_result is None:
            self.calculate_grasselli_page()
            if self.last_directional_grasselli is None and self.last_grasselli_result is None:
                return
        record = self.current_record()
        name = record.name if record else "grasselli_result"
        default = Path.cwd() / "results" / f"{name}_grasselli.png"
        filename, _ = QFileDialog.getSaveFileName(self, "导出Grasselli图表", str(default), "PNG (*.png);;PDF (*.pdf)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if self.last_directional_grasselli is not None:
            result = max(
                [r for r in self.last_directional_grasselli if np.isfinite(r.grasselli_index)],
                key=lambda r: r.grasselli_index,
                default=self.last_directional_grasselli[0],
            )
            export_figure = Figure(figsize=(8.6, 6.2), tight_layout=True)
            ax = export_figure.add_subplot(111)
            ax.plot(result.theta_thresholds, result.observed_area_ratio, "o", markersize=3, label="observed")
            if np.any(np.isfinite(result.fitted_area_ratio)):
                ax.plot(result.theta_thresholds, result.fitted_area_ratio, "-", linewidth=1.4, label="fit")
            ax.set_xlabel("apparent dip threshold alpha (deg)")
            ax.set_ylabel("facing projected area ratio")
            ax.set_title(f"Directional Grasselli, shear={result.direction_deg:.1f} deg")
            ax.legend()
            ax.grid(True, alpha=0.25)
            export_figure.savefig(out_path, dpi=300)
            pd.DataFrame(
                [
                    {
                        "direction_deg": r.direction_deg,
                        "A0": r.A0,
                        "theta_max_raw": r.theta_max_raw,
                        "theta_max_robust": r.theta_max_robust,
                        "theta_max_fit": r.theta_max_fit,
                        "C": r.C,
                        "grasselli_index": r.grasselli_index,
                        "grasselli_index_with_a0": r.grasselli_index_with_a0,
                        "facing_area_ratio": r.facing_area_ratio,
                        "weighted_apparent_dip_global": r.weighted_apparent_dip_global,
                        "weighted_apparent_dip_facing": r.weighted_apparent_dip_facing,
                        "R2": r.fit_r2,
                        "RMSE": r.fit_rmse,
                        "valid": r.valid,
                        "warnings": ";".join(r.warnings),
                    }
                    for r in self.last_directional_grasselli
                ]
            ).to_csv(out_path.with_name(out_path.stem + "_directional_metrics.csv"), index=False, encoding="utf-8-sig")
            pd.DataFrame({"theta_deg": result.theta_thresholds, "A_theta": result.observed_area_ratio, "A_theta_fit": result.fitted_area_ratio}).to_csv(
                out_path.with_name(out_path.stem + "_directional_curve.csv"), index=False, encoding="utf-8-sig"
            )
        else:
            export_figure = Figure(figsize=(8.6, 6.2), tight_layout=True)
            self._draw_grasselli_result(self.last_grasselli_result, self.last_grasselli_points, export_figure)
            export_figure.savefig(out_path, dpi=300)
            result = self.last_grasselli_result
            pd.DataFrame(result.metrics.items(), columns=["parameter", "value"]).to_csv(
                out_path.with_name(out_path.stem + "_metrics.csv"), index=False, encoding="utf-8-sig"
            )
            pd.DataFrame({"theta_deg": result.sampled_theta, "A_theta": result.sampled_ratio}).to_csv(
                out_path.with_name(out_path.stem + "_sampled_1deg.csv"), index=False, encoding="utf-8-sig"
            )
            pd.DataFrame({"theta_deg": result.theta_fit, "A_theta_fit": result.ratio_fit}).to_csv(
                out_path.with_name(out_path.stem + "_fit_curve.csv"), index=False, encoding="utf-8-sig"
            )
        self.status.setText(f"Grasselli图表与数据已导出：{out_path}")

    def _post_points(self) -> np.ndarray | None:
        record = self.current_record()
        if record is None:
            return None
        points = record.processed_points.copy()
        if self.post_top_check.isChecked():
            points = extract_top_surface(points)
        if len(points) < 3:
            QMessageBox.warning(self, "数据不足", "当前数据点数太少，无法后处理。")
            return None
        return points

    def _post_grid_size(self) -> int:
        try:
            return int(np.clip(int(float(self.post_grid_size.text())), 40, 400))
        except ValueError:
            return 220

    def _post_smooth_sigma(self) -> float:
        try:
            return float(np.clip(float(self.post_smooth_sigma.text()), 0.0, 6.0))
        except ValueError:
            self.post_smooth_sigma.setText("0.8")
            return 0.8

    def _post_optional_float(self, widget: QLineEdit) -> float | None:
        text = widget.text().strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None

    def _post_axis_limit_pair(self, min_widget: QLineEdit, max_widget: QLineEdit, data_min: float, data_max: float) -> tuple[float, float]:
        lower = self._post_optional_float(min_widget)
        upper = self._post_optional_float(max_widget)
        lower = float(data_min) if lower is None else lower
        upper = float(data_max) if upper is None else upper
        if not np.isfinite(lower) or not np.isfinite(upper) or np.isclose(lower, upper):
            return float(data_min), float(data_max)
        return tuple(sorted((lower, upper)))

    def _post_apply_3d_axes(
        self,
        ax3d,
        x_values: np.ndarray,
        y_values: np.ndarray,
        z_values: np.ndarray,
    ) -> None:
        xlim = self._post_axis_limit_pair(self.post_xmin, self.post_xmax, float(np.nanmin(x_values)), float(np.nanmax(x_values)))
        ylim = self._post_axis_limit_pair(self.post_ymin, self.post_ymax, float(np.nanmin(y_values)), float(np.nanmax(y_values)))
        zlim = self._post_axis_limit_pair(self.post_zmin, self.post_zmax, float(np.nanmin(z_values)), float(np.nanmax(z_values)))
        ax3d.set_xlim(*xlim)
        ax3d.set_ylim(*ylim)
        ax3d.set_zlim(*zlim)

        aspect = [
            self._post_optional_float(self.post_aspect_x),
            self._post_optional_float(self.post_aspect_y),
            self._post_optional_float(self.post_aspect_z),
        ]
        if all(value is not None and value > 0 for value in aspect):
            box_aspect = [float(value) for value in aspect]
        else:
            box_aspect = [
                max(abs(xlim[1] - xlim[0]), 1e-12),
                max(abs(ylim[1] - ylim[0]), 1e-12),
                max(abs(zlim[1] - zlim[0]), 1e-12),
            ]
        try:
            ax3d.set_box_aspect(box_aspect)
        except AttributeError:
            pass

    def _draw_post_surface(self, points: np.ndarray, figure: Figure | None = None) -> Figure:
        if figure is None:
            figure = self.post_view.figure
            figure.clear()
            self.post_view.ax = figure.add_subplot(111, projection="3d")
            ax3d = self.post_view.ax
        else:
            figure.clear()
            ax3d = figure.add_subplot(111, projection="3d")

        grid_x, grid_y, grid_z = grid_surface(points, grid_size=self._post_grid_size())
        grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
        z = plane_level(grid_points).reshape(grid_z.shape[0], grid_z.shape[1], 3)[:, :, 2]
        smooth_sigma = self._post_smooth_sigma()
        if smooth_sigma > 0:
            z = ndimage.gaussian_filter(z, sigma=smooth_sigma)
        cmap = self.post_cmap_combo.currentText()
        mode = self.post_mode_combo.currentText()
        axis_x, axis_y, axis_z = grid_x, grid_y, z
        color_mappable = None

        if mode == "Point cloud":
            step = max(1, len(points) // 60000)
            sample = points[::step]
            color_mappable = ax3d.scatter(sample[:, 0], sample[:, 1], sample[:, 2], c=sample[:, 2], cmap=cmap, s=1)
            axis_x, axis_y, axis_z = sample[:, 0], sample[:, 1], sample[:, 2]
        elif mode == "Wireframe":
            stride = max(1, min(grid_x.shape) // 60)
            ax3d.plot_wireframe(grid_x, grid_y, z, color="#5f5f5f", linewidth=0.38, rstride=stride, cstride=stride)
            color_mappable = ScalarMappable(norm=Normalize(vmin=float(np.nanmin(z)), vmax=float(np.nanmax(z))), cmap=cmap)
            color_mappable.set_array(z[np.isfinite(z)])
        elif mode == "Contour":
            color_mappable = ax3d.contour3D(grid_x, grid_y, z, 45, cmap=cmap, linewidths=0.7)
        else:
            color_mappable = ax3d.plot_surface(
                grid_x,
                grid_y,
                z,
                cmap=cmap,
                linewidth=0,
                antialiased=True,
                shade=True,
                rcount=grid_x.shape[0],
                ccount=grid_x.shape[1],
            )
            if self.post_contour_check.isChecked():
                ax3d.contour(grid_x, grid_y, z, zdir="z", offset=float(np.nanmin(z)), cmap=cmap, linewidths=0.45)

        try:
            elev = float(self.post_elev.text())
            azim = float(self.post_azim.text())
            font_size = int(float(self.post_font_size.text()))
        except ValueError:
            elev, azim, font_size = 28.0, -55.0, 10
        ax3d.view_init(elev=elev, azim=azim)
        ax3d.set_title("Rough surface", fontsize=font_size + 1)
        ax3d.set_xlabel("U", fontsize=font_size)
        ax3d.set_ylabel("V", fontsize=font_size)
        ax3d.set_zlabel("Z", fontsize=font_size)
        self._post_apply_3d_axes(ax3d, axis_x, axis_y, axis_z)
        if self.post_colorbar_check.isChecked() and color_mappable is not None:
            colorbar = figure.colorbar(color_mappable, ax=ax3d, shrink=0.72, pad=0.08, aspect=18)
            colorbar.set_label("Elevation Z", fontsize=font_size)
            colorbar.ax.tick_params(labelsize=max(font_size - 1, 7))
        if not self.post_axis_check.isChecked():
            ax3d.set_axis_off()
        return figure

    def preview_surface_post(self) -> None:
        points = self._post_points()
        if points is None:
            return
        self._draw_post_surface(points)
        self.post_view.draw_idle()

        grid_x, grid_y, grid_z = grid_surface(points, grid_size=self._post_grid_size())
        grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
        z = plane_level(grid_points).reshape(grid_z.shape[0], grid_z.shape[1], 3)[:, :, 2]
        smooth_sigma = self._post_smooth_sigma()
        if smooth_sigma > 0:
            z = ndimage.gaussian_filter(z, sigma=smooth_sigma)
        self.post_map_view.figure.clear()
        self.post_map_view.ax = self.post_map_view.figure.add_subplot(111)
        image = self.post_map_view.ax.imshow(
            z,
            extent=[grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()],
            origin="lower",
            cmap=self.post_cmap_combo.currentText(),
            aspect="auto",
        )
        if self.post_contour_check.isChecked():
            self.post_map_view.ax.contour(grid_x, grid_y, z, colors="white", linewidths=0.35, alpha=0.65)
        self.post_map_view.ax.set_title("Elevation map")
        self.post_map_view.ax.set_xlabel("U")
        self.post_map_view.ax.set_ylabel("V")
        self.post_map_view.figure.colorbar(image, ax=self.post_map_view.ax, shrink=0.85)
        self.post_map_view.draw_idle()
        self.status.setText(f"粗糙面后处理预览：{len(points)} 点。")

    def export_post_figure(self) -> None:
        points = self._post_points()
        if points is None:
            return
        record = self.current_record()
        default = Path.cwd() / "results" / f"{record.name if record else 'surface'}_post.png"
        filename, _ = QFileDialog.getSaveFileName(self, "导出高清图", str(default), "PNG (*.png);;PDF (*.pdf)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            dpi = int(float(self.post_dpi.text()))
        except ValueError:
            dpi = 300
        figure = Figure(figsize=(8, 6), tight_layout=True)
        self._draw_post_surface(points, figure=figure)
        figure.savefig(out_path, dpi=dpi)
        self.status.setText(f"粗糙面高清图已导出：{out_path}")

    def export_post_txt(self) -> None:
        points = self._post_points()
        if points is None:
            return
        record = self.current_record()
        default = Path.cwd() / "results" / f"{record.name if record else 'surface'}_surface.txt"
        filename, _ = QFileDialog.getSaveFileName(self, "导出坐标TXT", str(default), "TXT (*.txt);;XYZ (*.xyz)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(out_path, points, fmt="%.8f %.8f %.8f", header="X Y Z", comments="")
        self.status.setText(f"坐标TXT已导出：{out_path}")

    def export_post_stl(self) -> None:
        points = self._post_points()
        if points is None:
            return
        record = self.current_record()
        default = Path.cwd() / "results" / f"{record.name if record else 'surface'}_surface.stl"
        filename, _ = QFileDialog.getSaveFileName(self, "导出STL", str(default), "STL (*.stl)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            export_ascii_stl(points, out_path, grid_size=self._post_grid_size())
        finally:
            QApplication.restoreOverrideCursor()
        self.status.setText(f"STL已导出：{out_path}")

    def _profile_points(self) -> np.ndarray | None:
        record = self.current_record()
        if record is None:
            return None
        points = record.processed_points.copy()
        if self.profile_top_check.isChecked():
            points = extract_top_surface(points)
        if len(points) < 3:
            QMessageBox.warning(self, "数据不足", "当前数据点数太少，无法提取剖面。")
            return None
        return points

    def _profile_params(self) -> tuple[int, float, float, str, str]:
        try:
            grid_size = int(float(self.profile_grid_size.text()))
        except ValueError:
            grid_size = 220
        try:
            offset = float(self.profile_offset.text())
        except ValueError:
            offset = 0.0
        try:
            line_width = float(self.profile_line_width.text())
        except ValueError:
            line_width = 1.6
        return int(np.clip(grid_size, 40, 400)), float(np.clip(offset, -0.45, 0.45)), line_width, self.profile_color_u.text(), self.profile_color_v.text()

    def _profile_data(self, points: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, float, float]]:
        grid_size, offset, _, _, _ = self._profile_params()
        return {
            "U": offset_profile_from_points(points, "U", samples=grid_size, offset_ratio=offset),
            "V": offset_profile_from_points(points, "V", samples=grid_size, offset_ratio=offset),
        }

    def preview_profile_post(self) -> None:
        points = self._profile_points()
        if points is None:
            return
        data = self._profile_data(points)
        _, _, line_width, color_u, color_v = self._profile_params()
        direction = self.profile_direction_combo.currentText()

        self.profile_curve_view.ax.clear()
        stats: dict[str, dict[str, float]] = {}
        for key, color in (("U", color_u), ("V", color_v)):
            if direction not in ("U+V", key):
                continue
            distance, height, _, spacing = data[key]
            self.profile_curve_view.ax.plot(distance, height, label=f"{key} profile", color=color, linewidth=line_width)
            if self.profile_fill_check.isChecked():
                self.profile_curve_view.ax.fill_between(distance, height, np.nanmin(height), color=color, alpha=0.22)
            z2, jrc = jrc_from_profile(height, spacing)
            stats[key] = {
                "JRC": jrc,
                "Z2": z2,
                "Ra": float(np.nanmean(np.abs(height - np.nanmean(height)))),
                "Rz": float(np.nanmax(height) - np.nanmin(height)),
            }
        self.profile_curve_view.ax.set_title("二维剖面轮廓")
        self.profile_curve_view.ax.set_xlabel("Distance")
        self.profile_curve_view.ax.set_ylabel("Z")
        if self.profile_grid_check.isChecked():
            self.profile_curve_view.ax.grid(True, alpha=0.25)
        self.profile_curve_view.ax.legend()
        self.profile_curve_view.draw_idle()

        grid_x, grid_y, grid_z = grid_surface(points, grid_size=min(self._profile_params()[0], 180))
        grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
        surface_z = plane_level(grid_points).reshape(grid_z.shape[0], grid_z.shape[1], 3)[:, :, 2]
        self.profile_surface_view.ax.clear()
        self.profile_surface_view.ax.plot_surface(grid_x, grid_y, surface_z, cmap="turbo", linewidth=0, antialiased=True, alpha=0.92)
        for key, color in (("U", color_u), ("V", color_v)):
            if direction not in ("U+V", key):
                continue
            distance, height, fixed_coord, _ = data[key]
            if key == "U":
                self.profile_surface_view.ax.plot(distance, np.full_like(distance, fixed_coord), height, color=color, linewidth=2.0)
            else:
                self.profile_surface_view.ax.plot(np.full_like(distance, fixed_coord), distance, height, color=color, linewidth=2.0)
        self.profile_surface_view.ax.set_title("三维局部点云/剖面线")
        self.profile_surface_view.ax.set_xlabel("U")
        self.profile_surface_view.ax.set_ylabel("V")
        self.profile_surface_view.ax.set_zlabel("Z")
        self.profile_surface_view.draw_idle()

        metrics = ["JRC", "Z2", "Ra", "Rz"]
        self.profile_table.setRowCount(len(metrics))
        for row, metric in enumerate(metrics):
            self.profile_table.setItem(row, 0, QTableWidgetItem(metric))
            for col, key in enumerate(("U", "V"), start=1):
                value = stats.get(key, {}).get(metric, float("nan"))
                self.profile_table.setItem(row, col, QTableWidgetItem(f"{value:.6g}" if np.isfinite(value) else "-"))
        self.profile_result_label.setText(
            f"U JRC: {stats.get('U', {}).get('JRC', float('nan')):.3f}\n"
            f"V JRC: {stats.get('V', {}).get('JRC', float('nan')):.3f}\n"
            f"U Z2: {stats.get('U', {}).get('Z2', float('nan')):.6f}\n"
            f"V Z2: {stats.get('V', {}).get('Z2', float('nan')):.6f}"
        )
        self.status.setText("剖面线后处理预览已更新。")

    def export_profile_post(self) -> None:
        points = self._profile_points()
        if points is None:
            return
        record = self.current_record()
        default = Path.cwd() / "results" / f"{record.name if record else 'profile'}_profiles.csv"
        filename, _ = QFileDialog.getSaveFileName(self, "导出剖面", str(default), "CSV (*.csv)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        data = self._profile_data(points)
        u_d, u_h, _, u_spacing = data["U"]
        v_d, v_h, _, v_spacing = data["V"]
        n = min(len(u_d), len(v_d))
        pd.DataFrame(
            {
                "u_distance": u_d[:n],
                "u_height": u_h[:n],
                "v_distance": v_d[:n],
                "v_height": v_h[:n],
            }
        ).to_csv(out_path, index=False, encoding="utf-8-sig")
        z2_u, jrc_u = jrc_from_profile(u_h, u_spacing)
        z2_v, jrc_v = jrc_from_profile(v_h, v_spacing)
        pd.DataFrame(
            {
                "metric": ["JRC", "Z2"],
                "U": [jrc_u, z2_u],
                "V": [jrc_v, z2_v],
            }
        ).to_csv(out_path.with_name(out_path.stem + "_metrics.csv"), index=False, encoding="utf-8-sig")
        self.preview_profile_post()
        self.profile_curve_view.figure.savefig(out_path.with_suffix(".png"), dpi=300)
        self.status.setText(f"剖面图和坐标已导出：{out_path}")

    def _random_page_params(self) -> tuple[float, float, int, int, float, float, int]:
        try:
            lx = float(self.rand_lx.text())
            ly = float(self.rand_ly.text())
            nx = int(float(self.rand_nx.text()))
            ny = int(float(self.rand_ny.text()))
            amp = float(self.rand_amp.text())
            fractal_d = float(self.rand_fractal_d.text())
            seed = int(float(self.rand_seed.text()))
        except ValueError as exc:
            raise ValueError("随机面参数必须是数字。") from exc
        if lx <= 0 or ly <= 0 or nx < 12 or ny < 12 or amp <= 0:
            raise ValueError("长度、网格和幅值必须为正数，网格数至少12。")
        return lx, ly, int(np.clip(nx, 12, 600)), int(np.clip(ny, 12, 600)), amp, fractal_d, seed

    def _generate_random_page_points(self) -> np.ndarray:
        lx, ly, nx, ny, amp, fractal_d, seed = self._random_page_params()
        roughness_exp = float(np.clip(4.2 - fractal_d, 0.65, 2.2))
        if self.rand_lgg.text().strip():
            try:
                amp *= max(0.05, 10 ** (float(self.rand_lgg.text()) / 2.0))
            except ValueError:
                pass
        points = generate_random_surface(lx, ly, nx, ny, amp, seed=seed, roughness_exp=roughness_exp)

        if self.rand_target_jrc.text().strip():
            try:
                target = float(self.rand_target_jrc.text())
                metrics = calculate_roughness_metrics(points)
                current = metrics["JRC综合"]
                if np.isfinite(current) and abs(current) > 1e-9:
                    scale = max(0.05, min(20.0, target / current))
                    points = points.copy()
                    points[:, 2] *= scale
            except Exception:
                pass
        return points

    def generate_random_page_surface(self) -> None:
        try:
            points = self._generate_random_page_points()
            metrics = calculate_roughness_metrics(points)
        except Exception as exc:
            QMessageBox.warning(self, "生成失败", str(exc))
            return
        self.random_page_points = points
        self.random_page_metrics = metrics
        self._draw_random_page(points, metrics)
        self.status.setText(f"随机粗糙面生成完成：{len(points)} 点。")

    def _draw_random_page(self, points: np.ndarray, metrics: dict[str, float]) -> None:
        grid_x, grid_y, grid_z = grid_surface(points, grid_size=min(240, int(np.sqrt(len(points)))))
        grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
        z = plane_level(grid_points).reshape(grid_z.shape[0], grid_z.shape[1], 3)[:, :, 2]
        cmap = self.rand_cmap_combo.currentText()

        self.rand_surface_view.ax.clear()
        self.rand_surface_view.ax.plot_surface(grid_x, grid_y, z, cmap=cmap, linewidth=0, antialiased=True)
        self.rand_surface_view.ax.set_title("3D rough surface")
        self.rand_surface_view.ax.set_xlabel("X")
        self.rand_surface_view.ax.set_ylabel("Y")
        self.rand_surface_view.ax.set_zlabel("Z")
        self.rand_surface_view.draw_idle()

        distance_u, height_u = profile_from_points(points, "U")
        distance_v, height_v = profile_from_points(points, "V")
        self.rand_profile_view.ax.clear()
        self.rand_profile_view.ax.plot(distance_u, height_u, label="U", linewidth=1.2)
        self.rand_profile_view.ax.plot(distance_v, height_v, label="V", linewidth=1.2)
        self.rand_profile_view.ax.grid(True, alpha=0.25)
        self.rand_profile_view.ax.legend()
        self.rand_profile_view.ax.set_title("Profile")
        self.rand_profile_view.draw_idle()

        self.rand_map_view.figure.clear()
        self.rand_map_view.ax = self.rand_map_view.figure.add_subplot(111)
        image = self.rand_map_view.ax.imshow(
            z,
            extent=[grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()],
            origin="lower",
            cmap=cmap,
            aspect="auto",
        )
        self.rand_map_view.ax.contour(grid_x, grid_y, z, colors="white", linewidths=0.35, alpha=0.55)
        self.rand_map_view.figure.colorbar(image, ax=self.rand_map_view.ax, shrink=0.85)
        self.rand_map_view.ax.set_title("Elevation")
        self.rand_map_view.draw_idle()

        rows = [
            ("JRC", "JRC综合"),
            ("Z2", "Z2综合"),
            ("D", "分形维数D(盒维近似)"),
            ("lgG", "lgG"),
            ("Sa", "Sa"),
            ("Sq", "Sq/RMS"),
            ("Sz", "Sz"),
            ("Sdr(%)", "Sdr"),
            ("Str", "Str"),
            ("Std(°)", "Std"),
        ]
        self.rand_metric_table.setRowCount(len(rows))
        for row, (label, key) in enumerate(rows):
            self.rand_metric_table.setItem(row, 0, QTableWidgetItem(label))
            value = metrics.get(key, float("nan"))
            self.rand_metric_table.setItem(row, 1, QTableWidgetItem(f"{value:.6g}" if np.isfinite(value) else "-"))
        self.rand_result_label.setText(
            f"JRC: {metrics['JRC综合']:.3f}\n"
            f"D: {metrics['分形维数D(盒维近似)']:.4f}\n"
            f"lgG: {metrics['lgG']:.4f}\n"
            f"Sq: {metrics['Sq/RMS']:.6f}\n"
            f"Sdr(%): {metrics['Sdr']:.6f}\n"
            f"Str: {metrics['Str']:.6f}\n"
            f"Std(°): {metrics['Std']:.3f}"
        )

    def add_random_page_to_workspace(self) -> None:
        if self.random_page_points is None:
            self.generate_random_page_surface()
            if self.random_page_points is None:
                return
        name = f"RandomSurface_{len(self.records) + 1}"
        points = self.random_page_points.copy()
        self.records.append(PointCloudRecord(name, Path(f"{name}.xyz"), points, points.copy()))
        self.current_index = len(self.records) - 1
        self.refresh_table()
        self.table.selectRow(self.current_index)
        self.status.setText(f"随机面已加入工作台：{name}")

    def export_random_page_txt(self) -> None:
        if self.random_page_points is None:
            self.generate_random_page_surface()
            if self.random_page_points is None:
                return
        default = Path.cwd() / "results" / "random_surface.txt"
        filename, _ = QFileDialog.getSaveFileName(self, "导出随机面TXT", str(default), "TXT (*.txt);;XYZ (*.xyz)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(out_path, self.random_page_points, fmt="%.8f %.8f %.8f", header="X Y Z", comments="")
        if self.random_page_metrics is not None:
            pd.DataFrame(self.random_page_metrics.items(), columns=["metric", "value"]).to_csv(
                out_path.with_name(out_path.stem + "_metrics.csv"), index=False, encoding="utf-8-sig"
            )
        self.status.setText(f"随机面TXT已导出：{out_path}")

    def export_random_page_stl(self) -> None:
        if self.random_page_points is None:
            self.generate_random_page_surface()
            if self.random_page_points is None:
                return
        default = Path.cwd() / "results" / "random_surface.stl"
        filename, _ = QFileDialog.getSaveFileName(self, "导出随机面STL", str(default), "STL (*.stl)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            export_ascii_stl(self.random_page_points, out_path, grid_size=min(260, int(np.sqrt(len(self.random_page_points)))))
        finally:
            QApplication.restoreOverrideCursor()
        self.status.setText(f"随机面STL已导出：{out_path}")

    def load_current_jrc_to_mechanics(self) -> None:
        value = None
        if self.last_jrc_analysis is not None and np.isfinite(self.last_jrc_analysis.recommended_jrc):
            if self.last_jrc_analysis.quality_level in ("D", "F"):
                QMessageBox.warning(
                    self,
                    "JRC质量不足",
                    f"当前JRC质量等级为 {self.last_jrc_analysis.quality_level}，不建议直接载入力学模块。",
                )
                return
            value = self.last_jrc_analysis.recommended_jrc
            if self.last_jrc_analysis.recommended_jrc_type == "geometry_equivalent_jrc":
                QMessageBox.information(
                    self,
                    "几何等效JRC提示",
                    "当前JRC为几何等效值，尚未通过直剪试验标定。\n将其用于Barton-Choubey强度计算时应谨慎。",
                )
            self.mech_jrc_source = {
                "type": self.last_jrc_analysis.recommended_jrc_type,
                "direction_deg": self.last_jrc_analysis.recommended_direction_deg,
                "quality_level": self.last_jrc_analysis.quality_level,
                "confidence_low": self.last_jrc_metrics.get("confidence_low") if self.last_jrc_metrics else np.nan,
                "confidence_high": self.last_jrc_metrics.get("confidence_high") if self.last_jrc_metrics else np.nan,
            }
        elif self.last_jrc_metrics is not None:
            value = self.last_jrc_metrics.get("JRC综合")
        elif self.last_metrics is not None:
            value = self.last_metrics.get("JRC综合")
        elif self.random_page_metrics is not None:
            value = self.random_page_metrics.get("JRC综合")
        if value is None or not np.isfinite(value):
            QMessageBox.information(self, "没有JRC结果", "请先在JRC页面或粗糙面页面完成一次计算。")
            return
        self.mech_jrc.setText(f"{value:.6g}")
        self.status.setText(f"已读取当前JRC：{value:.3f}")

    def current_z2_for_mechanics(self) -> float | None:
        if self.last_jrc_analysis is not None:
            for item in self.last_jrc_analysis.directional_results:
                if abs(item.direction_deg - self.last_jrc_analysis.recommended_direction_deg) < 1e-9 and np.isfinite(item.z2_result.z2_median):
                    return float(item.z2_result.z2_median)
        for metrics in (self.last_jrc_metrics, self.last_metrics, self.random_page_metrics):
            if metrics is None:
                continue
            value = None
            for key, candidate in metrics.items():
                if str(key).startswith("Z2") and "_" not in str(key):
                    value = candidate
                    break
            if value is not None and np.isfinite(value):
                return float(value)

        record = self.current_record()
        if record is None:
            return None
        metrics = calculate_roughness_metrics(record.processed_points)
        self.last_metrics = metrics
        value = None
        for key, candidate in metrics.items():
            if str(key).startswith("Z2") and "_" not in str(key):
                value = candidate
                break
        if value is not None and np.isfinite(value):
            return float(value)
        return None

    def convert_barton_jrc_to_mechanics(self) -> None:
        try:
            z2 = self.current_z2_for_mechanics()
            if z2 is None:
                QMessageBox.information(self, "没有Z2结果", "请先导入点云，或在JRC/粗糙度页面完成一次计算。")
                return
            length = float(self.mech_barton_length.text())
            value = jrc_from_barton_z2_length(z2, length)
        except Exception as exc:
            QMessageBox.warning(self, "JRC换算失败", str(exc))
            return
        self.mech_barton_z2.setText(f"{z2:.6g}")
        self.mech_jrc.setText(f"{value:.6g}")
        self.status.setText(f"按Barton经验公式换算JRC完成：JRC={value:.3f}")

    def import_normal_curve(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "导入Fn-δn CSV", str(Path.cwd()), "CSV/TXT (*.csv *.txt);;All files (*.*)")
        if not filename:
            return
        try:
            self.normal_curve = read_two_column_curve(Path(filename))
        except Exception as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        self.status.setText(f"已导入法向曲线：{filename}")

    def import_shear_curve(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "导入Fs-δs CSV", str(Path.cwd()), "CSV/TXT (*.csv *.txt);;All files (*.*)")
        if not filename:
            return
        try:
            self.shear_curve = read_two_column_curve(Path(filename))
        except Exception as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        self.status.setText(f"已导入剪切曲线：{filename}")

    def _optional_float(self, text: str) -> float | None:
        text = text.strip()
        if not text:
            return None
        return float(text)

    def calculate_mechanics_page(self) -> None:
        try:
            self.mech_metrics, self.mech_strength_curve, self.mech_shear_curve, self.mech_closure_curve = calculate_joint_mechanics(
                jrc0=float(self.mech_jrc.text()),
                jcs=float(self.mech_jcs.text()),
                phi_b_deg=float(self.mech_phi_b.text()),
                sigma_n=float(self.mech_sigma_n.text()),
                length_n=float(self.mech_lengthn.text()),
                length_0=float(self.mech_length0.text()),
                area=float(self.mech_area.text()),
                normal_curve=self.normal_curve,
                shear_curve=self.shear_curve,
                kn_manual=self._optional_float(self.mech_kn.text()),
                ks_manual=self._optional_float(self.mech_ks.text()),
            )
            if self.mech_jrc_source:
                self.mech_metrics["JRC_source_direction_deg"] = float(self.mech_jrc_source.get("direction_deg", np.nan))
                self.mech_metrics["JRC_confidence_low"] = float(self.mech_jrc_source.get("confidence_low", np.nan))
                self.mech_metrics["JRC_confidence_high"] = float(self.mech_jrc_source.get("confidence_high", np.nan))
        except Exception as exc:
            QMessageBox.warning(self, "计算失败", str(exc))
            return
        self._draw_mechanics_page()
        self.status.setText("结构面力学参数计算完成。")

    def _draw_mechanics_page(self) -> None:
        if self.mech_metrics is None or self.mech_strength_curve is None or self.mech_shear_curve is None or self.mech_closure_curve is None:
            return

        self.mech_strength_view.ax.clear()
        self.mech_strength_view.ax.plot(self.mech_strength_curve[:, 0], self.mech_strength_curve[:, 1], color="#8d5a2b", linewidth=1.8, label="Barton-Bandis")
        fitted_tau = self.mech_metrics["c_eq(MPa)"] + self.mech_strength_curve[:, 0] * np.tan(np.deg2rad(self.mech_metrics["phi_eq(deg)"]))
        self.mech_strength_view.ax.plot(self.mech_strength_curve[:, 0], fitted_tau, color="#4f78a8", linewidth=1.4, linestyle="--", label="c + sigma tan(phi)")
        self.mech_strength_view.ax.scatter([self.mech_metrics["sigma_n(MPa)"]], [self.mech_metrics["tau_peak(MPa)"]], color="#d33c32", zorder=3, label="input sigma_n")
        self.mech_strength_view.ax.set_xlabel("Normal stress σn (MPa)")
        self.mech_strength_view.ax.set_ylabel("Shear strength τ (MPa)")
        self.mech_strength_view.ax.set_title("Barton-Bandis strength envelope")
        self.mech_strength_view.ax.grid(True, alpha=0.25)
        self.mech_strength_view.ax.legend(fontsize=8)
        self.mech_strength_view.draw_idle()

        self.mech_shear_view.ax.clear()
        self.mech_shear_view.ax.plot(self.mech_shear_curve[:, 0], self.mech_shear_curve[:, 1], label="τ-u", linewidth=1.6)
        self.mech_shear_view.ax.plot(self.mech_closure_curve[:, 0], self.mech_closure_curve[:, 1], label="σn-δn", linewidth=1.6)
        self.mech_shear_view.ax.set_xlabel("Displacement (mm)")
        self.mech_shear_view.ax.set_ylabel("Stress (MPa)")
        self.mech_shear_view.ax.set_title("Displacement curves")
        self.mech_shear_view.ax.grid(True, alpha=0.25)
        self.mech_shear_view.ax.legend()
        self.mech_shear_view.draw_idle()

        rows = list(self.mech_metrics.items())
        self.mech_table.setRowCount(len(rows))
        for row, (key, value) in enumerate(rows):
            self.mech_table.setItem(row, 0, QTableWidgetItem(key))
            self.mech_table.setItem(row, 1, QTableWidgetItem(f"{value:.6g}" if np.isfinite(value) else "-"))
        self.mech_result_label.setText(
            f"JRCn: {self.mech_metrics['JRCn']:.3f}\n"
            f"τpeak: {self.mech_metrics['tau_peak(MPa)']:.4f} MPa\n"
            f"φpeak: {self.mech_metrics['phi_peak(deg)']:.3f}°\n"
            f"c_eq: {self.mech_metrics['c_eq(MPa)']:.4f} MPa\n"
            f"phi_eq: {self.mech_metrics['phi_eq(deg)']:.3f}掳\n"
            f"Kn: {self.mech_metrics['Kn(MPa/mm)']:.4f}\n"
            f"Ks: {self.mech_metrics['Ks(MPa/mm)']:.4f}"
        )

    def export_mechanics_report(self) -> None:
        if self.mech_metrics is None:
            self.calculate_mechanics_page()
            if self.mech_metrics is None:
                return
        default = Path.cwd() / "results" / "joint_mechanics_report.csv"
        filename, _ = QFileDialog.getSaveFileName(self, "导出力学参数报告", str(default), "CSV (*.csv);;Text (*.txt)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".csv":
            rows = list(self.mech_metrics.items())
            if self.mech_jrc_source:
                rows.extend(
                    [
                        ("JRC_source_type", self.mech_jrc_source.get("type", "unknown")),
                        ("JRC_source_quality", self.mech_jrc_source.get("quality_level", "unknown")),
                    ]
                )
            pd.DataFrame(rows, columns=["parameter", "value"]).to_csv(out_path, index=False, encoding="utf-8-sig")
        else:
            lines = ["Joint mechanics report", f"time: {datetime.now():%Y-%m-%d %H:%M:%S}", ""]
            lines += [f"{key}: {value:.8g}" if np.isfinite(value) else f"{key}: nan" for key, value in self.mech_metrics.items()]
            if self.mech_jrc_source:
                lines += [
                    "",
                    "JRC source:",
                    f"type: {self.mech_jrc_source.get('type', 'unknown')}",
                    f"quality_level: {self.mech_jrc_source.get('quality_level', 'unknown')}",
                    f"direction_deg: {self.mech_jrc_source.get('direction_deg', np.nan)}",
                    f"confidence_interval: [{self.mech_jrc_source.get('confidence_low', np.nan)}, {self.mech_jrc_source.get('confidence_high', np.nan)}]",
                ]
            out_path.write_text("\n".join(lines), encoding="utf-8")
        if self.mech_strength_curve is not None:
            np.savetxt(out_path.with_name(out_path.stem + "_strength_envelope.csv"), self.mech_strength_curve, delimiter=",", header="sigma_n,tau", comments="")
        if self.mech_shear_curve is not None:
            np.savetxt(out_path.with_name(out_path.stem + "_shear_displacement.csv"), self.mech_shear_curve, delimiter=",", header="displacement,tau", comments="")
        if self.mech_closure_curve is not None:
            np.savetxt(out_path.with_name(out_path.stem + "_normal_closure.csv"), self.mech_closure_curve, delimiter=",", header="displacement,sigma_n", comments="")
        self.mech_strength_view.figure.savefig(out_path.with_name(out_path.stem + "_strength.png"), dpi=300)
        self.mech_shear_view.figure.savefig(out_path.with_name(out_path.stem + "_displacement.png"), dpi=300)
        self.status.setText(f"力学参数报告已导出：{out_path}")

    def apply_processing(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入 .xyz 点云文件。")
            return

        points = record.raw_points.copy()
        unit = self.unit_combo.currentText()
        if unit == "m -> mm":
            points *= 1000.0
        elif unit == "cm -> mm":
            points *= 10.0
        elif unit == "mm -> m":
            points /= 1000.0

        if self.dedup_check.isChecked():
            points = remove_duplicate_points(points)
        if self.align_check.isChecked():
            points = pca_align_xy(points)
        if self.level_check.isChecked():
            points = plane_level(points)
        if self.mirror_check.isChecked():
            points[:, 2] *= -1.0
        if self.top_surface_check.isChecked():
            points = extract_top_surface(points)
        if self.denoise_check.isChecked():
            points = statistical_denoise(points)
        if self.downsample_check.isChecked():
            points = voxel_downsample(points)

        record.processed_points = points
        self.last_metrics = None
        self.last_jrc_analysis = None
        self.last_area_result = None
        self.last_grasselli_result = None
        self.last_grasselli_points = None
        self.metric_label.setText("JRC: -\nZ2: -\nSq: -")
        self.refresh_table()
        self.table.selectRow(self.current_index)
        self.draw_current()
        self.status.setText(f"处理完成：{record.name}，{len(record.raw_points)} -> {len(points)} 点。")

    def extract_top_current(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入 .xyz 点云文件。")
            return

        before = len(record.processed_points)
        points = extract_top_surface(record.processed_points)
        if len(points) < 3:
            QMessageBox.warning(self, "提取失败", "顶面点数太少，请检查点云坐标方向或先做 Z 轴镜像。")
            return

        record.processed_points = points
        self.last_metrics = None
        self.last_jrc_analysis = None
        self.last_area_result = None
        self.last_grasselli_result = None
        self.last_grasselli_points = None
        self.metric_label.setText("JRC: -\nZ2: -\nSq: -")
        self.refresh_table()
        self.table.selectRow(self.current_index)
        self.draw_current()
        self.status.setText(f"顶面提取完成：{record.name}，{before} -> {len(points)} 点。")

    def fill_crop_bounds(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条数据。")
            return
        points = record.processed_points
        self.crop_xmin.setText(f"{points[:, 0].min():.6g}")
        self.crop_xmax.setText(f"{points[:, 0].max():.6g}")
        self.crop_ymin.setText(f"{points[:, 1].min():.6g}")
        self.crop_ymax.setText(f"{points[:, 1].max():.6g}")
        self.crop_zmin.setText(f"{points[:, 2].min():.6g}")
        self.crop_zmax.setText(f"{points[:, 2].max():.6g}")

    def crop_current_region(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条数据。")
            return
        try:
            xmin = float(self.crop_xmin.text())
            xmax = float(self.crop_xmax.text())
            ymin = float(self.crop_ymin.text())
            ymax = float(self.crop_ymax.text())
            zmin = float(self.crop_zmin.text())
            zmax = float(self.crop_zmax.text())
        except ValueError:
            QMessageBox.warning(self, "参数错误", "裁剪范围必须是数字。")
            return
        before = len(record.processed_points)
        points = crop_xyz_box(record.processed_points, xmin, xmax, ymin, ymax, zmin, zmax)
        if len(points) < 3:
            QMessageBox.warning(self, "裁剪失败", "裁剪后点数太少，请检查范围。")
            return
        record.processed_points = points
        self.last_metrics = None
        self.last_jrc_analysis = None
        self.last_area_result = None
        self.last_grasselli_result = None
        self.last_grasselli_points = None
        self.metric_label.setText("JRC: -\nZ2: -\nSq: -")
        self.refresh_table()
        self.table.selectRow(self.current_index)
        self.draw_current()
        self.status.setText(f"区域裁剪完成：{before} -> {len(points)} 点。")

    def fill_resize_dimensions(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条数据。")
            return
        points = record.processed_points
        self.resize_target_x.setText(f"{np.ptp(points[:, 0]):.6g}")
        self.resize_target_y.setText(f"{np.ptp(points[:, 1]):.6g}")
        self.status.setText(f"当前尺寸：X={np.ptp(points[:, 0]):.6g}, Y={np.ptp(points[:, 1]):.6g}")

    def resize_current_point_cloud(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条数据。")
            return
        try:
            target_x = float(self.resize_target_x.text())
            target_y = float(self.resize_target_y.text())
            grid_size = int(float(self.resize_grid.text()))
            smooth_sigma = float(self.resize_sigma.text())
        except ValueError:
            QMessageBox.warning(self, "参数错误", "目标长宽、网格数和平滑σ必须是数字。")
            return

        before = len(record.processed_points)
        try:
            points = resize_and_smooth_point_cloud(
                record.processed_points,
                target_x=target_x,
                target_y=target_y,
                grid_size=grid_size,
                smooth_sigma=smooth_sigma,
                scale_z=self.resize_scale_z.isChecked(),
            )
        except Exception as exc:
            QMessageBox.warning(self, "拉伸失败", str(exc))
            return

        record.processed_points = points
        self.last_metrics = None
        self.last_jrc_analysis = None
        self.last_area_result = None
        self.last_grasselli_result = None
        self.last_grasselli_points = None
        self.metric_label.setText("JRC: -\nZ2: -\nSq: -")
        self.refresh_table()
        self.table.selectRow(self.current_index)
        self.draw_current()
        self.status.setText(
            f"尺寸拉伸/加密完成：{before} -> {len(points)} 点，"
            f"X={np.ptp(points[:, 0]):.6g}, Y={np.ptp(points[:, 1]):.6g}"
        )

    def calculate_current_metrics(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条数据。")
            return
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            self.last_metrics = calculate_roughness_metrics(record.processed_points)
        except Exception as exc:
            QMessageBox.warning(self, "计算失败", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()

        self.metric_label.setText(
            f"JRC: {self.last_metrics['JRC综合']:.3f}\n"
            f"Z2: {self.last_metrics['Z2综合']:.6f}\n"
            f"Sq: {self.last_metrics['Sq/RMS']:.6f}\n"
            f"Sa: {self.last_metrics['Sa']:.6f}\n"
            f"Sz: {self.last_metrics['Sz']:.6f}\n"
            f"Sdr(%): {self.last_metrics['Sdr']:.6f}\n"
            f"Sal: {self.last_metrics['Sal']:.6f}\n"
            f"Str: {self.last_metrics['Str']:.6f}\n"
            f"Std(°): {self.last_metrics['Std']:.3f}\n"
            f"Peaks: {self.last_metrics['Peak_count']:.0f}"
        )
        self.status.setText(f"计算完成：{record.name}，JRC综合={self.last_metrics['JRC综合']:.3f}。")

    def export_report(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条数据。")
            return
        if self.last_metrics is None:
            self.calculate_current_metrics()
            if self.last_metrics is None:
                return

        default = Path.cwd() / "results" / f"{record.name}_jrc_report.txt"
        filename, _ = QFileDialog.getSaveFileName(self, "保存计算报告", str(default), "Text (*.txt);;CSV (*.csv)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".csv":
            pd.DataFrame(self.last_metrics.items(), columns=["指标", "值"]).to_csv(out_path, index=False, encoding="utf-8-sig")
        else:
            lines = [
                "粗糙点云 JRC 节理面粗糙度计算报告",
                "=" * 48,
                f"数据名: {record.name}",
                f"源文件: {record.path}",
                f"计算时间: {datetime.now():%Y-%m-%d %H:%M:%S}",
                "",
            ]
            for key, value in self.last_metrics.items():
                lines.append(f"{key}: {value:.8g}" if np.isfinite(value) else f"{key}: nan")
            out_path.write_text("\n".join(lines), encoding="utf-8")
        self.status.setText(f"报告已导出：{out_path}")

    def export_publication_figure(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条数据。")
            return
        default = Path.cwd() / "results" / f"{record.name}_publication.png"
        filename, _ = QFileDialog.getSaveFileName(self, "保存高清图", str(default), "PNG (*.png);;PDF (*.pdf)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        grid_x, grid_y, grid_z = grid_surface(record.processed_points, grid_size=220)
        grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
        z = plane_level(grid_points).reshape(grid_z.shape[0], grid_z.shape[1], 3)[:, :, 2]

        figure = Figure(figsize=(11, 8), tight_layout=True)
        ax3d = figure.add_subplot(221, projection="3d")
        ax3d.plot_surface(grid_x, grid_y, z, cmap="viridis", linewidth=0, antialiased=True)
        ax3d.set_title("3D rough surface")
        ax3d.set_xlabel("X")
        ax3d.set_ylabel("Y")
        ax3d.set_zlabel("Z")

        ax_map = figure.add_subplot(222)
        image = ax_map.imshow(
            z,
            extent=[grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()],
            origin="lower",
            cmap="viridis",
            aspect="auto",
        )
        ax_map.contour(grid_x, grid_y, z, colors="white", linewidths=0.35, alpha=0.55)
        ax_map.set_title("Elevation map")
        ax_map.set_xlabel("X")
        ax_map.set_ylabel("Y")
        figure.colorbar(image, ax=ax_map, shrink=0.85)

        distance_u, height_u = profile_from_points(record.processed_points, "U")
        distance_v, height_v = profile_from_points(record.processed_points, "V")
        ax_u = figure.add_subplot(223)
        ax_u.plot(distance_u, height_u, color="#6f5b3e", linewidth=1.4)
        ax_u.set_title("U profile")
        ax_u.set_xlabel("U")
        ax_u.set_ylabel("Z")
        ax_u.grid(True, alpha=0.25)

        ax_v = figure.add_subplot(224)
        ax_v.plot(distance_v, height_v, color="#2f6f73", linewidth=1.4)
        ax_v.set_title("V profile")
        ax_v.set_xlabel("V")
        ax_v.set_ylabel("Z")
        ax_v.grid(True, alpha=0.25)

        figure.savefig(out_path, dpi=300)
        self.status.setText(f"高清图已导出：{out_path}")

    def export_profiles(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条数据。")
            return
        default = Path.cwd() / "results" / f"{record.name}_profiles.csv"
        filename, _ = QFileDialog.getSaveFileName(self, "保存剖面数据", str(default), "CSV (*.csv)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        distance_u, height_u = profile_from_points(record.processed_points, "U")
        distance_v, height_v = profile_from_points(record.processed_points, "V")
        n = min(len(distance_u), len(distance_v))
        pd.DataFrame(
            {
                "u_distance": distance_u[:n],
                "u_height": height_u[:n],
                "v_distance": distance_v[:n],
                "v_height": height_v[:n],
            }
        ).to_csv(out_path, index=False, encoding="utf-8-sig")

        fig = Figure(figsize=(9, 4.8), tight_layout=True)
        ax = fig.add_subplot(111)
        ax.plot(distance_u, height_u, label="U profile", linewidth=1.4)
        ax.plot(distance_v, height_v, label="V profile", linewidth=1.4)
        ax.set_xlabel("Distance")
        ax.set_ylabel("Z")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.savefig(out_path.with_suffix(".png"), dpi=300)
        self.status.setText(f"剖面已导出：{out_path}")

    def export_stl_current(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条数据。")
            return
        default = Path.cwd() / "results" / f"{record.name}.stl"
        filename, _ = QFileDialog.getSaveFileName(self, "保存STL模型", str(default), "STL (*.stl)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            export_ascii_stl(record.processed_points, out_path)
        finally:
            QApplication.restoreOverrideCursor()
        self.status.setText(f"STL已导出：{out_path}")

    def generate_random_current(self) -> None:
        try:
            lx = float(self.random_lx.text())
            ly = float(self.random_ly.text())
            grid = int(float(self.random_grid.text()))
            amp = float(self.random_amp.text())
        except ValueError:
            QMessageBox.warning(self, "参数错误", "随机面参数必须是数字。")
            return
        if lx <= 0 or ly <= 0 or grid < 12 or amp <= 0:
            QMessageBox.warning(self, "参数错误", "长度、网格数和幅值必须大于0，网格数至少12。")
            return

        points = generate_random_surface(lx, ly, grid, grid, amp, seed=len(self.records) + 42)
        name = f"RandomSurface_{len(self.records) + 1}"
        self.records.append(PointCloudRecord(name, Path(f"{name}.xyz"), points, points.copy()))
        self.current_index = len(self.records) - 1
        self.last_metrics = None
        self.last_jrc_analysis = None
        self.last_area_result = None
        self.last_grasselli_result = None
        self.last_grasselli_points = None
        self.refresh_table()
        self.table.selectRow(self.current_index)
        self.draw_current()
        self.status.setText(f"随机粗糙面已生成：{name}，{len(points)} 点。")

    def export_processed(self) -> None:
        record = self.current_record()
        if record is None:
            QMessageBox.information(self, "没有数据", "请先导入并选择一条数据。")
            return
        default = Path.cwd() / "results" / f"{record.name}_processed.xyz"
        filename, _ = QFileDialog.getSaveFileName(self, "保存处理后点云", str(default), "XYZ (*.xyz);;Text (*.txt)")
        if not filename:
            return
        out_path = Path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(out_path, record.processed_points, fmt="%.8f %.8f %.8f")
        self.status.setText(f"已导出：{out_path}")

    def delete_current(self) -> None:
        if self.current_index is None:
            return
        del self.records[self.current_index]
        self.current_index = min(self.current_index, len(self.records) - 1) if self.records else None
        self.refresh_table()
        if self.current_index is not None:
            self.table.selectRow(self.current_index)
            self.draw_current()
        else:
            for view in (self.view_3d, self.view_top, self.view_front, self.view_left):
                view.clear()

    def clear_workspace(self) -> None:
        self.records.clear()
        self.current_index = None
        self.last_metrics = None
        self.last_jrc_analysis = None
        self.last_area_result = None
        self.last_grasselli_result = None
        self.last_grasselli_points = None
        self.metric_label.setText("JRC: -\nZ2: -\nSq: -")
        self.refresh_table()
        for view in (self.view_3d, self.view_top, self.view_front, self.view_left):
            view.clear()
        self.status.setText("工作台已清空。")

    def draw_current(self) -> None:
        record = self.current_record()
        if record is None:
            return
        points = record.processed_points
        if len(points) == 0:
            return
        step = max(1, len(points) // 25000)
        sample = points[::step]
        x, y, z = sample[:, 0], sample[:, 1], sample[:, 2]

        self.view_3d.ax.clear()
        self.view_3d.ax.scatter(x, y, z, c=z, cmap="viridis", s=1)
        self.view_3d.ax.set_title("三维视图")
        self.view_3d.ax.set_xlabel("X")
        self.view_3d.ax.set_ylabel("Y")
        self.view_3d.ax.set_zlabel("Z")
        self.view_3d.draw_idle()

        self._draw_2d(self.view_top, x, y, z, "X", "Y", "俯视图")
        self._draw_2d(self.view_front, x, z, y, "X", "Z", "前视图")
        self._draw_2d(self.view_left, y, z, x, "Y", "Z", "左视图")

    def _draw_2d(self, view: MplView, a: np.ndarray, b: np.ndarray, color: np.ndarray, xlabel: str, ylabel: str, title: str) -> None:
        view.ax.clear()
        view.ax.scatter(a, b, c=color, cmap="viridis", s=1)
        view.ax.set_title(title)
        view.ax.set_xlabel(xlabel)
        view.ax.set_ylabel(ylabel)
        view.ax.set_aspect("equal", adjustable="box")
        view.draw_idle()


def main() -> None:
    app = QApplication(sys.argv)
    window = PointCloudProcessingEngine()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
