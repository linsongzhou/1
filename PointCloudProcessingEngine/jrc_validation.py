from __future__ import annotations

import numpy as np

from .jrc_models import JRCGrid


def make_grid_from_function(
    func,
    length_x: float = 100.0,
    length_y: float = 100.0,
    nx: int = 101,
    ny: int = 101,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    unit: str = "mm",
) -> JRCGrid:
    x0, x1 = xlim if xlim is not None else (0.0, length_x)
    y0, y1 = ylim if ylim is not None else (0.0, length_y)
    x = np.linspace(float(x0), float(x1), nx)
    y = np.linspace(float(y0), float(y1), ny)
    xx, yy = np.meshgrid(x, y)
    z = np.asarray(func(xx, yy), dtype=float)
    valid_mask = np.isfinite(z)
    return JRCGrid(z=z, x=x, y=y, valid_mask=valid_mask, dx=float(x[1] - x[0]), dy=float(y[1] - y[0]), lateral_unit=unit, height_unit=unit)


def plane_surface(
    a: float = 0.0,
    b: float = 0.0,
    slope_x: float | None = None,
    slope_y: float | None = None,
    **kwargs,
) -> JRCGrid:
    if slope_x is not None:
        a = slope_x
    if slope_y is not None:
        b = slope_y
    return make_grid_from_function(lambda x, y: a * x + b * y, **kwargs)


def sinusoidal_groove_surface(amplitude: float = 1.0, wavelength: float = 20.0, angle_deg: float = 0.0, **kwargs) -> JRCGrid:
    angle = np.deg2rad(angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    return make_grid_from_function(lambda x, y: amplitude * np.sin(2.0 * np.pi * (x * c + y * s) / wavelength), **kwargs)


def sawtooth_surface(amplitude: float = 1.0, wavelength: float = 20.0, angle_deg: float = 0.0, **kwargs) -> JRCGrid:
    angle = np.deg2rad(angle_deg)
    c, s = np.cos(angle), np.sin(angle)

    def func(x, y):
        phase = ((x * c + y * s) / wavelength) % 1.0
        return amplitude * (2.0 * phase - 1.0)

    return make_grid_from_function(func, **kwargs)


def gaussian_random_surface(seed: int = 42, amplitude: float = 1.0, **kwargs) -> JRCGrid:
    rng = np.random.default_rng(seed)

    def func(x, y):
        noise = rng.normal(0.0, 1.0, size=x.shape)
        return noise / max(np.std(noise), 1e-12) * amplitude

    return make_grid_from_function(func, **kwargs)


def grid_to_points(surface: JRCGrid) -> np.ndarray:
    xx, yy = np.meshgrid(surface.x, surface.y)
    mask = surface.valid_mask & np.isfinite(surface.z)
    return np.column_stack([xx[mask], yy[mask], surface.z[mask]])


def rotate_points_xy(points: np.ndarray, angle_deg: float) -> np.ndarray:
    theta = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=float)
    out = np.asarray(points, dtype=float).copy()
    center = np.mean(out[:, :2], axis=0)
    out[:, :2] = (out[:, :2] - center) @ rot.T + center
    return out
