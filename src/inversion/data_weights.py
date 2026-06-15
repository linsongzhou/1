from __future__ import annotations

import numpy as np
import pandas as pd


def apparent_resistivity_to_log_data(measurements: pd.DataFrame, floor: float = 1.0) -> np.ndarray:
    """Return log apparent resistivity data with positivity protection."""
    rhoa = pd.to_numeric(measurements["apparent_resistivity_ohm_m"], errors="coerce").to_numpy(float)
    if np.isnan(rhoa).any():
        current = np.maximum(np.abs(measurements["current_a"].to_numpy(float)), 1e-12)
        voltage = np.abs(measurements["voltage_v"].to_numpy(float))
        rhoa = np.where(np.isfinite(rhoa), rhoa, voltage / current)
    return np.log(np.maximum(rhoa, floor))


def log_model_to_resistivity(m: np.ndarray) -> np.ndarray:
    return np.exp(np.asarray(m, dtype=float))


def resistivity_to_log_model(resistivity: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    return np.log(np.maximum(np.asarray(resistivity, dtype=float), floor))


def build_data_weights(measurements: pd.DataFrame, floor: float = 1e-3) -> np.ndarray:
    rhoa = np.maximum(pd.to_numeric(measurements["apparent_resistivity_ohm_m"], errors="coerce").fillna(1.0).to_numpy(float), 1.0)
    current = np.maximum(np.abs(measurements["current_a"].to_numpy(float)), 1e-12)
    voltage = np.maximum(np.abs(measurements["voltage_v"].to_numpy(float)), floor)
    std_v = np.maximum(measurements.get("effective_std", measurements.get("std")).to_numpy(float), floor)
    rel = np.clip(std_v / voltage, 0.01, 2.0)
    std_log_rhoa = np.maximum(rel * rhoa / rhoa, 0.02)
    return 1.0 / std_log_rhoa

