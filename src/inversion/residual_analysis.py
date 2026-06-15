from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.interpolation import idw_interpolate


def build_residual_table(survey, observed_log: np.ndarray, predicted_log: np.ndarray) -> pd.DataFrame:
    out = survey.measurements.copy()
    out["observed_log_data"] = observed_log
    out["predicted_log_data"] = predicted_log
    out["log_residual"] = predicted_log - observed_log
    out["absolute_log_residual"] = np.abs(out["log_residual"])
    out["residual_level"] = pd.cut(
        out["absolute_log_residual"],
        bins=[-np.inf, 0.08, 0.18, np.inf],
        labels=["低", "中", "高"],
    ).astype(str)
    return out


def residual_field_to_mesh(mesh, residual_table: pd.DataFrame) -> np.ndarray:
    if residual_table is None or residual_table.empty:
        return np.zeros(mesh.n_cells)
    source = residual_table[["pseudo_x", "pseudo_y", "pseudo_z"]].to_numpy(float)
    values = residual_table["absolute_log_residual"].to_numpy(float)
    interp, _, _ = idw_interpolate(source, values, mesh.cell_centers, k=8, power=2, max_distance=None, fill_value=float(np.nanmedian(values)))
    scale = max(np.nanpercentile(interp, 95), 1e-9)
    return np.clip(interp / scale, 0, 1)


def high_residual_zones(residual_table: pd.DataFrame, threshold: float = 0.18) -> pd.DataFrame:
    if residual_table.empty:
        return residual_table
    out = residual_table[residual_table["absolute_log_residual"] >= threshold].copy()
    out["recommended_action"] = "复核该装置电极接触、电流电压记录和局部三维异常解释。"
    return out.sort_values("absolute_log_residual", ascending=False)

