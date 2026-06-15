from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.core.constants import REQUIRED_ERT_MEASUREMENT_COLUMNS
from src.io.common import coerce_numeric, normalize_columns, read_table, require_columns


def load_ert_measurements(
    path_or_buffer,
    electrodes: pd.DataFrame | None = None,
    filename: str | None = None,
    settings: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load and clean raw four-electrode DC measurements."""
    df = normalize_columns(read_table(path_or_buffer, filename))
    require_columns(df, REQUIRED_ERT_MEASUREMENT_COLUMNS, "电法原始观测数据")
    numeric = ["current_a", "voltage_v", "apparent_resistivity_ohm_m", "std", "time_step"]
    df = coerce_numeric(df, numeric)
    for col in ["measurement_id", "a_id", "b_id", "m_id", "n_id"]:
        df[col] = df[col].astype(str).str.strip()
    if "quality_flag" not in df.columns:
        df["quality_flag"] = "unchecked"
    if "time_step" not in df.columns:
        df["time_step"] = 0
    if "apparent_resistivity_ohm_m" not in df.columns:
        df["apparent_resistivity_ohm_m"] = np.nan
    df["source_file"] = filename or getattr(path_or_buffer, "name", str(path_or_buffer))
    df, assumptions = apply_error_model(df, settings)
    q = validate_measurements(df, electrodes)
    q["assumptions"] = assumptions
    return df, q


def load_ert_measurements_file(
    path: str | Path,
    electrodes: pd.DataFrame | None = None,
    settings: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict]:
    return load_ert_measurements(Path(path), electrodes=electrodes, filename=Path(path).name, settings=settings)


def apply_error_model(df: pd.DataFrame, settings: dict[str, Any] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Build an effective data uncertainty column when std is missing."""
    out = df.copy()
    data_settings = (settings or {}).get("data", settings or {})
    rel = float(data_settings.get("relative_error", 0.05))
    floor = float(data_settings.get("voltage_floor", 1e-4))
    assumptions = []
    if "std" not in out.columns or out["std"].isna().all():
        out["std"] = np.nan
    missing_std = out["std"].isna() | (out["std"] <= 0)
    if missing_std.any():
        out.loc[missing_std, "std"] = np.abs(out.loc[missing_std, "voltage_v"]) * rel + floor
        assumptions.append(f"缺少或无效 std 的观测采用误差模型：std = |V| * {rel:g} + {floor:g} V。")
    out["effective_std"] = out["std"].clip(lower=floor)
    return out, assumptions


def validate_measurements(df: pd.DataFrame, electrodes: pd.DataFrame | None = None) -> dict:
    warnings: list[str] = []
    missing = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
    duplicate_quad = int(df.duplicated(subset=["a_id", "b_id", "m_id", "n_id"]).sum())
    zero_current = int((df["current_a"] == 0).sum())
    zero_voltage = int((df["voltage_v"] == 0).sum())
    negative_rhoa = int((df["apparent_resistivity_ohm_m"] < 0).sum())
    extreme_current = int((df["current_a"].abs() > df["current_a"].abs().quantile(0.99) * 3).sum()) if len(df) > 10 else 0
    if duplicate_quad:
        warnings.append(f"发现 {duplicate_quad} 条重复四极装置观测。")
    if zero_current:
        warnings.append(f"存在 {zero_current} 条零电流观测，反演前应剔除。")
    if zero_voltage:
        warnings.append(f"存在 {zero_voltage} 条零电压观测，反演前应复核。")
    if negative_rhoa:
        warnings.append(f"存在 {negative_rhoa} 条负视电阻率，默认不用于对数反演。")
    if extreme_current:
        warnings.append(f"存在 {extreme_current} 条疑似异常电流观测。")
    missing_electrodes: list[str] = []
    if electrodes is not None and not electrodes.empty:
        valid_ids = set(electrodes["electrode_id"].astype(str))
        used = set(df[["a_id", "b_id", "m_id", "n_id"]].to_numpy().ravel().astype(str))
        missing_electrodes = sorted(used - valid_ids)
        if missing_electrodes:
            warnings.append(f"观测数据引用了不存在的电极编号：{missing_electrodes[:10]}")
    return {
        "row_count": int(len(df)),
        "measurement_count": int(df["measurement_id"].nunique()),
        "duplicate_quadrupoles": duplicate_quad,
        "zero_current_count": zero_current,
        "zero_voltage_count": zero_voltage,
        "negative_apparent_resistivity_count": negative_rhoa,
        "missing_electrodes": missing_electrodes,
        "missing_values": missing,
        "warnings": warnings,
        "messages": ["电法原始观测数据检查通过。"] if not warnings else [],
    }


def filter_measurements_by_quality(df: pd.DataFrame, allowed_flags: list[str] | None = None) -> pd.DataFrame:
    if allowed_flags is None:
        allowed_flags = ["good", "demo", "forward_demo", "unchecked"]
    out = df[df["quality_flag"].astype(str).isin(allowed_flags)].copy()
    out = out[(out["current_a"] != 0) & (out["effective_std"] > 0)]
    out = out[(out["apparent_resistivity_ohm_m"].isna()) | (out["apparent_resistivity_ohm_m"] > 0)]
    return out.reset_index(drop=True)

