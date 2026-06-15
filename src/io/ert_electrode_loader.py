from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core.constants import REQUIRED_ELECTRODE_COLUMNS
from src.io.common import coerce_numeric, normalize_columns, read_table, require_columns


def load_electrodes(path_or_buffer, filename: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Load electrode coordinates for raw ERT inversion."""
    df = normalize_columns(read_table(path_or_buffer, filename))
    require_columns(df, REQUIRED_ELECTRODE_COLUMNS, "电极坐标数据")
    df = coerce_numeric(df, ["x", "y", "z"])
    df["electrode_id"] = df["electrode_id"].astype(str).str.strip()
    if "survey_line" not in df.columns:
        df["survey_line"] = "default"
    df["survey_line"] = df["survey_line"].fillna("default").astype(str)
    df["source_file"] = filename or getattr(path_or_buffer, "name", str(path_or_buffer))
    q = validate_electrodes(df)
    return df, q


def load_electrodes_file(path: str | Path) -> tuple[pd.DataFrame, dict]:
    return load_electrodes(Path(path), filename=Path(path).name)


def validate_electrodes(df: pd.DataFrame) -> dict:
    duplicate_ids = int(df["electrode_id"].duplicated().sum())
    duplicate_xyz = int(df.duplicated(subset=["x", "y", "z"]).sum())
    missing = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
    warnings = []
    if duplicate_ids:
        warnings.append(f"发现 {duplicate_ids} 个重复电极编号。")
    if duplicate_xyz:
        warnings.append(f"发现 {duplicate_xyz} 个重复电极坐标。")
    if missing:
        warnings.append(f"电极数据存在缺失值：{missing}")
    return {
        "row_count": int(len(df)),
        "electrode_count": int(df["electrode_id"].nunique()),
        "duplicate_ids": duplicate_ids,
        "duplicate_xyz": duplicate_xyz,
        "missing_values": missing,
        "warnings": warnings,
        "messages": ["电极坐标数据检查通过。"] if not warnings else [],
    }

