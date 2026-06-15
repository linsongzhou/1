from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.core.constants import REQUIRED_ERT_COLUMNS
from src.io.common import coerce_numeric, normalize_columns, read_table, require_columns
from src.preprocessing.validators import validate_ert


def load_ert(path_or_buffer, filename: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Load 3D inverted resistivity point data.

    Extension points kept for VTK, XYZ, RES3DINV parser, time-lapse ERT comparison,
    and external inversion command-line integration.
    """
    df = normalize_columns(read_table(path_or_buffer, filename))
    require_columns(df, REQUIRED_ERT_COLUMNS, "高密度电法数据")
    numeric = [
        "x",
        "y",
        "z",
        "resistivity_ohm_m",
        "sensitivity",
        "inversion_error",
        "time_step",
    ]
    df = coerce_numeric(df, numeric)
    if "sensitivity" not in df.columns:
        df["sensitivity"] = 1.0
    df["sensitivity"] = df["sensitivity"].fillna(1.0).clip(0, 1)
    if "inversion_error" not in df.columns:
        df["inversion_error"] = 0.08
    df["inversion_error"] = df["inversion_error"].fillna(0.08).clip(lower=0)
    if "quality_flag" not in df.columns:
        df["quality_flag"] = "unchecked"
    df["log_resistivity"] = np.log10(df["resistivity_ohm_m"].where(df["resistivity_ohm_m"] > 0))
    df["source_file"] = filename or getattr(path_or_buffer, "name", str(path_or_buffer))
    quality = validate_ert(df)
    return df, quality


def load_ert_file(path: str | Path) -> tuple[pd.DataFrame, dict]:
    return load_ert(Path(path), filename=Path(path).name)


def load_vtk_placeholder(path: str | Path) -> pd.DataFrame:
    raise NotImplementedError("VTK 导入接口已预留，V1.0 演示版暂未启用。")


def load_res3dinv_placeholder(path: str | Path) -> pd.DataFrame:
    raise NotImplementedError("RES3DINV 结果解析接口已预留，V1.0 演示版暂未启用。")

