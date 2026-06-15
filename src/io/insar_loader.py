from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core.constants import REQUIRED_INSAR_COLUMNS
from src.io.common import coerce_numeric, normalize_columns, read_table, require_columns
from src.preprocessing.validators import validate_insar


def load_insar(path_or_buffer, filename: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Load and standardize InSAR deformation points."""
    df = normalize_columns(read_table(path_or_buffer, filename))
    require_columns(df, REQUIRED_INSAR_COLUMNS, "InSAR 数据")
    numeric = [
        "x",
        "y",
        "elevation",
        "velocity_mm_year",
        "cumulative_displacement_mm",
        "coherence",
        "los_displacement_mm",
    ]
    df = coerce_numeric(df, numeric)
    df["point_id"] = df["point_id"].astype(str)
    if "quality_flag" not in df.columns:
        df["quality_flag"] = "unchecked"
    df["source_file"] = filename or getattr(path_or_buffer, "name", str(path_or_buffer))
    quality = validate_insar(df)
    return df, quality


def load_insar_file(path: str | Path) -> tuple[pd.DataFrame, dict]:
    return load_insar(Path(path), filename=Path(path).name)

