from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core.constants import REQUIRED_BOREHOLE_COLUMNS
from src.io.common import coerce_numeric, normalize_columns, read_table, require_columns
from src.preprocessing.validators import validate_boreholes


def load_boreholes(path_or_buffer, filename: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Load borehole interval table and calculate interval elevations."""
    df = normalize_columns(read_table(path_or_buffer, filename))
    require_columns(df, REQUIRED_BOREHOLE_COLUMNS, "钻孔数据")
    numeric = [
        "x",
        "y",
        "collar_elevation",
        "top_depth",
        "bottom_depth",
        "water_level_depth",
        "core_recovery",
        "rqd",
        "fracture_level",
    ]
    df = coerce_numeric(df, numeric)
    df["borehole_id"] = df["borehole_id"].astype(str)
    df["lithology"] = df["lithology"].astype(str).str.strip()
    df["top_elevation"] = df["collar_elevation"] - df["top_depth"]
    df["bottom_elevation"] = df["collar_elevation"] - df["bottom_depth"]
    if "description" not in df.columns:
        df["description"] = ""
    df["source_file"] = filename or getattr(path_or_buffer, "name", str(path_or_buffer))
    quality = validate_boreholes(df)
    return df, quality


def load_boreholes_file(path: str | Path) -> tuple[pd.DataFrame, dict]:
    return load_boreholes(Path(path), filename=Path(path).name)

