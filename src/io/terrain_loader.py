from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core.constants import REQUIRED_TERRAIN_COLUMNS
from src.io.common import coerce_numeric, normalize_columns, read_table, require_columns
from src.preprocessing.validators import validate_terrain


def load_terrain(path_or_buffer, filename: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Load DEM sampled points or terrain point cloud."""
    df = normalize_columns(read_table(path_or_buffer, filename))
    require_columns(df, REQUIRED_TERRAIN_COLUMNS, "地形数据")
    df = coerce_numeric(df, REQUIRED_TERRAIN_COLUMNS)
    df["source_file"] = filename or getattr(path_or_buffer, "name", str(path_or_buffer))
    quality = validate_terrain(df)
    return df, quality


def load_terrain_file(path: str | Path) -> tuple[pd.DataFrame, dict]:
    return load_terrain(Path(path), filename=Path(path).name)

