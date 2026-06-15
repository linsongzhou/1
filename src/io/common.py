from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def read_table(path_or_buffer, filename: str | None = None) -> pd.DataFrame:
    """Read CSV/XLSX from a file path or Streamlit uploaded file."""
    name = filename or getattr(path_or_buffer, "name", None) or str(path_or_buffer)
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path_or_buffer)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path_or_buffer)
    raise ValueError("仅支持 CSV、XLSX 或 XLS 文件。")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def require_columns(df: pd.DataFrame, required: Iterable[str], dataset_name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name} 缺少必要字段：{', '.join(missing)}")


def coerce_numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out

