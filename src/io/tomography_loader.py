from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.io.common import coerce_numeric, normalize_columns, read_table, require_columns
from src.tomography.geometry import dataframe_to_xyz, fit_profile_transform
from src.tomography.models import TomographySurvey


POINT_COLUMNS = ["point_id", "x", "y", "z"]
TRAVEL_TIME_COLUMNS = ["measurement_id", "source_id", "receiver_id", "travel_time_s"]


def load_tomography_points(path_or_buffer, filename: str | None = None, dataset_name: str = "层析成像测点") -> tuple[pd.DataFrame, dict]:
    """Load tomography source or receiver point table."""
    df = normalize_columns(read_table(path_or_buffer, filename))
    require_columns(df, POINT_COLUMNS, dataset_name)
    df = coerce_numeric(df, ["x", "y", "z"])
    df["point_id"] = df["point_id"].astype(str).str.strip()
    quality = _point_quality(df, dataset_name)
    return df, quality


def load_tomography_travel_times(
    path_or_buffer,
    sources: pd.DataFrame,
    receivers: pd.DataFrame,
    filename: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load travel-time observations and validate source/receiver mapping."""
    df = normalize_columns(read_table(path_or_buffer, filename))
    require_columns(df, TRAVEL_TIME_COLUMNS, "层析成像走时数据")
    df = coerce_numeric(df, ["travel_time_s", "std"])
    df["measurement_id"] = df["measurement_id"].astype(str).str.strip()
    df["source_id"] = df["source_id"].astype(str).str.strip()
    df["receiver_id"] = df["receiver_id"].astype(str).str.strip()
    if "std" not in df.columns:
        df["std"] = np.maximum(df["travel_time_s"].abs() * 0.02, 0.0005)
    else:
        df["std"] = df["std"].fillna(np.maximum(df["travel_time_s"].abs() * 0.02, 0.0005))
    quality = _travel_time_quality(df, sources, receivers)
    return df, quality


def load_tomography_points_file(path: str | Path, dataset_name: str = "层析成像测点") -> tuple[pd.DataFrame, dict]:
    return load_tomography_points(Path(path), filename=Path(path).name, dataset_name=dataset_name)


def load_tomography_travel_times_file(
    path: str | Path,
    sources: pd.DataFrame,
    receivers: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    return load_tomography_travel_times(Path(path), sources=sources, receivers=receivers, filename=Path(path).name)


def build_tomography_survey(sources: pd.DataFrame, receivers: pd.DataFrame, travel_times: pd.DataFrame) -> TomographySurvey:
    """Create a mapped survey object from validated tables."""
    transform = fit_profile_transform(sources, receivers)
    source_profile = transform.project(dataframe_to_xyz(sources))
    receiver_profile = transform.project(dataframe_to_xyz(receivers))
    source_map = {pid: i for i, pid in enumerate(sources["point_id"].astype(str))}
    receiver_map = {pid: i for i, pid in enumerate(receivers["point_id"].astype(str))}
    source_index = travel_times["source_id"].astype(str).map(source_map)
    receiver_index = travel_times["receiver_id"].astype(str).map(receiver_map)
    if source_index.isna().any() or receiver_index.isna().any():
        raise ValueError("层析成像走时数据存在无法匹配的 source_id 或 receiver_id。")
    return TomographySurvey(
        sources=sources.copy(),
        receivers=receivers.copy(),
        travel_times=travel_times.copy(),
        source_profile=source_profile,
        receiver_profile=receiver_profile,
        source_index=source_index.to_numpy(int),
        receiver_index=receiver_index.to_numpy(int),
        std=travel_times["std"].to_numpy(float),
    )


def _point_quality(df: pd.DataFrame, dataset_name: str) -> dict:
    warnings: list[str] = []
    messages = [f"{dataset_name} 数量：{len(df)}"]
    missing = df[POINT_COLUMNS].isna().sum().to_dict()
    duplicates = int(df["point_id"].duplicated().sum())
    if duplicates:
        warnings.append(f"{dataset_name} 存在重复 point_id：{duplicates} 个。")
    if any(missing.values()):
        warnings.append(f"{dataset_name} 存在缺失值：{missing}")
    return {"messages": messages, "warnings": warnings, "missing_values": missing}


def _travel_time_quality(df: pd.DataFrame, sources: pd.DataFrame, receivers: pd.DataFrame) -> dict:
    warnings: list[str] = []
    messages = [f"走时观测数量：{len(df)}"]
    source_ids = set(sources["point_id"].astype(str))
    receiver_ids = set(receivers["point_id"].astype(str))
    missing_sources = sorted(set(df["source_id"].astype(str)) - source_ids)
    missing_receivers = sorted(set(df["receiver_id"].astype(str)) - receiver_ids)
    if missing_sources:
        warnings.append(f"存在未定义震源点：{', '.join(missing_sources[:8])}")
    if missing_receivers:
        warnings.append(f"存在未定义接收点：{', '.join(missing_receivers[:8])}")
    duplicated = int(df[["source_id", "receiver_id"]].duplicated().sum())
    if duplicated:
        warnings.append(f"存在重复射线路径：{duplicated} 条。")
    if (df["travel_time_s"] <= 0).any():
        warnings.append("存在非正走时，已在反演前建议剔除。")
    if (df["std"] <= 0).any():
        warnings.append("存在非正标准差，已使用默认误差下限。")
        df.loc[df["std"] <= 0, "std"] = 0.0005
    assumptions = ["若 std 缺失，默认采用 2% 相对误差和 0.5 ms 误差下限。"]
    return {"messages": messages, "warnings": warnings, "assumptions": assumptions}
