from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def extract_section(
    model: pd.DataFrame,
    start: tuple[float, float],
    end: tuple[float, float],
    width: float,
    sample_spacing: float,
) -> pd.DataFrame:
    """Extract voxels within a buffered vertical section."""
    if model is None or model.empty:
        return pd.DataFrame()
    sx, sy = start
    ex, ey = end
    direction = np.array([ex - sx, ey - sy], dtype=float)
    length = float(np.linalg.norm(direction))
    if length < 1e-9:
        raise ValueError("剖面起点和终点不能相同。")
    unit = direction / length
    xy = model[["x", "y"]].to_numpy(float) - np.array([sx, sy])
    station = xy @ unit
    perpendicular = np.abs(xy[:, 0] * unit[1] - xy[:, 1] * unit[0])
    mask = (station >= -sample_spacing) & (station <= length + sample_spacing) & (perpendicular <= width / 2)
    section = model.loc[mask].copy()
    section["section_distance"] = station[mask]
    section["section_offset"] = perpendicular[mask]
    return section.sort_values(["section_distance", "z"])


def plot_section(section: pd.DataFrame, value_column: str, title: str) -> go.Figure:
    if section.empty:
        return go.Figure(layout=dict(title=title))
    fig = px.scatter(
        section,
        x="section_distance",
        y="z",
        color=value_column,
        color_continuous_scale="Turbo",
        title=title,
        labels={"section_distance": "剖面距离 / m", "z": "高程 / m", value_column: value_column},
    )
    fig.update_traces(marker=dict(size=7))
    return fig


def project_boreholes_to_section(
    boreholes: pd.DataFrame | None,
    start: tuple[float, float],
    end: tuple[float, float],
    width: float,
) -> pd.DataFrame:
    if boreholes is None or boreholes.empty:
        return pd.DataFrame()
    sx, sy = start
    ex, ey = end
    direction = np.array([ex - sx, ey - sy], dtype=float)
    length = float(np.linalg.norm(direction))
    unit = direction / max(length, 1e-9)
    rows = []
    for row in boreholes.itertuples():
        rel = np.array([row.x - sx, row.y - sy], dtype=float)
        station = float(rel @ unit)
        offset = float(abs(rel[0] * unit[1] - rel[1] * unit[0]))
        if -1 <= station <= length + 1 and offset <= width / 2:
            rows.append({**row._asdict(), "section_distance": station, "section_offset": offset})
    return pd.DataFrame(rows)


def save_section_csv(section: pd.DataFrame, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    section.to_csv(target, index=False, encoding="utf-8-sig")
    return target

