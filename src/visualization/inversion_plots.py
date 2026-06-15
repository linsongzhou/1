from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def inversion_scatter_3d(model_df: pd.DataFrame, value_column: str, title: str, threshold: float | None = None, max_points: int = 8000) -> go.Figure:
    if model_df is None or model_df.empty or value_column not in model_df:
        return go.Figure(layout=dict(title=title))
    data = model_df.copy()
    if threshold is not None:
        data = data[data[value_column] >= threshold]
    if len(data) > max_points:
        data = data.sample(max_points, random_state=42)
    fig = px.scatter_3d(
        data,
        x="x",
        y="y",
        z="z",
        color=value_column,
        color_continuous_scale="Turbo",
        title=title,
        labels={"x": "X / m", "y": "Y / m", "z": "高程 / m", value_column: value_column},
    )
    fig.update_traces(marker=dict(size=3, opacity=0.45))
    fig.update_layout(scene=dict(aspectmode="data"), height=720, margin=dict(l=0, r=0, t=70, b=0))
    return fig

