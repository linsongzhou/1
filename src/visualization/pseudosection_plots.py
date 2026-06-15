from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_pseudosection(measurements: pd.DataFrame, value_column: str = "apparent_resistivity_ohm_m", title: str | None = None) -> go.Figure:
    if measurements is None or measurements.empty or value_column not in measurements:
        return go.Figure(layout=dict(title=title or "电法伪剖面"))
    x_col = "pseudo_x" if "pseudo_x" in measurements.columns else measurements.index
    y_col = "pseudo_depth" if "pseudo_depth" in measurements.columns else value_column
    fig = px.scatter(
        measurements,
        x=x_col,
        y=y_col,
        color=value_column,
        color_continuous_scale="Turbo",
        title=title or f"{value_column} 伪剖面",
        labels={"pseudo_x": "伪剖面水平位置 / m", "pseudo_depth": "伪深度 / m", value_column: value_column},
    )
    fig.update_yaxes(autorange="reversed")
    return fig

