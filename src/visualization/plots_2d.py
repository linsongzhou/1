from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.interpolate import griddata


SLICE_STYLE = {
    "resistivity_ohm_m": {"label": "电阻率 / ohm·m", "title": "电阻率水平切片", "colorscale": "Viridis"},
    "fusion_anomaly_probability": {"label": "融合异常概率", "title": "融合异常概率水平切片", "colorscale": "YlOrRd"},
    "uncertainty_index": {"label": "不确定性指数", "title": "不确定性水平切片", "colorscale": "Magma"},
    "conflict_index": {"label": "冲突指数", "title": "冲突指数水平切片", "colorscale": "Plasma"},
}


def insar_plan_map(insar: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        insar,
        x="x",
        y="y",
        color="velocity_mm_year",
        color_continuous_scale="RdBu",
        title="InSAR 形变速率平面分布",
        labels={"x": "X / m", "y": "Y / m", "velocity_mm_year": "形变速率 mm/a"},
        hover_data=["point_id", "coherence", "cumulative_displacement_mm"],
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def ert_plan_map(ert: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        ert,
        x="x",
        y="y",
        color="resistivity_ohm_m",
        color_continuous_scale="Viridis",
        title="高密度电法电阻率平面投影",
        labels={"x": "X / m", "y": "Y / m", "resistivity_ohm_m": "电阻率 ohm·m"},
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def histogram(df: pd.DataFrame, column: str, title: str, unit_label: str = "") -> go.Figure:
    fig = px.histogram(df, x=column, nbins=40, title=title, labels={column: unit_label or column})
    fig.update_layout(yaxis_title="频数")
    return fig


def lithology_bar(boreholes: pd.DataFrame) -> go.Figure:
    counts = boreholes["lithology"].value_counts().reset_index()
    counts.columns = ["lithology", "count"]
    return px.bar(counts, x="lithology", y="count", title="岩性类别统计", labels={"lithology": "岩性", "count": "分层数量"})


def horizontal_slice_subset(model: pd.DataFrame, z_value: float, tolerance: float | None = None) -> pd.DataFrame:
    """Return model cells inside a horizontal slice window."""
    if model is None or model.empty:
        return pd.DataFrame()
    z_span = float(model["z"].max() - model["z"].min())
    dz = tolerance if tolerance is not None else max(z_span / 60.0, 1.0)
    subset = model[(model["z"] >= z_value - dz) & (model["z"] <= z_value + dz)].copy()
    return subset.replace([np.inf, -np.inf], np.nan)


def slice_summary(subset: pd.DataFrame, value_column: str) -> dict[str, float | int | None]:
    """Calculate compact metrics for the selected horizontal slice."""
    if subset is None or subset.empty or value_column not in subset:
        return {"count": 0, "min": None, "mean": None, "max": None}
    values = pd.to_numeric(subset[value_column], errors="coerce").dropna()
    if values.empty:
        return {"count": int(len(subset)), "min": None, "mean": None, "max": None}
    return {
        "count": int(len(subset)),
        "min": float(values.min()),
        "mean": float(values.mean()),
        "max": float(values.max()),
    }


def model_slice(
    model: pd.DataFrame,
    value_column: str,
    z_value: float,
    tolerance: float | None = None,
    *,
    boreholes: pd.DataFrame | None = None,
    recommendations: pd.DataFrame | None = None,
    opacity: float = 0.92,
    show_points: bool = False,
    show_contours: bool = True,
    grid_resolution: int = 120,
) -> go.Figure:
    """Render a polished horizontal slice as interpolated heatmap plus overlays."""
    subset = horizontal_slice_subset(model, z_value, tolerance)
    style = SLICE_STYLE.get(value_column, {"label": value_column, "title": value_column, "colorscale": "Turbo"})
    title = f"{style['title']}，高程 {z_value:.1f} m"
    if subset.empty or value_column not in subset:
        return _empty_slice_figure(title)
    values = pd.to_numeric(subset[value_column], errors="coerce")
    valid = subset.loc[values.notna(), ["x", "y"]].copy()
    valid[value_column] = values[values.notna()].to_numpy(float)
    if len(valid) < 3:
        return _point_slice_figure(valid, value_column, title, style)

    grid_x, grid_y, grid_z = _interpolate_slice(valid, value_column, grid_resolution)
    fig = go.Figure()
    if grid_z is not None and np.isfinite(grid_z).any():
        fig.add_trace(
            go.Heatmap(
                x=grid_x,
                y=grid_y,
                z=grid_z,
                colorscale=style["colorscale"],
                colorbar=dict(title=style["label"], len=0.78),
                opacity=max(0.1, min(opacity, 1.0)),
                hovertemplate="X=%{x:.1f} m<br>Y=%{y:.1f} m<br>" + style["label"] + "=%{z:.3g}<extra></extra>",
                name="插值切片",
            )
        )
        if show_contours:
            fig.add_trace(
                go.Contour(
                    x=grid_x,
                    y=grid_y,
                    z=grid_z,
                    contours=dict(coloring="none", showlabels=True, labelfont=dict(size=10, color="#22313f")),
                    line=dict(width=1, color="rgba(30, 45, 60, 0.55)"),
                    showscale=False,
                    hoverinfo="skip",
                    name="等值线",
                )
            )
    else:
        fig = _point_slice_figure(valid, value_column, title, style)

    if show_points:
        fig.add_trace(
            go.Scatter(
                x=valid["x"],
                y=valid["y"],
                mode="markers",
                marker=dict(size=5, color="rgba(20,20,20,0.45)", line=dict(width=0)),
                name="体素采样点",
                hovertemplate="X=%{x:.1f} m<br>Y=%{y:.1f} m<extra></extra>",
            )
        )
    _add_borehole_overlay(fig, boreholes)
    _add_recommendation_overlay(fig, recommendations)
    _style_plan_figure(fig, title)
    return fig


def confidence_comparison(model: pd.DataFrame) -> go.Figure:
    means = pd.DataFrame(
        {
            "数据源": ["钻孔", "电法", "InSAR"],
            "平均可信度": [
                model.get("borehole_confidence", pd.Series(0)).mean(),
                model.get("ert_confidence", pd.Series(0)).mean(),
                model.get("insar_confidence", pd.Series(0)).mean(),
            ],
        }
    )
    return px.bar(means, x="数据源", y="平均可信度", title="不同数据源空间可信度对比", range_y=[0, 1])


def recommendation_priority_chart(recs: pd.DataFrame) -> go.Figure:
    if recs.empty:
        return go.Figure(layout=dict(title="推荐钻孔优先级统计"))
    return px.bar(
        recs,
        x="priority",
        y="priority_score",
        color="uncertainty_score",
        title="推荐补充钻孔优先级",
        labels={"priority": "优先级", "priority_score": "综合评分", "uncertainty_score": "不确定性"},
    )


def _interpolate_slice(valid: pd.DataFrame, value_column: str, grid_resolution: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    resolution = int(np.clip(grid_resolution, 40, 240))
    x = valid["x"].to_numpy(float)
    y = valid["y"].to_numpy(float)
    z = valid[value_column].to_numpy(float)
    xi = np.linspace(float(np.min(x)), float(np.max(x)), resolution)
    yi = np.linspace(float(np.min(y)), float(np.max(y)), resolution)
    grid_xx, grid_yy = np.meshgrid(xi, yi)
    try:
        grid_z = griddata((x, y), z, (grid_xx, grid_yy), method="linear")
        nearest = griddata((x, y), z, (grid_xx, grid_yy), method="nearest")
        grid_z = np.where(np.isfinite(grid_z), grid_z, nearest)
        return xi, yi, grid_z
    except Exception:
        return xi, yi, None


def _point_slice_figure(valid: pd.DataFrame, value_column: str, title: str, style: dict[str, str]) -> go.Figure:
    fig = px.scatter(
        valid,
        x="x",
        y="y",
        color=value_column,
        color_continuous_scale=style["colorscale"],
        title=title,
        labels={"x": "X / m", "y": "Y / m", value_column: style["label"]},
    )
    fig.update_traces(marker=dict(size=9, opacity=0.88, line=dict(width=0.5, color="white")))
    _style_plan_figure(fig, title)
    return fig


def _empty_slice_figure(title: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(title=f"{title}：当前高程附近无可用体素", xaxis_title="X / m", yaxis_title="Y / m")
    return fig


def _add_borehole_overlay(fig: go.Figure, boreholes: pd.DataFrame | None) -> None:
    if boreholes is None or boreholes.empty:
        return
    plot_df = boreholes.drop_duplicates("borehole_id").copy()
    if not {"x", "y", "borehole_id"}.issubset(plot_df.columns):
        return
    fig.add_trace(
        go.Scatter(
            x=plot_df["x"],
            y=plot_df["y"],
            mode="markers+text",
            text=plot_df["borehole_id"],
            textposition="top center",
            marker=dict(symbol="diamond", size=12, color="#111827", line=dict(width=1.5, color="white")),
            name="钻孔",
            hovertemplate="钻孔 %{text}<br>X=%{x:.1f} m<br>Y=%{y:.1f} m<extra></extra>",
        )
    )


def _add_recommendation_overlay(fig: go.Figure, recommendations: pd.DataFrame | None) -> None:
    if recommendations is None or recommendations.empty or not {"x", "y"}.issubset(recommendations.columns):
        return
    text = recommendations.get("priority", pd.Series(range(1, len(recommendations) + 1), index=recommendations.index))
    fig.add_trace(
        go.Scatter(
            x=recommendations["x"],
            y=recommendations["y"],
            mode="markers+text",
            text=text.astype(str),
            textposition="bottom center",
            marker=dict(symbol="star", size=15, color="#f59e0b", line=dict(width=1.5, color="#7c2d12")),
            name="推荐补充钻孔",
            hovertemplate="推荐孔 %{text}<br>X=%{x:.1f} m<br>Y=%{y:.1f} m<extra></extra>",
        )
    )


def _style_plan_figure(fig: go.Figure, title: str) -> None:
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        xaxis_title="X / m",
        yaxis_title="Y / m",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=12, r=12, t=62, b=12),
        paper_bgcolor="white",
        plot_bgcolor="#f8fafc",
        hovermode="closest",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.25)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.25)", zeroline=False, scaleanchor="x", scaleratio=1)
