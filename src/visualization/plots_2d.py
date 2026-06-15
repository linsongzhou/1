from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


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
        labels={"x": "X / m", "y": "Y / m", "resistivity_ohm_m": "电阻率 Ω·m"},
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


def model_slice(model: pd.DataFrame, value_column: str, z_value: float, tolerance: float | None = None) -> go.Figure:
    dz = tolerance or max((model["z"].max() - model["z"].min()) / 60, 1.0)
    subset = model[(model["z"] >= z_value - dz) & (model["z"] <= z_value + dz)].copy()
    if subset.empty:
        subset = model.iloc[0:0].copy()
    fig = px.scatter(
        subset,
        x="x",
        y="y",
        color=value_column,
        color_continuous_scale="Turbo",
        title=f"{value_column} 水平切片，高程 {z_value:.1f} m",
        labels={"x": "X / m", "y": "Y / m", value_column: value_column},
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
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

