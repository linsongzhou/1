from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.tomography.models import TomographyResult


def tomography_velocity_section(result: TomographyResult, value_column: str = "velocity_m_s") -> go.Figure:
    df = result.model_dataframe.copy()
    title_map = {
        "velocity_m_s": "层析速度剖面",
        "ray_coverage": "射线覆盖度剖面",
        "insar_activity_prior": "InSAR 活动性先验剖面",
        "borehole_prior_weight": "钻孔先验权重剖面",
    }
    fig = px.scatter(
        df,
        x="profile_distance_m",
        y="z",
        color=value_column,
        color_continuous_scale="Turbo" if value_column == "velocity_m_s" else "Viridis",
        title=title_map.get(value_column, value_column),
        labels={"profile_distance_m": "剖面距离 / m", "z": "高程 / m", value_column: value_column},
    )
    fig.update_traces(marker=dict(size=8, opacity=0.88))
    return fig


def tomography_ray_map(result: TomographyResult, max_rays: int = 250) -> go.Figure:
    fig = go.Figure()
    sources = result.survey.sources
    receivers = result.survey.receivers
    prof_s = result.survey.source_profile
    prof_r = result.survey.receiver_profile
    travel = result.survey.travel_times.head(max_rays)
    for _, row in travel.iterrows():
        si = int(result.survey.source_index[result.survey.travel_times.index.get_loc(row.name)])
        ri = int(result.survey.receiver_index[result.survey.travel_times.index.get_loc(row.name)])
        fig.add_trace(
            go.Scatter(
                x=[prof_s[si, 0], prof_r[ri, 0]],
                y=[prof_s[si, 1], prof_r[ri, 1]],
                mode="lines",
                line=dict(color="rgba(80,80,80,0.18)", width=1),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_trace(go.Scatter(x=prof_s[:, 0], y=prof_s[:, 1], mode="markers", name="震源", marker=dict(size=9, color="#d04a02")))
    fig.add_trace(go.Scatter(x=prof_r[:, 0], y=prof_r[:, 1], mode="markers", name="接收点", marker=dict(size=8, color="#1f77b4")))
    fig.update_layout(title="层析射线覆盖示意", xaxis_title="剖面距离 / m", yaxis_title="高程 / m")
    return fig


def tomography_convergence(result: TomographyResult) -> go.Figure:
    conv = result.convergence
    fig = go.Figure()
    if conv.empty:
        fig.update_layout(title="层析成像收敛曲线")
        return fig
    fig.add_trace(go.Scatter(x=conv["iteration"], y=conv["rmse_s"] * 1000.0, mode="lines+markers", name="RMSE / ms"))
    fig.add_trace(go.Scatter(x=conv["iteration"], y=conv["relative_model_change"], mode="lines+markers", name="模型相对变化"))
    fig.update_layout(title="层析成像收敛曲线", xaxis_title="迭代次数", yaxis_title="指标值")
    return fig


def tomography_residual_histogram(residual_df: pd.DataFrame) -> go.Figure:
    return px.histogram(
        residual_df,
        x="residual_s",
        nbins=40,
        title="层析走时残差分布",
        labels={"residual_s": "残差 / s"},
    )
