from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_convergence(convergence: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if convergence is None or convergence.empty:
        fig.update_layout(title="收敛曲线")
        return fig
    for col in ["phi_total", "phi_data", "phi_regularization", "phi_borehole", "phi_cross_gradient", "phi_insar_prior"]:
        if col in convergence:
            fig.add_scatter(x=convergence["iteration"], y=convergence[col], mode="lines+markers", name=col)
    fig.update_layout(title="协同约束反演目标函数收敛曲线", xaxis_title="外层迭代", yaxis_title="目标函数值", hovermode="x unified")
    return fig


def plot_model_change(convergence: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if convergence is None or convergence.empty:
        fig.update_layout(title="模型变化量")
        return fig
    for col in ["relative_model_change", "relative_latent_change", "normalized_data_misfit"]:
        if col in convergence:
            fig.add_scatter(x=convergence["iteration"], y=convergence[col], mode="lines+markers", name=col)
    fig.update_layout(title="模型变化量与数据拟合", xaxis_title="外层迭代", yaxis_title="指标值", hovermode="x unified")
    return fig


def plot_residual_histogram(residual_table: pd.DataFrame) -> go.Figure:
    if residual_table is None or residual_table.empty:
        return go.Figure(layout=dict(title="数据残差直方图"))
    return px.histogram(residual_table, x="log_residual", nbins=40, title="数据残差直方图", labels={"log_residual": "log 视电阻率残差"})

