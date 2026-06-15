from __future__ import annotations

import pandas as pd
import streamlit as st

from src.core.session_state import sidebar_flow, top_project_bar
from src.visualization.convergence_plots import plot_convergence, plot_model_change, plot_residual_histogram
from src.visualization.pseudosection_plots import plot_pseudosection


def safe_table(df: pd.DataFrame | None, max_rows: int = 100) -> pd.DataFrame:
    """Prepare analysis tables for stable Streamlit frontend rendering."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.head(max_rows).copy().reset_index(drop=True)
    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_categorical_dtype(out[col]):
            out[col] = out[col].astype(str)
    return out.fillna("")


st.set_page_config(page_title="收敛与残差分析 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()
st.title("收敛与残差分析")

result = st.session_state.get("inversion_result")
if result is None:
    st.warning("请先在“协同约束反演”页面运行 V2.0 反演。")
    st.stop()

st.info(result.convergence_status.reason)
st.plotly_chart(plot_convergence(result.convergence), use_container_width=True)
st.plotly_chart(plot_model_change(result.convergence), use_container_width=True)
st.plotly_chart(plot_residual_histogram(result.residual_table), use_container_width=True)
st.plotly_chart(plot_pseudosection(result.residual_table, "absolute_log_residual", "残差伪剖面"), use_container_width=True)

cols = st.columns(2)
with cols[0]:
    st.subheader("高残差观测")
    high_residual = safe_table(result.high_residual_table)
    if high_residual.empty:
        st.info("暂无高残差观测。")
    else:
        st.dataframe(high_residual, use_container_width=True, hide_index=True)

with cols[1]:
    st.subheader("冲突区记录")
    conflicts = safe_table(result.conflict_table)
    if conflicts.empty:
        st.info("暂无冲突区记录。")
    else:
        st.dataframe(conflicts, use_container_width=True, hide_index=True)

st.download_button(
    "导出收敛曲线 CSV",
    result.convergence.to_csv(index=False).encode("utf-8-sig"),
    "v2_convergence.csv",
    "text/csv",
    key="download_v2_convergence_csv",
)
st.download_button(
    "导出残差 CSV",
    result.residual_table.to_csv(index=False).encode("utf-8-sig"),
    "v2_residuals.csv",
    "text/csv",
    key="download_v2_residuals_csv",
)

