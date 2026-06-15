from __future__ import annotations

import streamlit as st

from src.core.session_state import sidebar_flow, top_project_bar
from src.visualization.plots_2d import model_slice
from src.visualization.sections import extract_section, plot_section, project_boreholes_to_section

st.set_page_config(page_title="剖面与切片 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()
st.title("剖面分析与水平切片")

model = st.session_state.get("model")
if model is None or model.empty:
    st.warning("请先完成多源融合建模。")
    st.stop()

section_tab, slice_tab, stats_tab = st.tabs(["剖面分析", "水平切片", "统计图表"])

with section_tab:
    bounds = {
        "xmin": float(model["x"].min()),
        "xmax": float(model["x"].max()),
        "ymin": float(model["y"].min()),
        "ymax": float(model["y"].max()),
    }
    c1, c2, c3, c4 = st.columns(4)
    sx = c1.number_input("剖面起点 X", value=bounds["xmin"])
    sy = c2.number_input("剖面起点 Y", value=bounds["ymin"])
    ex = c3.number_input("剖面终点 X", value=bounds["xmax"])
    ey = c4.number_input("剖面终点 Y", value=bounds["ymax"])
    c1, c2 = st.columns(2)
    width = c1.number_input("剖面宽度 / m", min_value=5.0, max_value=300.0, value=40.0, step=5.0)
    spacing = c2.number_input("采样间距 / m", min_value=2.0, max_value=100.0, value=15.0, step=1.0)
    if st.button("生成剖面", type="primary"):
        try:
            section = extract_section(model, (sx, sy), (ex, ey), width, spacing)
            st.session_state.section = section
            st.success(f"剖面提取完成，共 {len(section)} 个体素样本。")
        except Exception as exc:
            st.error(f"剖面生成失败：{exc}")
    section = st.session_state.get("section")
    if section is not None and not section.empty:
        st.plotly_chart(plot_section(section, "resistivity_ohm_m", "电阻率剖面"), use_container_width=True)
        st.plotly_chart(plot_section(section, "fusion_anomaly_probability", "融合异常概率剖面"), use_container_width=True)
        st.plotly_chart(plot_section(section, "uncertainty_index", "不确定性剖面"), use_container_width=True)
        projected = project_boreholes_to_section(st.session_state.get("boreholes"), (sx, sy), (ex, ey), width)
        if not projected.empty:
            st.dataframe(projected[["borehole_id", "section_distance", "section_offset", "lithology", "top_depth", "bottom_depth"]], use_container_width=True)
        st.download_button("下载剖面数据 CSV", section.to_csv(index=False).encode("utf-8-sig"), "section_data.csv", "text/csv")

with slice_tab:
    z_value = st.slider("选择高程 / m", float(model["z"].min()), float(model["z"].max()), float(model["z"].median()))
    value = st.selectbox(
        "切片指标",
        ["resistivity_ohm_m", "fusion_anomaly_probability", "uncertainty_index", "conflict_index"],
        format_func=lambda x: {
            "resistivity_ohm_m": "电阻率水平切片",
            "fusion_anomaly_probability": "融合异常概率水平切片",
            "uncertainty_index": "不确定性水平切片",
            "conflict_index": "冲突指数水平切片",
        }[x],
    )
    st.plotly_chart(model_slice(model, value, z_value), use_container_width=True)

with stats_tab:
    from src.visualization.plots_2d import confidence_comparison, histogram, recommendation_priority_chart

    st.plotly_chart(histogram(model, "uncertainty_index", "不确定性分布直方图", "不确定性指数"), use_container_width=True)
    st.plotly_chart(histogram(model, "conflict_index", "冲突指数分布", "冲突指数"), use_container_width=True)
    st.plotly_chart(confidence_comparison(model), use_container_width=True)
    recs = st.session_state.get("recommendations")
    if recs is not None:
        st.plotly_chart(recommendation_priority_chart(recs), use_container_width=True)

