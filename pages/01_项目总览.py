from __future__ import annotations

import streamlit as st

from src.core.constants import DEMO_DATA_NOTICE
from src.core.session_state import data_metrics, load_demo_project, reset_to_new_project, sidebar_flow, top_project_bar

st.set_page_config(page_title="项目总览 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()

st.title("项目总览")
project = st.session_state.project
if project.data_source_type == "演示数据":
    st.warning(DEMO_DATA_NOTICE)

left, right = st.columns([0.72, 0.28])
with left:
    st.markdown(
        "本页面用于领导演示和项目状态快速检查，展示三类数据导入状态、模型计算状态和当前工作流。"
    )
with right:
    if st.button("加载演示项目", use_container_width=True, type="primary", key="overview_load_v1_demo"):
        load_demo_project()
        st.rerun()
    if st.button("开始新项目", use_container_width=True, key="overview_new_project"):
        reset_to_new_project()
        st.rerun()

m = data_metrics()
cols = st.columns(4)
cols[0].metric("当前项目", project.project_name)
cols[1].metric("数据来源", project.data_source_type)
cols[2].metric("模型状态", st.session_state.model_status)
cols[3].metric("网格尺寸", m["grid_shape"])
cols = st.columns(4)
cols[0].metric("地形点", m["terrain_count"])
cols[1].metric("InSAR 点", m["insar_count"])
cols[2].metric("电阻率体素/点", m["ert_count"])
cols[3].metric("钻孔数量", m["borehole_count"])

st.markdown("### 三类数据导入状态")
status_cols = st.columns(3)
status_cols[0].success("InSAR 已导入" if st.session_state.insar is not None else "InSAR 未导入")
status_cols[1].success("高密度电法已导入" if st.session_state.ert is not None else "高密度电法未导入")
status_cols[2].success("钻孔已导入" if st.session_state.boreholes is not None else "钻孔未导入")

st.markdown("### 工作流程示意")
st.graphviz_chart(
    """
    digraph {
      graph [rankdir=LR, bgcolor="transparent"];
      node [shape=box, style="rounded,filled", fillcolor="#f2f7fb", color="#1d5f80", fontname="Microsoft YaHei"];
      P [label="项目"];
      T [label="地形/DEM"];
      I [label="InSAR"];
      E [label="电法反演"];
      B [label="钻孔"];
      Q [label="质量检查"];
      G [label="体素网格"];
      F [label="多源融合"];
      R [label="推荐钻孔/导出"];
      P -> T; P -> I; P -> E; P -> B;
      T -> Q; I -> Q; E -> Q; B -> Q;
      Q -> G -> F -> R;
    }
    """
)
