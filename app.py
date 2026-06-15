from __future__ import annotations

import streamlit as st

from src.core.constants import DEMO_DATA_NOTICE, SOFTWARE_NAME_CN
from src.core.session_state import data_metrics, init_app_state, load_demo_project, load_forward_demo_project, reset_to_new_project, sidebar_flow


st.set_page_config(page_title="GeoFusion3D V1.0", layout="wide")
init_app_state()
sidebar_flow()

st.title("InSAR—高密度电法—钻孔多源协同三维地质建模软件")
st.subheader("面向变形地质体识别、异常体精细刻画与勘察方案优化的三维建模工具")

project = st.session_state.project
if project.data_source_type == "演示数据":
    st.warning(DEMO_DATA_NOTICE)

col_a, col_b = st.columns([1.2, 0.8])
with col_a:
    st.markdown(
        """
        GeoFusion3D V1.0 面向矿山边坡、滑坡、采空区和地面塌陷区等工程地质场景，
        将 InSAR 地表形变、高密度电法三维反演结果和钻孔地层数据纳入同一体素建模流程。

        软件强调可解释的多源约束融合：钻孔作为局部硬约束，电法刻画地下异常体，
        InSAR 标记地表活动区和重点更新区域，最终输出异常概率、冲突指数、不确定性场和补充钻孔建议。
        """
    )
with col_b:
    if st.button("加载演示项目", use_container_width=True, type="primary", key="home_load_v1_demo"):
        load_demo_project()
        st.rerun()
    if st.button("加载 V2.0 正演合成项目", use_container_width=True, key="home_load_v2_forward_demo"):
        load_forward_demo_project()
        st.rerun()
    if st.button("开始新项目", use_container_width=True, key="home_new_project"):
        reset_to_new_project()
        st.rerun()

metrics = data_metrics()
cols = st.columns(4)
cols[0].metric("当前项目", project.project_name)
cols[1].metric("数据来源", project.data_source_type)
cols[2].metric("模型状态", st.session_state.model_status)
cols[3].metric("三维网格", metrics["grid_shape"])

cols = st.columns(4)
cols[0].metric("地形点数量", metrics["terrain_count"])
cols[1].metric("InSAR 点数量", metrics["insar_count"])
cols[2].metric("电阻率点数量", metrics["ert_count"])
cols[3].metric("钻孔数量", metrics["borehole_count"])

cols = st.columns(3)
cols[0].metric("V2 电极数量", metrics["electrode_count"])
cols[1].metric("V2 原始观测数量", metrics["ert_measurement_count"])
cols[2].metric("V2 反演体素数量", metrics["inversion_cell_count"])

st.markdown("### 工作流程")
st.graphviz_chart(
    """
    digraph {
      graph [rankdir=LR, bgcolor="transparent"];
      node [shape=box, style="rounded,filled", color="#0f6b99", fillcolor="#eef6fb", fontname="Microsoft YaHei"];
      A [label="项目"];
      B [label="数据导入"];
      C [label="质量检查"];
      D [label="体素网格"];
      E [label="钻孔硬约束"];
      F [label="电法插值"];
      G [label="InSAR 活动性"];
      H [label="融合/冲突/不确定性"];
      I [label="三维展示与导出"];
      A -> B -> C -> D -> E -> F -> G -> H -> I;
    }
    """
)

st.info(f"{SOFTWARE_NAME_CN} V1.0 为可运行原型，当前输出用于辅助分析和演示，不替代正式工程解释。")
