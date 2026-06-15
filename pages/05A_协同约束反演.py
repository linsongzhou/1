from __future__ import annotations

import json

import streamlit as st

from src.core.session_state import data_metrics, load_forward_demo_project, sidebar_flow, top_project_bar
from src.inversion.cooperative_engine import run_cooperative_inversion
from src.inversion.mesh_builder import build_inversion_mesh, estimate_memory_mb
from src.inversion.simpeg_dc_backend import SimPEGDCBackend

st.set_page_config(page_title="协同约束反演 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()
st.title("V2.0 协同约束反演模式")

st.warning("InSAR 地下传播结果属于建模先验，不属于直接观测结果。地质异常概率不等同于确定岩性结论。")

if st.button("加载 V2.0 正演合成项目", type="primary", key="coop_load_v2_forward_demo"):
    load_forward_demo_project()
    st.rerun()

m = data_metrics()
cols = st.columns(5)
cols[0].metric("电极数量", m["electrode_count"])
cols[1].metric("原始观测", m["ert_measurement_count"])
cols[2].metric("钻孔数量", m["borehole_count"])
cols[3].metric("InSAR 点", m["insar_count"])
cols[4].metric("反演体素", m["inversion_cell_count"])

settings = st.session_state.inversion_settings
with st.expander("反演参数", expanded=False):
    c1, c2, c3 = st.columns(3)
    settings["mesh"]["dx"] = c1.number_input("反演网格 dx / m", 20.0, 150.0, float(settings["mesh"]["dx"]), 5.0)
    settings["mesh"]["dy"] = c2.number_input("反演网格 dy / m", 20.0, 150.0, float(settings["mesh"]["dy"]), 5.0)
    settings["mesh"]["dz"] = c3.number_input("反演网格 dz / m", 8.0, 80.0, float(settings["mesh"]["dz"]), 2.0)
    c1, c2, c3, c4 = st.columns(4)
    settings["optimizer"]["max_iterations"] = c1.number_input("内层最大迭代", 2, 60, int(settings["optimizer"]["max_iterations"]), 1)
    settings["cooperative"]["maximum_outer_iterations"] = c2.number_input("外层最大迭代", 1, 20, int(settings["cooperative"]["maximum_outer_iterations"]), 1)
    settings["cooperative"]["borehole_constraints_enabled"] = c3.toggle("启用钻孔约束", bool(settings["cooperative"]["borehole_constraints_enabled"]))
    settings["cooperative"]["insar_prior_enabled"] = c4.toggle("启用 InSAR 先验", bool(settings["cooperative"]["insar_prior_enabled"]))
    settings["cooperative"]["cross_gradient_enabled"] = st.toggle("启用交叉梯度外层约束", bool(settings["cooperative"]["cross_gradient_enabled"]))
    st.json(settings)
st.session_state.inversion_settings = settings

ready = all(st.session_state.get(k) is not None for k in ["terrain", "insar", "boreholes", "electrodes", "ert_measurements"])
if ready:
    try:
        mesh_preview = build_inversion_mesh(st.session_state.electrodes, st.session_state.terrain, settings, st.session_state.boreholes, st.session_state.insar)
        mem = estimate_memory_mb(mesh_preview, len(st.session_state.ert_measurements))
        st.info(f"预估反演体素 {mesh_preview.n_cells} 个，敏感度矩阵内存约 {mem:.1f} MB。")
    except Exception as exc:
        st.warning(f"网格预估失败：{exc}")
else:
    st.warning("请先加载 V2.0 正演合成项目，或导入地形、InSAR、钻孔、电极和原始观测数据。")

simpeg = SimPEGDCBackend()
if not simpeg.is_available():
    st.info("当前环境未安装 SimPEG/discretize。页面将使用内置轻量 DC 核函数后端完成演示；完整 SimPEG 环境可按 requirements-inversion.txt 安装。")

if st.button("开始协同约束反演", type="primary", use_container_width=True, disabled=not ready, key="coop_start_inversion"):
    progress = st.progress(0.0)
    status = st.empty()

    def callback(message: str, value: float) -> None:
        status.info(message)
        progress.progress(min(max(value, 0.0), 1.0))

    try:
        st.session_state.model_status = "协同约束反演计算中"
        result = run_cooperative_inversion(
            st.session_state.electrodes,
            st.session_state.ert_measurements,
            st.session_state.terrain,
            st.session_state.insar,
            st.session_state.boreholes,
            settings,
            progress=callback,
        )
        st.session_state.inversion_result = result
        st.session_state.model_status = "协同约束反演完成" if result.convergence_status.converged else "协同约束反演完成：未达到预设收敛条件"
        st.success(result.convergence_status.reason)
        st.dataframe(result.comparison, use_container_width=True)
    except Exception as exc:
        st.session_state.model_status = "协同约束反演失败"
        st.error(f"协同约束反演失败：{exc}")

if st.session_state.get("inversion_result") is not None:
    result = st.session_state.inversion_result
    st.subheader("当前反演结果")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("后端", result.backend_name)
    c2.metric("体素数量", result.mesh.n_cells)
    c3.metric("高冲突记录", len(result.conflict_table))
    c4.metric("高残差记录", len(result.high_residual_table))
    st.dataframe(result.model_dataframe.head(40), use_container_width=True)
