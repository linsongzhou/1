from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.core.constants import DEMO_DIR, FORWARD_DEMO_WARNING
from src.core.session_state import sidebar_flow, top_project_bar
from src.demo.generate_tomography_demo import generate_tomography_demo
from src.io.borehole_loader import load_boreholes, load_boreholes_file
from src.io.insar_loader import load_insar, load_insar_file
from src.io.tomography_loader import (
    load_tomography_points,
    load_tomography_points_file,
    load_tomography_travel_times,
    load_tomography_travel_times_file,
)
from src.tomography.grid import build_tomography_grid, estimate_tomography_memory_mb
from src.tomography.workflow import default_tomography_settings, run_tomography_inversion
from src.visualization.tomography_plots import (
    tomography_convergence,
    tomography_ray_map,
    tomography_residual_histogram,
    tomography_velocity_section,
)


st.set_page_config(page_title="层析成像法 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()

st.title("层析成像法")
st.caption("基于射线走时的剖面层析成像原型，可用于跨孔、地表至孔中或工程剖面波速异常识别。")
st.warning("层析成像结果属于反演解释结果。InSAR 活动性仅作为空间先验，不属于地下速度直接观测；岩性先验不等同于确定速度结论。")

for key, default in {
    "tomography_sources": None,
    "tomography_receivers": None,
    "tomography_travel_times": None,
    "tomography_boreholes": None,
    "tomography_insar": None,
    "tomography_settings": default_tomography_settings(),
    "tomography_result": None,
    "tomography_true_model": None,
}.items():
    st.session_state.setdefault(key, default)


def _load_demo() -> None:
    demo_dir = DEMO_DIR / "tomography"
    paths = generate_tomography_demo(demo_dir)
    sources, _ = load_tomography_points_file(paths["sources"], "震源点")
    receivers, _ = load_tomography_points_file(paths["receivers"], "接收点")
    travel_times, _ = load_tomography_travel_times_file(paths["travel_times"], sources, receivers)
    boreholes, _ = load_boreholes_file(paths["boreholes"])
    insar, _ = load_insar_file(paths["insar"])
    settings = json.loads(paths["settings"].read_text(encoding="utf-8"))
    st.session_state.tomography_sources = sources
    st.session_state.tomography_receivers = receivers
    st.session_state.tomography_travel_times = travel_times
    st.session_state.tomography_boreholes = boreholes
    st.session_state.tomography_insar = insar
    st.session_state.tomography_settings = settings
    st.session_state.tomography_true_model = pd.read_csv(paths["true_model"])
    st.session_state.tomography_result = None


col_a, col_b = st.columns([0.72, 0.28])
with col_a:
    st.markdown(
        """
        **算法流程**：测点坐标投影到工程剖面，建立二维速度网格，计算每条射线穿过各网格单元的路径长度，
        以走时残差为数据项，叠加平滑、钻孔速度测井硬约束、钻孔岩性软先验和 InSAR 活动性正则化先验，
        采用 SIRT 迭代恢复速度场。
        """
    )
with col_b:
    if st.button("加载层析成像正演演示数据", key="tomography_load_demo", type="primary", use_container_width=True):
        _load_demo()
        st.success("已加载层析成像正演演示数据。")

st.info(FORWARD_DEMO_WARNING)

tab_import, tab_params, tab_run, tab_result = st.tabs(["数据", "参数", "运行", "结果"])

with tab_import:
    st.subheader("数据导入")
    c1, c2, c3 = st.columns(3)
    source_file = c1.file_uploader("震源点 CSV/XLSX", type=["csv", "xlsx", "xls"], key="tomography_source_upload")
    receiver_file = c2.file_uploader("接收点 CSV/XLSX", type=["csv", "xlsx", "xls"], key="tomography_receiver_upload")
    travel_file = c3.file_uploader("走时观测 CSV/XLSX", type=["csv", "xlsx", "xls"], key="tomography_time_upload")
    if source_file is not None and receiver_file is not None:
        try:
            st.session_state.tomography_sources, q_s = load_tomography_points(source_file, source_file.name, "震源点")
            st.session_state.tomography_receivers, q_r = load_tomography_points(receiver_file, receiver_file.name, "接收点")
            st.success("震源点和接收点已读取。")
            if q_s.get("warnings") or q_r.get("warnings"):
                st.warning(q_s.get("warnings", []) + q_r.get("warnings", []))
        except Exception as exc:
            st.error(f"测点数据读取失败：{exc}")
    if travel_file is not None and st.session_state.tomography_sources is not None and st.session_state.tomography_receivers is not None:
        try:
            st.session_state.tomography_travel_times, q_t = load_tomography_travel_times(
                travel_file,
                st.session_state.tomography_sources,
                st.session_state.tomography_receivers,
                travel_file.name,
            )
            st.success("走时观测已读取。")
            for warning in q_t.get("warnings", []):
                st.warning(warning)
            for assumption in q_t.get("assumptions", []):
                st.info(assumption)
        except Exception as exc:
            st.error(f"走时数据读取失败：{exc}")

    st.markdown("#### 可选先验数据")
    c1, c2 = st.columns(2)
    borehole_file = c1.file_uploader("钻孔分层 CSV/XLSX（可选）", type=["csv", "xlsx", "xls"], key="tomography_borehole_upload")
    insar_file = c2.file_uploader("InSAR CSV/XLSX（可选）", type=["csv", "xlsx", "xls"], key="tomography_insar_upload")
    if borehole_file is not None:
        try:
            st.session_state.tomography_boreholes, _ = load_boreholes(borehole_file, borehole_file.name)
            st.success("钻孔先验数据已读取。")
        except Exception as exc:
            st.error(f"钻孔数据读取失败：{exc}")
    if insar_file is not None:
        try:
            st.session_state.tomography_insar, _ = load_insar(insar_file, insar_file.name)
            st.success("InSAR 先验数据已读取。")
        except Exception as exc:
            st.error(f"InSAR 数据读取失败：{exc}")

    cols = st.columns(4)
    cols[0].metric("震源点", 0 if st.session_state.tomography_sources is None else len(st.session_state.tomography_sources))
    cols[1].metric("接收点", 0 if st.session_state.tomography_receivers is None else len(st.session_state.tomography_receivers))
    cols[2].metric("走时观测", 0 if st.session_state.tomography_travel_times is None else len(st.session_state.tomography_travel_times))
    cols[3].metric("钻孔分层", 0 if st.session_state.tomography_boreholes is None else len(st.session_state.tomography_boreholes))
    if st.session_state.tomography_travel_times is not None:
        st.dataframe(st.session_state.tomography_travel_times.head(30), use_container_width=True)

with tab_params:
    st.subheader("层析成像参数")
    settings = st.session_state.tomography_settings
    c1, c2, c3, c4 = st.columns(4)
    settings["grid"]["dx"] = c1.number_input("剖面 X 网格 / m", 4.0, 80.0, float(settings["grid"]["dx"]), 1.0, key="tomography_dx")
    settings["grid"]["dz"] = c2.number_input("Z 网格 / m", 4.0, 60.0, float(settings["grid"]["dz"]), 1.0, key="tomography_dz")
    settings["grid"]["max_cells"] = int(c3.number_input("最大网格数", 200, 20000, int(settings["grid"]["max_cells"]), 100, key="tomography_max_cells"))
    settings["ray"]["oversampling"] = c4.number_input("射线采样倍数", 1.0, 8.0, float(settings["ray"]["oversampling"]), 0.5, key="tomography_oversampling")
    c1, c2, c3, c4 = st.columns(4)
    settings["inversion"]["max_iterations"] = int(c1.number_input("最大迭代次数", 3, 300, int(settings["inversion"]["max_iterations"]), 1, key="tomography_max_iter"))
    settings["inversion"]["initial_velocity_m_s"] = c2.number_input("初始速度 / m/s", 600.0, 5500.0, float(settings["inversion"]["initial_velocity_m_s"]), 50.0, key="tomography_initial_v")
    settings["inversion"]["smoothness_weight"] = c3.number_input("平滑权重", 0.0, 2.0, float(settings["inversion"]["smoothness_weight"]), 0.02, key="tomography_smooth")
    settings["inversion"]["prior_strength"] = c4.number_input("先验权重", 0.0, 2.0, float(settings["inversion"]["prior_strength"]), 0.02, key="tomography_prior")
    c1, c2, c3 = st.columns(3)
    settings["borehole_prior"]["influence_radius_m"] = c1.number_input("钻孔软约束半径 / m", 1.0, 150.0, float(settings["borehole_prior"]["influence_radius_m"]), 1.0, key="tomography_bh_radius")
    settings["insar_prior"]["characteristic_depth_m"] = c2.number_input("InSAR 衰减深度 / m", 5.0, 300.0, float(settings["insar_prior"]["characteristic_depth_m"]), 5.0, key="tomography_insar_depth")
    settings["insar_prior"]["smoothness_reduction"] = c3.number_input("活动区平滑削弱系数", 0.0, 0.9, float(settings["insar_prior"]["smoothness_reduction"]), 0.05, key="tomography_insar_reduce")
    st.session_state.tomography_settings = settings
    st.json(settings)

with tab_run:
    st.subheader("运行层析成像")
    ready = (
        st.session_state.tomography_sources is not None
        and st.session_state.tomography_receivers is not None
        and st.session_state.tomography_travel_times is not None
    )
    if ready:
        grid = build_tomography_grid(st.session_state.tomography_sources, st.session_state.tomography_receivers, st.session_state.tomography_settings)
        mem = estimate_tomography_memory_mb(len(st.session_state.tomography_travel_times), grid.n_cells)
        st.info(f"预计网格数：{grid.n_cells}，稀疏射线矩阵内存约 {mem:.1f} MB。")
    else:
        st.warning("请先加载演示数据，或导入震源点、接收点和走时观测数据。")

    if st.button("开始层析成像反演", key="tomography_run", type="primary", use_container_width=True, disabled=not ready):
        progress = st.progress(0.0)
        status = st.empty()

        def callback(message: str, value: float) -> None:
            status.info(message)
            progress.progress(min(max(value, 0.0), 1.0))

        try:
            result = run_tomography_inversion(
                st.session_state.tomography_sources,
                st.session_state.tomography_receivers,
                st.session_state.tomography_travel_times,
                st.session_state.tomography_settings,
                boreholes=st.session_state.tomography_boreholes,
                insar=st.session_state.tomography_insar,
                progress=callback,
            )
            st.session_state.tomography_result = result
            st.success(result.message)
        except Exception as exc:
            st.error(f"层析成像反演失败：{exc}")

with tab_result:
    st.subheader("结果展示")
    result = st.session_state.tomography_result
    if result is None:
        st.info("尚未运行层析成像。")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("网格单元", result.grid.n_cells)
        c2.metric("走时观测", result.survey.n_data)
        c3.metric("平均绝对残差 / ms", f"{result.residual_dataframe['absolute_residual_ms'].mean():.2f}")
        c4.metric("收敛状态", "已收敛" if result.converged else "未完全收敛")
        st.plotly_chart(tomography_velocity_section(result, "velocity_m_s"), use_container_width=True)
        c1, c2 = st.columns(2)
        c1.plotly_chart(tomography_ray_map(result), use_container_width=True)
        c2.plotly_chart(tomography_velocity_section(result, "ray_coverage"), use_container_width=True)
        c1, c2 = st.columns(2)
        c1.plotly_chart(tomography_convergence(result), use_container_width=True)
        c2.plotly_chart(tomography_residual_histogram(result.residual_dataframe), use_container_width=True)
        st.dataframe(result.model_dataframe.head(80), use_container_width=True)
        st.download_button(
            "下载层析速度模型 CSV",
            result.model_dataframe.to_csv(index=False).encode("utf-8-sig"),
            file_name="tomography_velocity_model.csv",
            mime="text/csv",
            key="tomography_download_model",
        )
        st.download_button(
            "下载走时残差 CSV",
            result.residual_dataframe.to_csv(index=False).encode("utf-8-sig"),
            file_name="tomography_residuals.csv",
            mime="text/csv",
            key="tomography_download_residual",
        )
