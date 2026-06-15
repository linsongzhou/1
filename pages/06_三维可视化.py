from __future__ import annotations

import streamlit as st

from src.core.constants import EXPORTS_DIR
from src.core.session_state import sidebar_flow, top_project_bar
from src.visualization.plot_3d import build_3d_overview, save_figure_html
from src.visualization.inversion_plots import inversion_scatter_3d

st.set_page_config(page_title="三维可视化 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()
st.title("三维可视化")

model = st.session_state.get("model")
if model is None:
    st.info("模型尚未计算。仍可查看已导入的地形、InSAR、电法和钻孔数据；运行建模后将显示异常体、冲突区和不确定性区。")

controls = st.columns(3)
opacity = controls[0].slider("体素透明度", 0.05, 1.0, 0.48, 0.05)
point_size = controls[1].slider("点大小", 2, 10, 4, 1)
max_points = controls[2].number_input("最大显示体素点数", 1000, 30000, 6500, 500)

fig = build_3d_overview(
    terrain=st.session_state.get("terrain"),
    insar=st.session_state.get("insar"),
    ert=st.session_state.get("ert"),
    boreholes=st.session_state.get("boreholes"),
    model=model,
    recommendations=st.session_state.get("recommendations"),
    opacity=opacity,
    point_size=point_size,
    max_points=max_points,
)
st.plotly_chart(fig, use_container_width=True)

inversion_result = st.session_state.get("inversion_result")
if inversion_result is not None:
    st.subheader("V2.0 协同约束反演图层")
    value = st.selectbox(
        "选择 V2 反演图层",
        [
            "resistivity_ohm_m",
            "geological_latent_g",
            "insar_activity_prior",
            "conflict_score",
            "uncertainty_score",
            "ert_sensitivity",
            "residual_weight",
        ],
        format_func=lambda x: {
            "resistivity_ohm_m": "完整协同反演电阻率模型",
            "geological_latent_g": "地质异常潜变量",
            "insar_activity_prior": "InSAR 地下活动性先验",
            "conflict_score": "高冲突区",
            "uncertainty_score": "高不确定性区",
            "ert_sensitivity": "电法灵敏度近似场",
            "residual_weight": "高残差区",
        }[x],
    )
    threshold = None
    if value in {"geological_latent_g", "conflict_score", "uncertainty_score", "residual_weight"}:
        threshold = st.slider("显示阈值", 0.0, 1.0, 0.45, 0.05)
    st.plotly_chart(
        inversion_scatter_3d(inversion_result.model_dataframe, value, f"V2.0 {value} 三维图层", threshold=threshold),
        use_container_width=True,
    )

col1, col2 = st.columns(2)
if col1.button("导出三维交互 HTML", use_container_width=True, type="primary"):
    target = EXPORTS_DIR / "latest_interactive_3d_model.html"
    save_figure_html(fig, target)
    st.success(f"已导出：{target}")

with col2:
    st.caption("图层可通过 Plotly 图例点击隐藏或显示；鼠标支持旋转、缩放和平移。")
