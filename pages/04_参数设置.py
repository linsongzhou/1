from __future__ import annotations

import json

import streamlit as st

from src.core.constants import PROJECTS_DIR
from src.core.session_state import sidebar_flow, top_project_bar
from src.core.settings import default_settings, save_settings

st.set_page_config(page_title="参数设置 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()
st.title("参数设置")

settings = st.session_state.settings

with st.expander("4.1 三维网格参数", expanded=True):
    c1, c2, c3 = st.columns(3)
    settings["grid"]["dx"] = c1.number_input("X 方向网格间距 / m", 5.0, 200.0, float(settings["grid"]["dx"]), 5.0)
    settings["grid"]["dy"] = c2.number_input("Y 方向网格间距 / m", 5.0, 200.0, float(settings["grid"]["dy"]), 5.0)
    settings["grid"]["dz"] = c3.number_input("Z 方向网格间距 / m", 2.0, 80.0, float(settings["grid"]["dz"]), 2.0)
    c1, c2, c3 = st.columns(3)
    settings["grid"]["max_voxels"] = c1.number_input("最大网格数量", 5000, 300000, int(settings["grid"]["max_voxels"]), 5000)
    settings["grid"]["model_depth"] = c2.number_input("地下建模深度 / m", 20.0, 1000.0, float(settings["grid"]["model_depth"]), 10.0)
    settings["grid"]["clip_to_terrain"] = c3.toggle("地形裁剪", bool(settings["grid"]["clip_to_terrain"]))
    st.caption("网格数量过大将自动放大间距以控制性能。")

with st.expander("4.2 钻孔约束参数", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    settings["borehole"]["hard_radius"] = c1.number_input("钻孔硬约束半径 / m", 1.0, 50.0, float(settings["borehole"]["hard_radius"]), 1.0)
    settings["borehole"]["soft_radius"] = c2.number_input("钻孔软约束影响半径 / m", 10.0, 300.0, float(settings["borehole"]["soft_radius"]), 5.0)
    settings["borehole"]["decay"] = c3.number_input("距离衰减系数", 5.0, 200.0, float(settings["borehole"]["decay"]), 5.0)
    settings["borehole"]["lateral_continuity"] = c4.slider("同一岩层横向连续性系数", 0.0, 1.0, float(settings["borehole"]["lateral_continuity"]), 0.05)

with st.expander("4.3 高密度电法参数", expanded=False):
    c1, c2, c3 = st.columns(3)
    settings["ert"]["use_log_resistivity"] = c1.toggle("使用对数电阻率", bool(settings["ert"]["use_log_resistivity"]))
    settings["ert"]["anomaly_method"] = c2.selectbox("电阻率异常判定方法", ["manual_threshold", "quantile"], index=0 if settings["ert"]["anomaly_method"] == "manual_threshold" else 1)
    settings["ert"]["max_influence_distance"] = c3.number_input("电法最大影响距离 / m", 10.0, 500.0, float(settings["ert"]["max_influence_distance"]), 10.0)
    c1, c2, c3, c4 = st.columns(4)
    settings["ert"]["low_threshold"] = c1.number_input("低阻异常阈值 / Ω·m", 1.0, 1000.0, float(settings["ert"]["low_threshold"]), 5.0)
    settings["ert"]["high_threshold"] = c2.number_input("高阻异常阈值 / Ω·m", 10.0, 5000.0, float(settings["ert"]["high_threshold"]), 10.0)
    settings["ert"]["sensitivity_weight"] = c3.slider("灵敏度权重", 0.0, 1.0, float(settings["ert"]["sensitivity_weight"]), 0.05)
    settings["ert"]["error_penalty"] = c4.slider("反演误差惩罚系数", 0.0, 2.0, float(settings["ert"]["error_penalty"]), 0.05)

with st.expander("4.4 InSAR 参数", expanded=False):
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    settings["insar"]["min_coherence"] = c1.slider("最低相干性阈值", 0.0, 1.0, float(settings["insar"]["min_coherence"]), 0.01)
    settings["insar"]["velocity_threshold"] = c2.number_input("形变速率异常阈值 / mm/a", 1.0, 200.0, float(settings["insar"]["velocity_threshold"]), 1.0)
    settings["insar"]["cumulative_threshold"] = c3.number_input("累计位移异常阈值 / mm", 1.0, 500.0, float(settings["insar"]["cumulative_threshold"]), 5.0)
    settings["insar"]["gradient_threshold"] = c4.number_input("形变梯度阈值", 0.001, 5.0, float(settings["insar"]["gradient_threshold"]), 0.01)
    settings["insar"]["max_depth"] = c5.number_input("地下影响最大深度 / m", 5.0, 500.0, float(settings["insar"]["max_depth"]), 5.0)
    settings["insar"]["depth_decay"] = c6.number_input("随深度衰减系数", 5.0, 300.0, float(settings["insar"]["depth_decay"]), 5.0)
    st.caption("InSAR 只用于活动性约束，不直接判定地下岩性。")

with st.expander("4.5 融合参数", expanded=False):
    c1, c2, c3 = st.columns(3)
    settings["fusion"]["base_weight_borehole"] = c1.slider("钻孔约束基础权重", 0.0, 3.0, float(settings["fusion"]["base_weight_borehole"]), 0.05)
    settings["fusion"]["base_weight_ert"] = c2.slider("电法约束基础权重", 0.0, 3.0, float(settings["fusion"]["base_weight_ert"]), 0.05)
    settings["fusion"]["base_weight_insar"] = c3.slider("InSAR 活动性约束基础权重", 0.0, 3.0, float(settings["fusion"]["base_weight_insar"]), 0.05)
    c1, c2, c3, c4 = st.columns(4)
    settings["fusion"]["conflict_threshold"] = c1.slider("冲突指数阈值", 0.0, 1.0, float(settings["fusion"]["conflict_threshold"]), 0.01)
    settings["fusion"]["uncertainty_threshold"] = c2.slider("不确定性阈值", 0.0, 1.0, float(settings["fusion"]["uncertainty_threshold"]), 0.01)
    settings["fusion"]["recommended_borehole_count"] = c3.number_input("推荐补充钻孔数量", 1, 20, int(settings["fusion"]["recommended_borehole_count"]), 1)
    settings["fusion"]["min_borehole_spacing"] = c4.number_input("最小钻孔间距 / m", 10.0, 500.0, float(settings["fusion"]["min_borehole_spacing"]), 5.0)

st.session_state.settings = settings
cols = st.columns(4)
if cols[0].button("恢复默认值", use_container_width=True):
    st.session_state.settings = default_settings()
    st.rerun()
if cols[1].button("保存参数", use_container_width=True, type="primary"):
    target = PROJECTS_DIR / "current_settings.json"
    save_settings(st.session_state.settings, target)
    st.success(f"参数已保存：{target}")
if cols[2].download_button("导出参数 JSON", json.dumps(st.session_state.settings, ensure_ascii=False, indent=2), "geofusion3d_settings.json", "application/json", use_container_width=True):
    pass
uploaded = st.file_uploader("加载参数 JSON", type=["json"])
if uploaded is not None:
    st.session_state.settings = json.load(uploaded)
    st.success("参数已加载。")

