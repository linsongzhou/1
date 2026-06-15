from __future__ import annotations

import streamlit as st

from src.core.session_state import data_metrics, sidebar_flow, top_project_bar
from src.fusion.fusion_engine import run_fusion_pipeline
from src.optimization.borehole_recommender import recommend_boreholes

st.set_page_config(page_title="多源融合建模 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()
st.title("多源融合建模")

metrics = data_metrics()
cols = st.columns(4)
cols[0].metric("InSAR 点", metrics["insar_count"])
cols[1].metric("电阻率点", metrics["ert_count"])
cols[2].metric("钻孔数量", metrics["borehole_count"])
cols[3].metric("当前体素数", metrics["voxel_count"])

ready = all(st.session_state.get(k) is not None for k in ["terrain", "insar", "ert", "boreholes"])
if not ready:
    st.warning("请先加载演示项目或导入地形、InSAR、电法和钻孔数据。")

with st.expander("算法说明", expanded=False):
    st.write(
        "V1.0 使用可解释的空间自适应加权融合。钻孔硬约束位置不被其他数据覆盖；"
        "电法提供地下异常概率和可信度；InSAR 只提供地表活动性并随深度衰减传播；"
        "最终计算冲突指数、不确定性指数和推荐补充钻孔位置。"
    )

if st.button("开始多源融合建模", type="primary", use_container_width=True, disabled=not ready):
    progress = st.progress(0.0)
    status = st.empty()

    def callback(message: str, value: float) -> None:
        status.info(message)
        progress.progress(min(max(value, 0.0), 1.0))

    try:
        st.session_state.model_status = "计算中"
        result = run_fusion_pipeline(
            st.session_state.terrain,
            st.session_state.insar,
            st.session_state.ert,
            st.session_state.boreholes,
            st.session_state.settings,
            progress=callback,
        )
        st.session_state.grid = result.grid
        st.session_state.model = result.model
        st.session_state.recommendations = recommend_boreholes(result.model, st.session_state.boreholes, st.session_state.settings)
        st.session_state.model_status = "计算完成"
        st.success("多源融合建模完成。")
        st.json(result.summary)
    except Exception as exc:
        st.session_state.model_status = "计算失败"
        st.error(f"模型计算失败：{exc}")

if st.session_state.model is not None:
    model = st.session_state.model
    st.subheader("模型结果摘要")
    cols = st.columns(5)
    cols[0].metric("体素数量", len(model))
    cols[1].metric("平均异常概率", f"{model['fusion_anomaly_probability'].mean():.3f}")
    cols[2].metric("平均冲突指数", f"{model['conflict_index'].mean():.3f}")
    cols[3].metric("平均不确定性", f"{model['uncertainty_index'].mean():.3f}")
    cols[4].metric("推荐钻孔数", 0 if st.session_state.recommendations is None else len(st.session_state.recommendations))
    st.dataframe(model["final_category"].value_counts().rename_axis("类别").reset_index(name="体素数"), use_container_width=True)
    st.dataframe(model.head(30), use_container_width=True)

