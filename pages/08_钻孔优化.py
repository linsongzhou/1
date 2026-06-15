from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.core.session_state import sidebar_flow, top_project_bar
from src.optimization.borehole_recommender import recommend_boreholes
from src.visualization.plot_3d import build_3d_overview
from src.visualization.plots_2d import recommendation_priority_chart

st.set_page_config(page_title="钻孔优化 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()
st.title("补充钻孔推荐")

model = st.session_state.get("model")
if model is None or model.empty:
    st.warning("请先完成多源融合建模。")
    st.stop()

if st.button("重新生成推荐补充钻孔", type="primary", use_container_width=True):
    st.session_state.recommendations = recommend_boreholes(model, st.session_state.get("boreholes"), st.session_state.settings)
    st.success("推荐钻孔已更新。")

recs = st.session_state.get("recommendations")
if recs is None or recs.empty:
    st.info("暂无推荐结果，请点击上方按钮生成。")
else:
    st.dataframe(recs, use_container_width=True)
    st.plotly_chart(recommendation_priority_chart(recs), use_container_width=True)
    fig2d = px.scatter(
        recs,
        x="x",
        y="y",
        size="priority_score",
        color="uncertainty_score",
        text="priority",
        title="推荐补充钻孔平面位置",
        labels={"x": "X / m", "y": "Y / m", "uncertainty_score": "不确定性"},
    )
    fig2d.update_traces(textposition="top center")
    fig2d.update_yaxes(scaleanchor="x", scaleratio=1)
    st.plotly_chart(fig2d, use_container_width=True)
    fig3d = build_3d_overview(
        terrain=st.session_state.get("terrain"),
        insar=st.session_state.get("insar"),
        ert=st.session_state.get("ert"),
        boreholes=st.session_state.get("boreholes"),
        model=model,
        recommendations=recs,
        opacity=0.35,
        point_size=3,
    )
    st.plotly_chart(fig3d, use_container_width=True)
    st.download_button("下载推荐钻孔 CSV", recs.to_csv(index=False).encode("utf-8-sig"), "recommended_boreholes.csv", "text/csv")

st.info("推荐逻辑综合考虑不确定性、冲突、InSAR 活动性、电阻率异常边界、现有钻孔距离和推荐孔间距。")

