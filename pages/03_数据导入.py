from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.core.session_state import quality_messages, sidebar_flow, top_project_bar
from src.io.borehole_loader import load_boreholes
from src.io.ert_loader import load_ert
from src.io.insar_loader import load_insar
from src.io.terrain_loader import load_terrain
from src.visualization.plots_2d import ert_plan_map, histogram, insar_plan_map, lithology_bar

st.set_page_config(page_title="数据导入 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()
st.title("数据导入与质量检查")

terrain_tab, insar_tab, ert_tab, bh_tab = st.tabs(["地形/DEM", "InSAR 数据", "高密度电法", "钻孔数据"])

with terrain_tab:
    st.subheader("地形或 DEM 点数据导入")
    file = st.file_uploader("上传地形 CSV/XLSX，字段：x, y, elevation", type=["csv", "xlsx", "xls"], key="terrain_uploader")
    if file is not None:
        try:
            df, q = load_terrain(file, file.name)
            st.session_state.terrain = df
            st.session_state.quality["terrain"] = q
            st.session_state.project.data_source_type = "用户导入数据"
            st.success("地形数据导入完成。")
        except Exception as exc:
            st.error(f"地形数据导入失败：{exc}")
    if st.session_state.terrain is not None:
        terrain = st.session_state.terrain
        st.dataframe(terrain.head(30), use_container_width=True)
        quality_messages("terrain")
        fig = px.scatter_3d(terrain, x="x", y="y", z="elevation", color="elevation", title="地形点三维预览")
        fig.update_layout(scene=dict(xaxis_title="X / m", yaxis_title="Y / m", zaxis_title="高程 / m"), height=520)
        st.plotly_chart(fig, use_container_width=True)

with insar_tab:
    st.subheader("InSAR 地表形变数据导入")
    file = st.file_uploader("上传 InSAR CSV/XLSX", type=["csv", "xlsx", "xls"], key="insar_uploader")
    if file is not None:
        try:
            df, q = load_insar(file, file.name)
            st.session_state.insar = df
            st.session_state.quality["insar"] = q
            st.session_state.project.data_source_type = "用户导入数据"
            st.success("InSAR 数据导入完成。")
        except Exception as exc:
            st.error(f"InSAR 数据导入失败：{exc}")
    if st.session_state.insar is not None:
        insar = st.session_state.insar
        c1, c2, c3 = st.columns(3)
        c1.metric("点数", len(insar))
        c2.metric("平均形变速率 mm/a", f"{insar['velocity_mm_year'].mean():.2f}")
        c3.metric("平均相干性", f"{insar['coherence'].mean():.2f}")
        st.dataframe(insar.head(30), use_container_width=True)
        quality_messages("insar")
        st.plotly_chart(insar_plan_map(insar), use_container_width=True)
        st.plotly_chart(histogram(insar, "velocity_mm_year", "InSAR 形变速率直方图", "形变速率 / mm/a"), use_container_width=True)
        st.plotly_chart(histogram(insar, "coherence", "InSAR 相干性直方图", "相干性"), use_container_width=True)

with ert_tab:
    st.subheader("高密度电法三维反演结果导入")
    st.caption("V1.0 导入已完成反演的三维电阻率点数据；VTK、XYZ、RES3DINV、多期电法和外部反演命令行接口已在代码中预留。")
    file = st.file_uploader("上传电阻率 CSV/XLSX", type=["csv", "xlsx", "xls"], key="ert_uploader")
    if file is not None:
        try:
            df, q = load_ert(file, file.name)
            st.session_state.ert = df
            st.session_state.quality["ert"] = q
            st.session_state.project.data_source_type = "用户导入数据"
            st.success("高密度电法数据导入完成。")
        except Exception as exc:
            st.error(f"电法数据导入失败：{exc}")
    if st.session_state.ert is not None:
        ert = st.session_state.ert
        c1, c2, c3 = st.columns(3)
        c1.metric("电阻率点数", len(ert))
        c2.metric("电阻率中位数 Ω·m", f"{ert['resistivity_ohm_m'].median():.1f}")
        c3.metric("非正值数量", int((ert["resistivity_ohm_m"] <= 0).sum()))
        st.dataframe(ert.head(30), use_container_width=True)
        quality_messages("ert")
        sample = ert.sample(min(len(ert), 5000), random_state=42)
        fig3d = go.Figure(
            go.Scatter3d(
                x=sample["x"],
                y=sample["y"],
                z=sample["z"],
                mode="markers",
                marker=dict(size=3, color=sample["log_resistivity"], colorscale="Viridis", colorbar=dict(title="log10 Ω·m")),
                text=sample["resistivity_ohm_m"],
                hovertemplate="ρ=%{text:.1f} Ω·m<extra></extra>",
            )
        )
        fig3d.update_layout(title="电阻率三维散点图", scene=dict(xaxis_title="X / m", yaxis_title="Y / m", zaxis_title="高程 / m"), height=600)
        st.plotly_chart(fig3d, use_container_width=True)
        st.plotly_chart(ert_plan_map(ert), use_container_width=True)
        st.plotly_chart(histogram(ert, "log_resistivity", "对数电阻率直方图", "log10(Ω·m)"), use_container_width=True)

with bh_tab:
    st.subheader("钻孔地层分层数据导入")
    file = st.file_uploader("上传钻孔 CSV/XLSX", type=["csv", "xlsx", "xls"], key="bh_uploader")
    if file is not None:
        try:
            df, q = load_boreholes(file, file.name)
            st.session_state.boreholes = df
            st.session_state.quality["boreholes"] = q
            st.session_state.project.data_source_type = "用户导入数据"
            st.success("钻孔数据导入完成。")
        except Exception as exc:
            st.error(f"钻孔数据导入失败：{exc}")
    if st.session_state.boreholes is not None:
        bh = st.session_state.boreholes
        c1, c2, c3 = st.columns(3)
        c1.metric("钻孔数量", bh["borehole_id"].nunique())
        c2.metric("最大孔深 m", f"{bh['bottom_depth'].max():.1f}")
        c3.metric("岩性类别数", bh["lithology"].nunique())
        st.dataframe(bh.head(50), use_container_width=True)
        quality_messages("boreholes")
        st.plotly_chart(lithology_bar(bh), use_container_width=True)
        selected = st.selectbox("选择钻孔查看柱状图", sorted(bh["borehole_id"].unique()))
        g = bh[bh["borehole_id"] == selected].sort_values("top_depth")
        colormap = {name: px.colors.qualitative.Set3[i % len(px.colors.qualitative.Set3)] for i, name in enumerate(sorted(bh["lithology"].unique()))}
        fig = go.Figure()
        for row in g.itertuples():
            fig.add_trace(
                go.Bar(
                    x=[selected],
                    y=[row.bottom_depth - row.top_depth],
                    base=[row.top_depth],
                    marker_color=colormap.get(row.lithology),
                    name=row.lithology,
                    hovertemplate=f"{row.lithology}<br>{row.top_depth:.1f}-{row.bottom_depth:.1f} m<extra></extra>",
                )
            )
        fig.update_layout(title=f"{selected} 钻孔柱状图", yaxis=dict(title="深度 / m", autorange="reversed"), barmode="stack", height=520)
        st.plotly_chart(fig, use_container_width=True)

