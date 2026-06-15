from __future__ import annotations

import streamlit as st

from src.core.session_state import load_forward_demo_project, quality_messages, sidebar_flow, top_project_bar
from src.inversion.survey_builder import build_dc_survey
from src.io.ert_electrode_loader import load_electrodes
from src.io.ert_measurement_loader import load_ert_measurements
from src.visualization.pseudosection_plots import plot_pseudosection

st.set_page_config(page_title="原始电法数据 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()
st.title("V2.0 原始高密度电法数据")

if st.button("加载 V2.0 正演合成项目", type="primary", key="raw_ert_load_v2_forward_demo"):
    load_forward_demo_project()
    st.rerun()

tab_e, tab_m = st.tabs(["电极坐标", "ABMN 原始观测"])

with tab_e:
    file = st.file_uploader("上传电极坐标 CSV/XLSX", type=["csv", "xlsx", "xls"], key="electrode_upload")
    if file is not None:
        try:
            electrodes, q = load_electrodes(file, file.name)
            st.session_state.electrodes = electrodes
            st.session_state.quality["electrodes"] = q
            st.session_state.project.data_source_type = "用户导入数据"
            st.success("电极坐标导入完成。")
        except Exception as exc:
            st.error(f"电极坐标导入失败：{exc}")
    if st.session_state.get("electrodes") is not None:
        st.metric("电极数量", len(st.session_state.electrodes))
        st.dataframe(st.session_state.electrodes.head(50), use_container_width=True)
        quality_messages("electrodes")

with tab_m:
    file = st.file_uploader("上传 ABMN 原始观测 CSV/XLSX", type=["csv", "xlsx", "xls"], key="measurement_upload")
    if file is not None:
        try:
            measurements, q = load_ert_measurements(file, st.session_state.get("electrodes"), file.name, st.session_state.get("inversion_settings"))
            st.session_state.ert_measurements = measurements
            st.session_state.quality["ert_measurements"] = q
            st.session_state.project.data_source_type = "用户导入数据"
            st.success("电法原始观测导入完成。")
        except Exception as exc:
            st.error(f"电法原始观测导入失败：{exc}")
    if st.session_state.get("ert_measurements") is not None:
        meas = st.session_state.ert_measurements
        c1, c2, c3 = st.columns(3)
        c1.metric("观测数量", len(meas))
        c2.metric("零电流数量", int((meas["current_a"] == 0).sum()))
        c3.metric("负视电阻率数量", int((meas["apparent_resistivity_ohm_m"] < 0).sum()))
        st.dataframe(meas.head(60), use_container_width=True)
        quality_messages("ert_measurements")
        if st.session_state.get("electrodes") is not None:
            try:
                survey = build_dc_survey(st.session_state.electrodes, meas)
                st.plotly_chart(plot_pseudosection(survey.measurements, "apparent_resistivity_ohm_m", "视电阻率伪剖面"), use_container_width=True)
            except Exception as exc:
                st.warning(f"伪剖面暂不可用：{exc}")
        st.download_button("导出清洗后观测 CSV", meas.to_csv(index=False).encode("utf-8-sig"), "cleaned_ert_measurements.csv", "text/csv")

st.info("若缺少 std，软件采用相对误差和电压误差下限构建默认误差模型，并在质量提示中明确显示假设。")
