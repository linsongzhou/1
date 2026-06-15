from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.core.session_state import sidebar_flow, top_project_bar
from src.inversion.ablation_study import run_ablation_study
from src.inversion.validation import leave_one_borehole_out_validation, validation_summary

st.set_page_config(page_title="方法对比与验证 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()
st.title("方法对比与留一钻孔验证")

ready = all(st.session_state.get(k) is not None for k in ["terrain", "insar", "ert", "boreholes", "electrodes", "ert_measurements"])
if st.button("运行四组方法消融对比", type="primary", disabled=not ready):
    try:
        true_path = Path(st.session_state.project.working_directory) / "true_model.csv"
        true_model = pd.read_csv(true_path) if true_path.exists() else None
        table, outputs = run_ablation_study(
            st.session_state.terrain,
            st.session_state.insar,
            st.session_state.ert,
            st.session_state.boreholes,
            st.session_state.electrodes,
            st.session_state.ert_measurements,
            st.session_state.inversion_settings,
            true_model,
        )
        st.session_state.ablation_table = table
        st.session_state.ablation_outputs = outputs
        if "cooperative" in outputs:
            st.session_state.inversion_result = outputs["cooperative"]
        st.success("消融对比完成。")
    except Exception as exc:
        st.error(f"消融对比失败：{exc}")

if not ready:
    st.warning("请先加载 V2.0 正演合成项目，或导入全部 V2 数据。")

table = st.session_state.get("ablation_table")
if table is not None:
    st.subheader("四种方法对比表")
    st.dataframe(table, use_container_width=True)
    numeric = table.select_dtypes("number")
    if not numeric.empty:
        metric = st.selectbox("选择评价指标", numeric.columns.tolist())
        fig = px.bar(table, x="method", y=metric, title=f"{metric} 对比", labels={"method": "方法", metric: metric})
        st.plotly_chart(fig, use_container_width=True)
    st.download_button("导出消融对比 CSV", table.to_csv(index=False).encode("utf-8-sig"), "ablation_study.csv", "text/csv")

result = st.session_state.get("inversion_result")
if result is not None and st.session_state.get("boreholes") is not None:
    validation = leave_one_borehole_out_validation(result.model_dataframe, st.session_state.boreholes)
    st.session_state.validation_results = validation
    summary = validation_summary(validation)
    st.subheader("留一钻孔验证")
    st.metric("异常识别/岩性近似准确率", f"{summary['leave_one_borehole_out_accuracy']:.2%}" if summary["sample_count"] else "无")
    st.dataframe(validation, use_container_width=True)
    st.download_button("导出留一钻孔验证 CSV", validation.to_csv(index=False).encode("utf-8-sig"), "leave_one_borehole_out.csv", "text/csv")

