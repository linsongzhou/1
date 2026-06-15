from __future__ import annotations

import streamlit as st

from src.core.session_state import sidebar_flow, top_project_bar
from src.io.exporters import export_all_results
from src.reporting.html_report import build_inversion_html_report

st.set_page_config(page_title="成果导出 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()
st.title("成果导出")

st.markdown(
    "导出内容包含项目配置、参数、预处理数据、融合体素模型、推荐钻孔、剖面数据、三维 HTML、统计摘要、HTML 报告和运行日志。"
)
if st.button("一键导出全部成果", type="primary", use_container_width=True):
    try:
        outputs = export_all_results(
            config=st.session_state.project,
            settings=st.session_state.settings,
            terrain=st.session_state.get("terrain"),
            insar=st.session_state.get("insar"),
            ert=st.session_state.get("ert"),
            boreholes=st.session_state.get("boreholes"),
            model=st.session_state.get("model"),
            recommendations=st.session_state.get("recommendations"),
            section=st.session_state.get("section"),
            quality=st.session_state.get("quality", {}),
        )
        st.session_state.latest_outputs = outputs
        st.success("成果导出完成。")
    except Exception as exc:
        st.error(f"导出失败：{exc}")

outputs = st.session_state.get("latest_outputs", {})
if outputs:
    for name, path in outputs.items():
        st.write(f"**{name}**：{path}")
        if path.exists() and path.is_file():
            mime = "text/html" if path.suffix.lower() == ".html" else "application/octet-stream"
            st.download_button(f"下载 {name}", path.read_bytes(), path.name, mime=mime, key=str(path))

st.warning("所有导出结果均包含项目名称、导出时间、软件版本和数据来源类型。报告中的结论仅用于辅助分析。")

inversion_result = st.session_state.get("inversion_result")
if inversion_result is not None:
    st.subheader("V2.0 协同约束反演成果导出")
    if st.button("导出 V2.0 反演成果", use_container_width=True):
        from src.core.constants import EXPORTS_DIR
        from datetime import datetime

        out_dir = EXPORTS_DIR / f"V2_inversion_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        out_dir.mkdir(parents=True, exist_ok=True)
        inversion_result.model_dataframe.to_csv(out_dir / "v2_cooperative_model.csv", index=False, encoding="utf-8-sig")
        inversion_result.convergence.to_csv(out_dir / "v2_convergence.csv", index=False, encoding="utf-8-sig")
        inversion_result.residual_table.to_csv(out_dir / "v2_residuals.csv", index=False, encoding="utf-8-sig")
        inversion_result.conflict_table.to_csv(out_dir / "v2_conflicts.csv", index=False, encoding="utf-8-sig")
        inversion_result.uncertainty_table.to_csv(out_dir / "v2_uncertainty_zones.csv", index=False, encoding="utf-8-sig")
        if st.session_state.get("ablation_table") is not None:
            st.session_state.ablation_table.to_csv(out_dir / "v2_ablation_study.csv", index=False, encoding="utf-8-sig")
        if st.session_state.get("validation_results") is not None:
            st.session_state.validation_results.to_csv(out_dir / "v2_leave_one_borehole_out.csv", index=False, encoding="utf-8-sig")
        report = build_inversion_html_report(st.session_state.project, inversion_result, st.session_state.get("ablation_table"), st.session_state.get("validation_results"))
        (out_dir / "v2_inversion_report.html").write_text(report, encoding="utf-8")
        st.success(f"V2.0 反演成果已导出：{out_dir}")
