from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.core.constants import EXPORTS_DIR, LOG_PATH, SOFTWARE_NAME_CN, SOFTWARE_VERSION
from src.core.project import ProjectConfig, export_metadata
from src.core.settings import save_settings
from src.reporting.html_report import build_html_report
from src.visualization.plot_3d import build_3d_overview, save_figure_html


def timestamped_export_dir(project_name: str) -> Path:
    safe_name = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in project_name)
    target = EXPORTS_DIR / f"{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    target.mkdir(parents=True, exist_ok=True)
    return target


def export_dataframe(df: pd.DataFrame | None, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if df is None:
        df = pd.DataFrame()
    out = df.copy()
    if metadata:
        for key, value in metadata.items():
            out.insert(0, key, value)
    out.to_csv(target, index=False, encoding="utf-8-sig")
    return target


def export_summary_xlsx(
    path: str | Path,
    config: ProjectConfig,
    settings: dict[str, Any],
    quality: dict[str, Any],
    model: pd.DataFrame | None,
    recommendations: pd.DataFrame | None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(target, engine="openpyxl") as writer:
        pd.DataFrame([export_metadata(config)]).to_excel(writer, sheet_name="导出信息", index=False)
        pd.DataFrame(_flatten_settings(settings)).to_excel(writer, sheet_name="参数", index=False)
        pd.DataFrame(_quality_rows(quality)).to_excel(writer, sheet_name="数据质量", index=False)
        if model is not None and not model.empty:
            model["final_category"].value_counts().rename_axis("类别").reset_index(name="体素数").to_excel(writer, sheet_name="模型统计", index=False)
        if recommendations is not None:
            recommendations.to_excel(writer, sheet_name="推荐钻孔", index=False)
    return target


def export_all_results(
    config: ProjectConfig,
    settings: dict[str, Any],
    terrain: pd.DataFrame | None,
    insar: pd.DataFrame | None,
    ert: pd.DataFrame | None,
    boreholes: pd.DataFrame | None,
    model: pd.DataFrame | None,
    recommendations: pd.DataFrame | None,
    section: pd.DataFrame | None,
    quality: dict[str, Any],
) -> dict[str, Path]:
    export_dir = timestamped_export_dir(config.project_name)
    metadata = export_metadata(config)
    outputs: dict[str, Path] = {}
    project_json = export_dir / "project_config.json"
    with project_json.open("w", encoding="utf-8") as f:
        json.dump(config.to_dict(), f, ensure_ascii=False, indent=2)
    outputs["项目配置 JSON"] = project_json
    outputs["软件参数 JSON"] = save_settings(settings, export_dir / "settings.json")
    outputs["InSAR 预处理结果 CSV"] = export_dataframe(insar, export_dir / "insar_preprocessed.csv", metadata)
    outputs["电阻率插值结果 CSV"] = export_dataframe(model[["x", "y", "z", "resistivity_ohm_m", "ert_confidence"]] if model is not None and not model.empty else None, export_dir / "ert_interpolated.csv", metadata)
    outputs["钻孔标准化结果 CSV"] = export_dataframe(boreholes, export_dir / "boreholes_standardized.csv", metadata)
    outputs["融合体素模型 CSV"] = export_dataframe(model, export_dir / "fusion_voxel_model.csv", metadata)
    outputs["推荐钻孔 CSV"] = export_dataframe(recommendations, export_dir / "recommended_boreholes.csv", metadata)
    outputs["剖面数据 CSV"] = export_dataframe(section, export_dir / "section_data.csv", metadata)
    fig = build_3d_overview(terrain, insar, ert, boreholes, model, recommendations)
    outputs["三维交互模型 HTML"] = save_figure_html(fig, export_dir / "interactive_3d_model.html")
    outputs["模型统计摘要 XLSX"] = export_summary_xlsx(export_dir / "model_summary.xlsx", config, settings, quality, model, recommendations)
    report_html = build_html_report(config, settings, quality, model, recommendations)
    report_path = export_dir / "analysis_report.html"
    report_path.write_text(report_html, encoding="utf-8")
    outputs["HTML 分析报告"] = report_path
    log_copy = export_dir / "software_runtime_log.txt"
    if LOG_PATH.exists():
        log_copy.write_text(LOG_PATH.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")
    else:
        log_copy.write_text("暂无运行日志。", encoding="utf-8")
    outputs["软件运行日志 TXT"] = log_copy
    return outputs


def _flatten_settings(settings: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for section, values in settings.items():
        if isinstance(values, dict):
            for key, value in values.items():
                rows.append({"section": section, "key": key, "value": value})
    return rows


def _quality_rows(quality: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for dataset, info in quality.items():
        rows.append({"dataset": dataset, "item": "summary", "value": json.dumps(info, ensure_ascii=False)})
    return rows


def export_run_log_line(message: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} {SOFTWARE_NAME_CN} V{SOFTWARE_VERSION} {message}\n")

