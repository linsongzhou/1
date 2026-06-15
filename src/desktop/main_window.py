from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from PySide6.QtCore import Qt, QThreadPool, QUrl
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

try:
    from PySide6.QtWebEngineWidgets import QWebEngineView
except Exception:  # pragma: no cover - depends on local Qt install
    QWebEngineView = None

from src.core.constants import DEMO_DIR, EXPORTS_DIR, SOFTWARE_NAME_CN, SOFTWARE_VERSION
from src.core.project import ProjectConfig, demo_project_config
from src.core.settings import default_settings
from src.demo.generate_demo_data import generate_demo_data
from src.demo.generate_forward_demo import generate_forward_demo
from src.desktop.state import DesktopState
from src.desktop.table_utils import set_table_dataframe
from src.desktop.workers import FunctionWorker
from src.fusion.fusion_engine import run_fusion_pipeline
from src.inversion.ablation_study import run_ablation_study
from src.inversion.cooperative_engine import load_inversion_settings, run_cooperative_inversion
from src.inversion.validation import leave_one_borehole_out_validation, validation_summary
from src.io.borehole_loader import load_boreholes_file
from src.io.ert_electrode_loader import load_electrodes_file
from src.io.ert_loader import load_ert_file
from src.io.ert_measurement_loader import load_ert_measurements_file
from src.io.exporters import export_all_results
from src.io.insar_loader import load_insar_file
from src.io.terrain_loader import load_terrain_file
from src.optimization.borehole_recommender import recommend_boreholes
from src.reporting.html_report import build_inversion_html_report
from src.visualization.inversion_plots import inversion_scatter_3d
from src.visualization.plot_3d import build_3d_overview, save_figure_html


class GeoFusionDesktopWindow(QMainWindow):
    """PySide6 desktop shell that reuses GeoFusion3D core algorithms."""

    def __init__(self) -> None:
        super().__init__()
        self.state = DesktopState()
        self.thread_pool = QThreadPool.globalInstance()
        self.preview_html_path = EXPORTS_DIR / "desktop_preview.html"
        self.setWindowTitle(f"{SOFTWARE_NAME_CN} V{SOFTWARE_VERSION} 桌面版")
        self._build_ui()
        self._refresh_all()

    def _build_ui(self) -> None:
        root = QWidget()
        layout = QVBoxLayout(root)
        self.header = QLabel()
        self.header.setStyleSheet("font-size:16px;font-weight:600;color:#17324d;padding:6px;")
        layout.addWidget(self.header)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, stretch=1)
        self.tabs.addTab(self._build_project_tab(), "项目与数据")
        self.tabs.addTab(self._build_quick_tab(), "快速融合")
        self.tabs.addTab(self._build_inversion_tab(), "协同反演")
        self.tabs.addTab(self._build_analysis_tab(), "收敛残差与验证")
        self.tabs.addTab(self._build_preview_tab(), "三维预览")
        self.tabs.addTab(self._build_export_tab(), "成果导出")

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.status_label = QLabel("就绪")
        layout.addWidget(self.status_label)
        self.setCentralWidget(root)

    def _build_project_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        row = QHBoxLayout()
        btn_v1 = QPushButton("加载 V1.0 演示项目")
        btn_v1.clicked.connect(self.load_v1_demo)
        btn_v2 = QPushButton("加载 V2.0 正演合成项目")
        btn_v2.clicked.connect(self.load_v2_forward_demo)
        btn_export = QPushButton("打开导出目录")
        btn_export.clicked.connect(lambda: self._open_path(EXPORTS_DIR))
        row.addWidget(btn_v1)
        row.addWidget(btn_v2)
        row.addWidget(btn_export)
        row.addStretch(1)
        layout.addLayout(row)

        self.project_text = QTextEdit()
        self.project_text.setReadOnly(True)
        layout.addWidget(self.project_text, stretch=1)
        self.quality_table = QTableWidget()
        layout.addWidget(QLabel("数据质量摘要"))
        layout.addWidget(self.quality_table, stretch=1)
        return widget

    def _build_quick_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        row = QHBoxLayout()
        run_btn = QPushButton("开始 V1.0 快速融合")
        run_btn.clicked.connect(self.run_quick_fusion)
        row.addWidget(run_btn)
        row.addStretch(1)
        layout.addLayout(row)
        self.quick_text = QTextEdit()
        self.quick_text.setReadOnly(True)
        layout.addWidget(self.quick_text)
        self.quick_table = QTableWidget()
        layout.addWidget(self.quick_table, stretch=1)
        return widget

    def _build_inversion_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        form_group = QGroupBox("协同约束反演参数")
        form = QFormLayout(form_group)
        self.dx_spin = self._double_spin(20, 200, 75, 5)
        self.dy_spin = self._double_spin(20, 200, 75, 5)
        self.dz_spin = self._double_spin(8, 100, 35, 2)
        self.inner_iter_spin = self._int_spin(1, 80, 8)
        self.outer_iter_spin = self._int_spin(1, 30, 3)
        self.use_bh_check = QCheckBox("启用钻孔约束")
        self.use_bh_check.setChecked(True)
        self.use_insar_check = QCheckBox("启用 InSAR 先验")
        self.use_insar_check.setChecked(True)
        self.use_cg_check = QCheckBox("启用交叉梯度外层约束")
        self.use_cg_check.setChecked(True)
        form.addRow("dx / m", self.dx_spin)
        form.addRow("dy / m", self.dy_spin)
        form.addRow("dz / m", self.dz_spin)
        form.addRow("内层最大迭代", self.inner_iter_spin)
        form.addRow("外层最大迭代", self.outer_iter_spin)
        form.addRow(self.use_bh_check)
        form.addRow(self.use_insar_check)
        form.addRow(self.use_cg_check)
        layout.addWidget(form_group)
        run_btn = QPushButton("开始 V2.0 协同约束反演")
        run_btn.clicked.connect(self.run_cooperative_inversion_desktop)
        layout.addWidget(run_btn)
        self.inversion_text = QTextEdit()
        self.inversion_text.setReadOnly(True)
        layout.addWidget(self.inversion_text)
        self.inversion_table = QTableWidget()
        layout.addWidget(self.inversion_table, stretch=1)
        return widget

    def _build_analysis_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        row = QHBoxLayout()
        self.analysis_combo = QComboBox()
        self.analysis_combo.addItems(["收敛曲线", "残差记录", "高残差记录", "冲突区记录", "高不确定性区", "留一钻孔验证", "消融对比"])
        self.analysis_combo.currentTextChanged.connect(self.refresh_analysis_table)
        btn_validation = QPushButton("运行留一钻孔验证")
        btn_validation.clicked.connect(self.run_validation)
        btn_ablation = QPushButton("运行四组消融对比")
        btn_ablation.clicked.connect(self.run_ablation)
        row.addWidget(QLabel("结果表："))
        row.addWidget(self.analysis_combo)
        row.addWidget(btn_validation)
        row.addWidget(btn_ablation)
        row.addStretch(1)
        layout.addLayout(row)
        self.analysis_text = QTextEdit()
        self.analysis_text.setReadOnly(True)
        layout.addWidget(self.analysis_text)
        self.analysis_table = QTableWidget()
        layout.addWidget(self.analysis_table, stretch=1)
        return widget

    def _build_preview_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        row = QHBoxLayout()
        self.preview_mode = QComboBox()
        self.preview_mode.addItems(["V1 快速融合三维模型", "V2 电阻率模型", "V2 地质异常潜变量", "V2 冲突区", "V2 不确定性区", "V2 InSAR 地下先验"])
        btn_render = QPushButton("生成三维预览")
        btn_render.clicked.connect(self.render_preview)
        row.addWidget(QLabel("图层："))
        row.addWidget(self.preview_mode)
        row.addWidget(btn_render)
        row.addStretch(1)
        layout.addLayout(row)
        if QWebEngineView is not None:
            self.web_view = QWebEngineView()
            layout.addWidget(self.web_view, stretch=1)
            self.preview_text = None
        else:
            self.web_view = None
            self.preview_text = QTextEdit()
            self.preview_text.setReadOnly(True)
            layout.addWidget(self.preview_text, stretch=1)
        return widget

    def _build_export_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        row = QHBoxLayout()
        btn_v1 = QPushButton("导出 V1 快速融合成果")
        btn_v1.clicked.connect(self.export_quick_results)
        btn_v2 = QPushButton("导出 V2 协同反演成果")
        btn_v2.clicked.connect(self.export_inversion_results)
        row.addWidget(btn_v1)
        row.addWidget(btn_v2)
        row.addStretch(1)
        layout.addLayout(row)
        self.export_text = QTextEdit()
        self.export_text.setReadOnly(True)
        layout.addWidget(self.export_text, stretch=1)
        return widget

    def load_v1_demo(self) -> None:
        try:
            if not (DEMO_DIR / "terrain.csv").exists():
                generate_demo_data(DEMO_DIR)
            terrain, q_terrain = load_terrain_file(DEMO_DIR / "terrain.csv")
            insar, q_insar = load_insar_file(DEMO_DIR / "insar.csv")
            ert, q_ert = load_ert_file(DEMO_DIR / "ert_resistivity.csv")
            boreholes, q_bh = load_boreholes_file(DEMO_DIR / "boreholes.csv")
            self.state = DesktopState()
            self.state.project = demo_project_config()
            self.state.settings = default_settings()
            self.state.terrain = terrain
            self.state.insar = insar
            self.state.ert = ert
            self.state.boreholes = boreholes
            self.state.quality = {"terrain": q_terrain, "insar": q_insar, "ert": q_ert, "boreholes": q_bh}
            self._set_status("V1.0 演示项目已加载。")
            self._refresh_all()
        except Exception as exc:
            self._show_error("加载 V1.0 演示项目失败", exc)

    def load_v2_forward_demo(self) -> None:
        try:
            forward_dir = DEMO_DIR / "forward_v2"
            if not (forward_dir / "ert_measurements.csv").exists():
                generate_forward_demo(forward_dir)
            terrain, q_terrain = load_terrain_file(forward_dir / "terrain.csv")
            insar, q_insar = load_insar_file(forward_dir / "insar.csv")
            ert, q_ert = load_ert_file(forward_dir / "ert_resistivity_from_truth.csv")
            boreholes, q_bh = load_boreholes_file(forward_dir / "boreholes.csv")
            electrodes, q_elec = load_electrodes_file(forward_dir / "electrodes.csv")
            measurements, q_meas = load_ert_measurements_file(forward_dir / "ert_measurements.csv", electrodes)
            self.state = DesktopState()
            self.state.project = ProjectConfig(
                project_name="GeoFusion3D V2.0 正演合成演示项目",
                description="由确定性正演模型生成，仅用于测试桌面版协同约束反演流程。",
                data_source_type="正演合成演示数据",
                working_directory=str(forward_dir),
            )
            self.state.terrain = terrain
            self.state.insar = insar
            self.state.ert = ert
            self.state.boreholes = boreholes
            self.state.electrodes = electrodes
            self.state.ert_measurements = measurements
            self.state.inversion_settings = load_inversion_settings(forward_dir / "inversion_settings.json")
            self.state.quality = {"terrain": q_terrain, "insar": q_insar, "ert": q_ert, "boreholes": q_bh, "electrodes": q_elec, "ert_measurements": q_meas}
            self._sync_inversion_controls()
            self._set_status("V2.0 正演合成项目已加载。")
            self._refresh_all()
        except Exception as exc:
            self._show_error("加载 V2.0 正演合成项目失败", exc)

    def run_quick_fusion(self) -> None:
        if not all(x is not None for x in [self.state.terrain, self.state.insar, self.state.ert, self.state.boreholes]):
            self._warn("请先加载 V1.0 或 V2.0 演示项目。")
            return

        def job(progress=None):
            result = run_fusion_pipeline(self.state.terrain, self.state.insar, self.state.ert, self.state.boreholes, self.state.settings, progress=progress)
            recs = recommend_boreholes(result.model, self.state.boreholes, self.state.settings)
            return result, recs

        self._start_worker(job, self._quick_finished, "正在运行 V1.0 快速融合...")

    def run_cooperative_inversion_desktop(self) -> None:
        if not all(x is not None for x in [self.state.terrain, self.state.insar, self.state.boreholes, self.state.electrodes, self.state.ert_measurements]):
            self._warn("请先加载 V2.0 正演合成项目，或导入完整 V2 数据。")
            return
        self._update_inversion_settings_from_controls()

        def job(progress=None):
            return run_cooperative_inversion(
                self.state.electrodes,
                self.state.ert_measurements,
                self.state.terrain,
                self.state.insar,
                self.state.boreholes,
                self.state.inversion_settings,
                progress=progress,
            )

        self._start_worker(job, self._inversion_finished, "正在运行 V2.0 协同约束反演...")

    def run_validation(self) -> None:
        if self.state.inversion_result is None or self.state.boreholes is None:
            self._warn("请先运行 V2.0 协同约束反演。")
            return
        validation = leave_one_borehole_out_validation(self.state.inversion_result.model_dataframe, self.state.boreholes)
        self.state.validation_results = validation
        summary = validation_summary(validation)
        self.analysis_text.setPlainText(f"留一钻孔验证完成，样本数 {summary['sample_count']}，准确率 {summary['leave_one_borehole_out_accuracy']:.2%}")
        self.analysis_combo.setCurrentText("留一钻孔验证")
        self.refresh_analysis_table()

    def run_ablation(self) -> None:
        if not all(x is not None for x in [self.state.terrain, self.state.insar, self.state.ert, self.state.boreholes, self.state.electrodes, self.state.ert_measurements]):
            self._warn("请先加载 V2.0 正演合成项目。")
            return

        def job(progress=None):
            true_model = None
            if self.state.project:
                true_path = Path(self.state.project.working_directory) / "true_model.csv"
                if true_path.exists():
                    true_model = pd.read_csv(true_path)
            return run_ablation_study(
                self.state.terrain,
                self.state.insar,
                self.state.ert,
                self.state.boreholes,
                self.state.electrodes,
                self.state.ert_measurements,
                self.state.inversion_settings,
                true_model,
            )

        self._start_worker(job, self._ablation_finished, "正在运行四组方法消融对比...")

    def render_preview(self) -> None:
        try:
            mode = self.preview_mode.currentText()
            if mode.startswith("V1"):
                if self.state.quick_result is None:
                    self._warn("请先运行 V1.0 快速融合。")
                    return
                fig = build_3d_overview(
                    self.state.terrain,
                    self.state.insar,
                    self.state.ert,
                    self.state.boreholes,
                    self.state.quick_result.model,
                    self.state.recommendations,
                )
            else:
                if self.state.inversion_result is None:
                    self._warn("请先运行 V2.0 协同约束反演。")
                    return
                value_map = {
                    "V2 电阻率模型": "resistivity_ohm_m",
                    "V2 地质异常潜变量": "geological_latent_g",
                    "V2 冲突区": "conflict_score",
                    "V2 不确定性区": "uncertainty_score",
                    "V2 InSAR 地下先验": "insar_activity_prior",
                }
                value = value_map[mode]
                threshold = 0.45 if value != "resistivity_ohm_m" else None
                fig = inversion_scatter_3d(self.state.inversion_result.model_dataframe, value, mode, threshold=threshold)
            save_figure_html(fig, self.preview_html_path)
            if self.web_view is not None:
                self.web_view.load(QUrl.fromLocalFile(str(self.preview_html_path.resolve())))
            elif self.preview_text is not None:
                self.preview_text.setPlainText(f"三维 HTML 已生成：{self.preview_html_path}")
            self._set_status(f"三维预览已生成：{self.preview_html_path}")
        except Exception as exc:
            self._show_error("生成三维预览失败", exc)

    def export_quick_results(self) -> None:
        if self.state.quick_result is None:
            self._warn("请先运行 V1.0 快速融合。")
            return
        try:
            outputs = export_all_results(
                self.state.project or demo_project_config(),
                self.state.settings,
                self.state.terrain,
                self.state.insar,
                self.state.ert,
                self.state.boreholes,
                self.state.quick_result.model,
                self.state.recommendations,
                None,
                self.state.quality,
            )
            self.export_text.setPlainText("\n".join(f"{k}: {v}" for k, v in outputs.items()))
            self._set_status("V1.0 快速融合成果已导出。")
        except Exception as exc:
            self._show_error("导出 V1.0 成果失败", exc)

    def export_inversion_results(self) -> None:
        if self.state.inversion_result is None:
            self._warn("请先运行 V2.0 协同约束反演。")
            return
        try:
            out_dir = EXPORTS_DIR / f"desktop_v2_inversion_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            out_dir.mkdir(parents=True, exist_ok=True)
            result = self.state.inversion_result
            result.model_dataframe.to_csv(out_dir / "v2_cooperative_model.csv", index=False, encoding="utf-8-sig")
            result.convergence.to_csv(out_dir / "v2_convergence.csv", index=False, encoding="utf-8-sig")
            result.residual_table.to_csv(out_dir / "v2_residuals.csv", index=False, encoding="utf-8-sig")
            result.conflict_table.to_csv(out_dir / "v2_conflicts.csv", index=False, encoding="utf-8-sig")
            result.uncertainty_table.to_csv(out_dir / "v2_uncertainty_zones.csv", index=False, encoding="utf-8-sig")
            if self.state.ablation_table is not None:
                self.state.ablation_table.to_csv(out_dir / "v2_ablation_study.csv", index=False, encoding="utf-8-sig")
            if self.state.validation_results is not None:
                self.state.validation_results.to_csv(out_dir / "v2_leave_one_borehole_out.csv", index=False, encoding="utf-8-sig")
            report = build_inversion_html_report(self.state.project or ProjectConfig(project_name="桌面版项目"), result, self.state.ablation_table, self.state.validation_results)
            (out_dir / "v2_inversion_report.html").write_text(report, encoding="utf-8")
            self.export_text.setPlainText(f"V2.0 反演成果已导出：\n{out_dir}")
            self._set_status("V2.0 协同反演成果已导出。")
        except Exception as exc:
            self._show_error("导出 V2.0 成果失败", exc)

    def refresh_analysis_table(self) -> None:
        result = self.state.inversion_result
        name = self.analysis_combo.currentText()
        df = None
        if result is not None:
            if name == "收敛曲线":
                df = result.convergence
            elif name == "残差记录":
                df = result.residual_table
            elif name == "高残差记录":
                df = result.high_residual_table
            elif name == "冲突区记录":
                df = result.conflict_table
            elif name == "高不确定性区":
                df = result.uncertainty_table
        if name == "留一钻孔验证":
            df = self.state.validation_results
        elif name == "消融对比":
            df = self.state.ablation_table
        set_table_dataframe(self.analysis_table, df)

    def _quick_finished(self, payload: tuple[Any, pd.DataFrame]) -> None:
        result, recs = payload
        self.state.quick_result = result
        self.state.recommendations = recs
        summary = result.summary
        self.quick_text.setPlainText(json.dumps(summary, ensure_ascii=False, indent=2))
        counts = pd.DataFrame([{"类别": k, "体素数": v} for k, v in summary.get("category_counts", {}).items()])
        set_table_dataframe(self.quick_table, counts)
        self._set_status("V1.0 快速融合完成。")

    def _inversion_finished(self, result: Any) -> None:
        self.state.inversion_result = result
        self.inversion_text.setPlainText(
            f"后端：{result.backend_name}\n"
            f"体素数量：{result.mesh.n_cells}\n"
            f"观测数量：{result.survey.n_data}\n"
            f"收敛状态：{result.convergence_status.reason}\n"
            f"高冲突记录：{len(result.conflict_table)}\n"
            f"高残差记录：{len(result.high_residual_table)}"
        )
        set_table_dataframe(self.inversion_table, result.comparison)
        self.refresh_analysis_table()
        self._set_status("V2.0 协同约束反演完成。")

    def _ablation_finished(self, payload: tuple[pd.DataFrame, dict[str, Any]]) -> None:
        table, outputs = payload
        self.state.ablation_table = table
        self.state.ablation_outputs = outputs
        if "cooperative" in outputs:
            self.state.inversion_result = outputs["cooperative"]
        self.analysis_combo.setCurrentText("消融对比")
        self.refresh_analysis_table()
        self.analysis_text.setPlainText("四组方法消融对比已完成。")
        self._set_status("消融对比完成。")

    def _start_worker(self, fn, callback, message: str) -> None:
        self.progress.setValue(0)
        self._set_status(message)
        worker = FunctionWorker(fn)
        worker.signals.progress.connect(self._on_worker_progress)
        worker.signals.result.connect(callback)
        worker.signals.error.connect(lambda text: self._show_error("后台任务失败", text))
        worker.signals.finished.connect(lambda: self.progress.setValue(100))
        self.thread_pool.start(worker)

    def _on_worker_progress(self, message: str, value: float) -> None:
        self._set_status(message)
        self.progress.setValue(int(max(0, min(1, value)) * 100))

    def _refresh_all(self) -> None:
        self.header.setText(f"{SOFTWARE_NAME_CN} V{SOFTWARE_VERSION} 桌面版 | 当前项目：{self.state.project_name} | 数据来源：{self.state.data_source_type}")
        self.project_text.setPlainText(self._project_summary())
        set_table_dataframe(self.quality_table, self._quality_dataframe())
        self.refresh_analysis_table()

    def _project_summary(self) -> str:
        rows = [
            f"项目名称：{self.state.project_name}",
            f"数据来源：{self.state.data_source_type}",
            f"地形点：{0 if self.state.terrain is None else len(self.state.terrain)}",
            f"InSAR 点：{0 if self.state.insar is None else len(self.state.insar)}",
            f"外部电阻率点：{0 if self.state.ert is None else len(self.state.ert)}",
            f"钻孔分层：{0 if self.state.boreholes is None else len(self.state.boreholes)}",
            f"电极数量：{0 if self.state.electrodes is None else len(self.state.electrodes)}",
            f"原始电法观测：{0 if self.state.ert_measurements is None else len(self.state.ert_measurements)}",
            "",
            "提示：桌面版复用 Web 版核心算法模块，InSAR 地下传播场属于建模先验，不是直接观测结果。",
        ]
        return "\n".join(rows)

    def _quality_dataframe(self) -> pd.DataFrame:
        rows = []
        for dataset, info in self.state.quality.items():
            rows.append(
                {
                    "数据集": dataset,
                    "行数": info.get("row_count", info.get("measurement_count", "")),
                    "消息": "；".join(info.get("messages", [])),
                    "警告": "；".join(info.get("warnings", [])),
                    "假设": "；".join(info.get("assumptions", [])),
                }
            )
        return pd.DataFrame(rows)

    def _sync_inversion_controls(self) -> None:
        settings = self.state.inversion_settings
        self.dx_spin.setValue(float(settings["mesh"]["dx"]))
        self.dy_spin.setValue(float(settings["mesh"]["dy"]))
        self.dz_spin.setValue(float(settings["mesh"]["dz"]))
        self.inner_iter_spin.setValue(int(settings["optimizer"]["max_iterations"]))
        self.outer_iter_spin.setValue(int(settings["cooperative"]["maximum_outer_iterations"]))
        self.use_bh_check.setChecked(bool(settings["cooperative"]["borehole_constraints_enabled"]))
        self.use_insar_check.setChecked(bool(settings["cooperative"]["insar_prior_enabled"]))
        self.use_cg_check.setChecked(bool(settings["cooperative"]["cross_gradient_enabled"]))

    def _update_inversion_settings_from_controls(self) -> None:
        s = self.state.inversion_settings
        s["mesh"]["dx"] = self.dx_spin.value()
        s["mesh"]["dy"] = self.dy_spin.value()
        s["mesh"]["dz"] = self.dz_spin.value()
        s["optimizer"]["max_iterations"] = self.inner_iter_spin.value()
        s["cooperative"]["maximum_outer_iterations"] = self.outer_iter_spin.value()
        s["cooperative"]["borehole_constraints_enabled"] = self.use_bh_check.isChecked()
        s["cooperative"]["insar_prior_enabled"] = self.use_insar_check.isChecked()
        s["cooperative"]["cross_gradient_enabled"] = self.use_cg_check.isChecked()
        self.state.inversion_settings = s

    def _double_spin(self, minimum: float, maximum: float, value: float, step: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setSingleStep(step)
        spin.setDecimals(2)
        return spin

    def _int_spin(self, minimum: int, maximum: int, value: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        return spin

    def _set_status(self, text: str) -> None:
        self.status_label.setText(text)
        self.header.setText(f"{SOFTWARE_NAME_CN} V{SOFTWARE_VERSION} 桌面版 | 当前项目：{self.state.project_name} | 数据来源：{self.state.data_source_type}")

    def _warn(self, text: str) -> None:
        QMessageBox.warning(self, "提示", text)

    def _show_error(self, title: str, exc: Any) -> None:
        QMessageBox.critical(self, title, str(exc))
        self._set_status(f"{title}：{exc}")

    def _open_path(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("win"):
            subprocess.Popen(["explorer", str(path)])
        else:
            QFileDialog.getExistingDirectory(self, "目录", str(path))

