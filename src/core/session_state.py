from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from src.core.constants import DEMO_DIR, DEMO_WARNING, FORWARD_DEMO_WARNING, SOFTWARE_NAME_CN, SOFTWARE_VERSION
from src.core.project import ProjectConfig, default_runtime_state, demo_project_config, ensure_runtime_dirs, new_project
from src.core.settings import default_settings, load_settings
from src.demo.generate_demo_data import generate_demo_data
from src.demo.generate_forward_demo import generate_forward_demo
from src.inversion.cooperative_engine import load_inversion_settings
from src.io.borehole_loader import load_boreholes_file
from src.io.ert_electrode_loader import load_electrodes_file
from src.io.ert_loader import load_ert_file
from src.io.ert_measurement_loader import load_ert_measurements_file
from src.io.insar_loader import load_insar_file
from src.io.terrain_loader import load_terrain_file


STATE_KEYS = [
    "project",
    "settings",
    "terrain",
    "insar",
    "ert",
    "boreholes",
    "electrodes",
    "ert_measurements",
    "inversion_settings",
    "quality",
    "grid",
    "model",
    "recommendations",
    "section",
    "inversion_result",
    "ablation_table",
    "ablation_outputs",
    "validation_results",
    "model_status",
]


def init_app_state() -> None:
    ensure_runtime_dirs()
    defaults = default_runtime_state()
    defaults.update(
        {
            "electrodes": None,
            "ert_measurements": None,
            "inversion_settings": load_inversion_settings(),
            "inversion_result": None,
            "ablation_table": None,
            "ablation_outputs": None,
            "validation_results": None,
        }
    )
    for key in STATE_KEYS:
        if key not in st.session_state:
            st.session_state[key] = defaults.get(key)


def reset_to_new_project(name: str = "新建项目") -> None:
    st.session_state.project = new_project(name)
    st.session_state.settings = default_settings()
    st.session_state.inversion_settings = load_inversion_settings()
    for key in [
        "terrain",
        "insar",
        "ert",
        "boreholes",
        "electrodes",
        "ert_measurements",
        "grid",
        "model",
        "recommendations",
        "section",
        "inversion_result",
        "ablation_table",
        "ablation_outputs",
        "validation_results",
    ]:
        st.session_state[key] = None
    st.session_state.quality = {}
    st.session_state.model_status = "未计算"


def load_demo_project() -> None:
    if not (DEMO_DIR / "terrain.csv").exists():
        generate_demo_data(DEMO_DIR)
    project = demo_project_config()
    settings_path = DEMO_DIR / "settings.json"
    settings = load_settings(settings_path) if settings_path.exists() else default_settings()
    terrain, q_terrain = load_terrain_file(DEMO_DIR / "terrain.csv")
    insar, q_insar = load_insar_file(DEMO_DIR / "insar.csv")
    ert, q_ert = load_ert_file(DEMO_DIR / "ert_resistivity.csv")
    boreholes, q_bh = load_boreholes_file(DEMO_DIR / "boreholes.csv")
    st.session_state.project = project
    st.session_state.settings = settings
    st.session_state.terrain = terrain
    st.session_state.insar = insar
    st.session_state.ert = ert
    st.session_state.boreholes = boreholes
    st.session_state.electrodes = None
    st.session_state.ert_measurements = None
    st.session_state.quality = {"terrain": q_terrain, "insar": q_insar, "ert": q_ert, "boreholes": q_bh}
    st.session_state.grid = None
    st.session_state.model = None
    st.session_state.recommendations = None
    st.session_state.section = None
    st.session_state.inversion_result = None
    st.session_state.ablation_table = None
    st.session_state.ablation_outputs = None
    st.session_state.validation_results = None
    st.session_state.model_status = "已加载演示数据，待计算"


def load_forward_demo_project() -> None:
    forward_dir = DEMO_DIR / "forward_v2"
    if not (forward_dir / "ert_measurements.csv").exists():
        generate_forward_demo(forward_dir)
    terrain, q_terrain = load_terrain_file(forward_dir / "terrain.csv")
    insar, q_insar = load_insar_file(forward_dir / "insar.csv")
    ert, q_ert = load_ert_file(forward_dir / "ert_resistivity_from_truth.csv")
    boreholes, q_bh = load_boreholes_file(forward_dir / "boreholes.csv")
    electrodes, q_elec = load_electrodes_file(forward_dir / "electrodes.csv")
    measurements, q_meas = load_ert_measurements_file(forward_dir / "ert_measurements.csv", electrodes)
    st.session_state.project = ProjectConfig(
        project_name="GeoFusion3D V2.0 正演合成演示项目",
        description="由确定性正演模型生成，仅用于测试协同约束反演流程和算法性能。",
        data_source_type="正演合成演示数据",
        working_directory=str(forward_dir),
        files={
            "terrain": str(forward_dir / "terrain.csv"),
            "insar": str(forward_dir / "insar.csv"),
            "ert": str(forward_dir / "ert_resistivity_from_truth.csv"),
            "borehole": str(forward_dir / "boreholes.csv"),
            "electrodes": str(forward_dir / "electrodes.csv"),
            "measurements": str(forward_dir / "ert_measurements.csv"),
            "settings": str(forward_dir / "inversion_settings.json"),
        },
    )
    st.session_state.terrain = terrain
    st.session_state.insar = insar
    st.session_state.ert = ert
    st.session_state.boreholes = boreholes
    st.session_state.electrodes = electrodes
    st.session_state.ert_measurements = measurements
    st.session_state.inversion_settings = load_inversion_settings(forward_dir / "inversion_settings.json")
    st.session_state.quality = {
        "terrain": q_terrain,
        "insar": q_insar,
        "ert": q_ert,
        "boreholes": q_bh,
        "electrodes": q_elec,
        "ert_measurements": q_meas,
    }
    st.session_state.grid = None
    st.session_state.model = None
    st.session_state.recommendations = None
    st.session_state.section = None
    st.session_state.inversion_result = None
    st.session_state.ablation_table = None
    st.session_state.ablation_outputs = None
    st.session_state.validation_results = None
    st.session_state.model_status = "已加载 V2.0 正演合成数据，待协同反演"


def duplicate_demo_project() -> Path:
    if not (DEMO_DIR / "terrain.csv").exists():
        generate_demo_data(DEMO_DIR)
    target = DEMO_DIR.parent / "projects" / f"demo_copy_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(DEMO_DIR, target)
    return target


def top_project_bar() -> None:
    init_app_state()
    project: ProjectConfig = st.session_state.project
    st.caption(f"{SOFTWARE_NAME_CN} V{SOFTWARE_VERSION}")
    st.markdown(f"**当前项目：** {project.project_name}　　**数据来源：** {project.data_source_type}　　**模型状态：** {st.session_state.model_status}")
    if project.data_source_type == "演示数据":
        st.warning(DEMO_WARNING)
    if project.data_source_type == "正演合成演示数据":
        st.warning(FORWARD_DEMO_WARNING)


def sidebar_flow() -> None:
    with st.sidebar:
        st.markdown("### 操作流程")
        steps = [
            "1. 项目管理",
            "2. 数据导入",
            "3. 参数设置",
            "4A. 快速融合模式",
            "4B. 协同约束反演",
            "4C. 层析成像法",
            "5. 收敛与残差",
            "6. 方法对比与验证",
            "7. 三维可视化",
            "8. 成果导出",
        ]
        for step in steps:
            st.write(step)
        st.divider()
        if st.button("加载 V1.0 演示项目", use_container_width=True, key="sidebar_load_v1_demo"):
            load_demo_project()
            st.success("V1.0 快速融合演示项目已加载。")
        if st.button("加载 V2.0 正演合成项目", use_container_width=True, key="sidebar_load_v2_forward_demo"):
            load_forward_demo_project()
            st.success("V2.0 正演合成项目已加载。")


def data_metrics() -> dict[str, Any]:
    terrain = st.session_state.get("terrain")
    insar = st.session_state.get("insar")
    ert = st.session_state.get("ert")
    boreholes = st.session_state.get("boreholes")
    model = st.session_state.get("model")
    electrodes = st.session_state.get("electrodes")
    measurements = st.session_state.get("ert_measurements")
    inversion = st.session_state.get("inversion_result")
    return {
        "terrain_count": 0 if terrain is None else len(terrain),
        "insar_count": 0 if insar is None else len(insar),
        "ert_count": 0 if ert is None else len(ert),
        "electrode_count": 0 if electrodes is None else len(electrodes),
        "ert_measurement_count": 0 if measurements is None else len(measurements),
        "borehole_count": 0 if boreholes is None else boreholes["borehole_id"].nunique(),
        "voxel_count": 0 if model is None else len(model),
        "inversion_cell_count": 0 if inversion is None else inversion.mesh.n_cells,
        "grid_shape": _grid_shape(model),
    }


def _grid_shape(model) -> str:
    if model is None or getattr(model, "empty", True):
        return "未建立"
    return f"{model['x'].nunique()} × {model['y'].nunique()} × {model['z'].nunique()}"


def quality_messages(name: str) -> None:
    q = st.session_state.get("quality", {}).get(name)
    if not q:
        st.info("暂无质量检查结果。")
        return
    for msg in q.get("messages", []):
        st.success(msg)
    for warn in q.get("warnings", []):
        st.warning(warn)
    if q.get("assumptions"):
        for assumption in q["assumptions"]:
            st.info(assumption)
    if q.get("missing_values"):
        st.warning(f"缺失值统计：{q['missing_values']}")
