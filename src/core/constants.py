from pathlib import Path

SOFTWARE_NAME_CN = "InSAR—高密度电法—钻孔多源协同三维地质建模软件"
SOFTWARE_NAME_EN = "GeoFusion3D"
SOFTWARE_VERSION = "2.0.0"
DEMO_WARNING = "演示项目：数据由程序自动生成，仅用于展示软件流程，不代表任何真实工程。"
FORWARD_DEMO_WARNING = "演示项目：数据由正演模型生成，仅用于测试软件流程和算法性能，不代表真实工程结论。"
DEMO_DATA_NOTICE = "当前使用演示数据，仅用于软件功能展示，不代表真实工程结论。"
ENGINEERING_NOTICE = "结果仅用于辅助分析，实际工程解释需结合现场调查和专业判断。"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
DEMO_DIR = DATA_DIR / "demo"
PROJECTS_DIR = DATA_DIR / "projects"
EXPORTS_DIR = DATA_DIR / "exports"
LOG_PATH = PROJECT_ROOT / "geofusion3d.log"

REQUIRED_INSAR_COLUMNS = [
    "point_id",
    "x",
    "y",
    "elevation",
    "velocity_mm_year",
    "cumulative_displacement_mm",
    "coherence",
]

REQUIRED_ERT_COLUMNS = ["x", "y", "z", "resistivity_ohm_m"]

REQUIRED_BOREHOLE_COLUMNS = [
    "borehole_id",
    "x",
    "y",
    "collar_elevation",
    "top_depth",
    "bottom_depth",
    "lithology",
]

REQUIRED_TERRAIN_COLUMNS = ["x", "y", "elevation"]

REQUIRED_ELECTRODE_COLUMNS = ["electrode_id", "x", "y", "z"]

REQUIRED_ERT_MEASUREMENT_COLUMNS = [
    "measurement_id",
    "a_id",
    "b_id",
    "m_id",
    "n_id",
    "current_a",
    "voltage_v",
]

MODEL_CATEGORIES = [
    "known_lithology",
    "normal_zone",
    "low_resistivity_anomaly",
    "high_resistivity_anomaly",
    "active_anomaly_zone",
    "conflict_zone",
    "high_uncertainty_zone",
]
