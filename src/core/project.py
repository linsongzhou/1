from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .constants import DEMO_DIR, EXPORTS_DIR, PROJECTS_DIR, SOFTWARE_VERSION
from .settings import default_settings


@dataclass
class ProjectConfig:
    project_name: str = "未命名项目"
    description: str = ""
    coordinate_unit: str = "m"
    elevation_unit: str = "m"
    coordinate_system_note: str = "本地工程坐标系"
    working_directory: str = str(PROJECTS_DIR)
    software_version: str = SOFTWARE_VERSION
    data_source_type: str = "未加载"
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    files: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProjectConfig":
        known = {field_name for field_name in cls.__dataclass_fields__}
        payload = {k: v for k, v in data.items() if k in known}
        return cls(**payload)


def new_project(name: str = "新建项目", description: str = "") -> ProjectConfig:
    return ProjectConfig(project_name=name, description=description, data_source_type="用户导入数据")


def save_project(config: ProjectConfig, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    config.updated_at = datetime.now().isoformat(timespec="seconds")
    with target.open("w", encoding="utf-8") as f:
        json.dump(config.to_dict(), f, ensure_ascii=False, indent=2)
    return target


def load_project(path: str | Path) -> ProjectConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        return ProjectConfig.from_dict(json.load(f))


def demo_project_config() -> ProjectConfig:
    return ProjectConfig(
        project_name="GeoFusion3D 演示项目",
        description="缓坡地形、倾斜低阻异常带、局部地表形变与钻孔约束的合成演示场景。",
        data_source_type="演示数据",
        working_directory=str(DEMO_DIR),
        files={
            "terrain": str(DEMO_DIR / "terrain.csv"),
            "insar": str(DEMO_DIR / "insar.csv"),
            "ert": str(DEMO_DIR / "ert_resistivity.csv"),
            "borehole": str(DEMO_DIR / "boreholes.csv"),
            "settings": str(DEMO_DIR / "settings.json"),
        },
    )


def export_metadata(config: ProjectConfig, data_source: str | None = None) -> dict[str, Any]:
    return {
        "project_name": config.project_name,
        "software_version": SOFTWARE_VERSION,
        "export_time": datetime.now().isoformat(timespec="seconds"),
        "data_source_type": data_source or config.data_source_type,
    }


def ensure_runtime_dirs() -> None:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)


def default_runtime_state() -> dict[str, Any]:
    return {
        "project": demo_project_config(),
        "settings": default_settings(),
        "terrain": None,
        "insar": None,
        "ert": None,
        "boreholes": None,
        "quality": {},
        "grid": None,
        "model": None,
        "recommendations": None,
        "section": None,
        "model_status": "未计算",
    }

