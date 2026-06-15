from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.core.project import ProjectConfig
from src.core.settings import default_settings
from src.inversion.cooperative_engine import load_inversion_settings


@dataclass
class DesktopState:
    project: ProjectConfig | None = None
    settings: dict[str, Any] = field(default_factory=default_settings)
    inversion_settings: dict[str, Any] = field(default_factory=load_inversion_settings)
    terrain: pd.DataFrame | None = None
    insar: pd.DataFrame | None = None
    ert: pd.DataFrame | None = None
    boreholes: pd.DataFrame | None = None
    electrodes: pd.DataFrame | None = None
    ert_measurements: pd.DataFrame | None = None
    quality: dict[str, Any] = field(default_factory=dict)
    quick_result: Any | None = None
    recommendations: pd.DataFrame | None = None
    inversion_result: Any | None = None
    ablation_table: pd.DataFrame | None = None
    ablation_outputs: dict[str, Any] | None = None
    validation_results: pd.DataFrame | None = None

    @property
    def project_name(self) -> str:
        return self.project.project_name if self.project else "未加载项目"

    @property
    def data_source_type(self) -> str:
        return self.project.data_source_type if self.project else "未加载"

