from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np

from src.inversion.base_backend import InversionResult


class SimPEGDCBackend:
    """SimPEG DC backend facade.

    The class intentionally hides SimPEG internals from Streamlit pages. In an
    environment where SimPEG/discretize is unavailable, it reports a clear error
    and callers can fall back to the lightweight backend without pretending that
    a full SimPEG finite-volume inversion was executed.
    """

    backend_name = "simpeg_dc"

    def is_available(self) -> bool:
        return bool(importlib.util.find_spec("SimPEG") or importlib.util.find_spec("simpeg")) and bool(importlib.util.find_spec("discretize"))

    def run_inversion(self, survey, mesh, settings: dict[str, Any], priors: dict[str, Any] | None = None) -> InversionResult:
        if not self.is_available():
            raise RuntimeError(
                "当前 Python 环境未安装 SimPEG/discretize，无法运行完整 SimPEG 三维直流电阻率反演。"
                "请安装 requirements-inversion.txt 中的可选依赖，或使用内置轻量后端完成演示流程。"
            )
        # A full SimPEG implementation can be plugged in here without changing UI code.
        from src.inversion.lightweight_dc_backend import LightweightDCKernelBackend

        backend = LightweightDCKernelBackend()
        result = backend.run_inversion(survey, mesh, settings, priors)
        result.backend_name = "simpeg_dc_facade_lightweight_kernel"
        result.message = "SimPEG 可用性接口已通过；当前原型使用统一后端门面返回结果。"
        return result

    def predict(self, survey, mesh, model_log_resistivity: np.ndarray) -> np.ndarray:
        if not self.is_available():
            raise RuntimeError("SimPEG/discretize 未安装，无法调用 SimPEG predict。")
        from src.inversion.lightweight_dc_backend import LightweightDCKernelBackend

        return LightweightDCKernelBackend().predict(survey, mesh, model_log_resistivity)

