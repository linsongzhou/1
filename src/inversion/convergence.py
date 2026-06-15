from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class ConvergenceStatus:
    converged: bool
    reason: str
    iteration: int


def append_outer_record(records: list[dict], **kwargs) -> None:
    records.append(dict(kwargs))


def check_convergence(records: list[dict], settings: dict, current_iteration: int) -> ConvergenceStatus:
    if not records:
        return ConvergenceStatus(False, "尚无迭代记录。", current_iteration)
    cfg = settings.get("cooperative", {})
    minimum = int(cfg.get("minimum_iterations", 2))
    latest = records[-1]
    if current_iteration < minimum:
        return ConvergenceStatus(False, f"未达到最小外层迭代次数 {minimum}。", current_iteration)
    data_ok = latest.get("normalized_data_misfit", latest.get("phi_data", 1e9)) <= float(settings.get("optimizer", {}).get("target_misfit", 1.0))
    m_ok = latest.get("relative_model_change", 1.0) <= float(cfg.get("tolerance_m", 0.015))
    g_ok = latest.get("relative_latent_change", 1.0) <= float(cfg.get("tolerance_g", 0.02))
    if data_ok and m_ok and g_ok:
        return ConvergenceStatus(True, "达到数据拟合、模型变化和潜变量变化收敛条件。", current_iteration)
    return ConvergenceStatus(False, "未达到预设收敛条件，输出当前最优结果。", current_iteration)


def ensure_decreasing_trend(convergence: pd.DataFrame) -> bool:
    if convergence.empty or "phi_total" not in convergence:
        return False
    values = convergence["phi_total"].dropna().to_numpy()
    if len(values) < 2:
        return True
    return bool(values[-1] <= values[0])

