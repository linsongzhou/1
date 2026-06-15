from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.fusion.borehole_constraints import apply_borehole_constraints
from src.fusion.conflict_analysis import compute_conflict_index
from src.fusion.ert_model import apply_ert_model
from src.fusion.insar_activity import apply_insar_activity
from src.fusion.uncertainty import compute_uncertainty
from src.preprocessing.grid_builder import build_voxel_grid


ProgressCallback = Callable[[str, float], None]


@dataclass
class FusionResult:
    grid: pd.DataFrame
    model: pd.DataFrame
    summary: dict[str, Any]


def run_fusion_pipeline(
    terrain: pd.DataFrame | None,
    insar: pd.DataFrame | None,
    ert: pd.DataFrame | None,
    boreholes: pd.DataFrame | None,
    settings: dict[str, Any],
    progress: ProgressCallback | None = None,
) -> FusionResult:
    """Run the complete V1.0 multi-source fusion workflow."""
    def report(message: str, value: float) -> None:
        if progress:
            progress(message, value)

    report("建立三维体素网格", 0.08)
    grid = build_voxel_grid(terrain, insar, ert, boreholes, settings)
    report("构建钻孔硬约束", 0.22)
    model = apply_borehole_constraints(grid, boreholes, settings)
    report("电阻率空间插值与可信度计算", 0.40)
    model = apply_ert_model(model, ert, settings)
    report("InSAR 活动性指数计算", 0.58)
    model = apply_insar_activity(model, insar, settings)
    report("多源融合概率计算", 0.72)
    model = compute_fusion_probability(model, settings)
    report("冲突指数与不确定性计算", 0.86)
    model = compute_conflict_index(model)
    model = compute_uncertainty(model)
    model = assign_final_categories(model, settings)
    report("模型计算完成", 1.0)
    return FusionResult(grid=grid, model=model, summary=model_summary(model))


def compute_fusion_probability(model: pd.DataFrame, settings: dict[str, Any]) -> pd.DataFrame:
    """Compute spatially adaptive weighted anomaly probability."""
    out = model.copy()
    fusion = settings["fusion"]
    ert_prob = out.get("ert_anomaly_probability", pd.Series(0, index=out.index)).to_numpy(float)
    insar_prob = out.get("insar_activity", pd.Series(0, index=out.index)).to_numpy(float)
    bh_prob = out.get("borehole_anomaly_probability", pd.Series(0, index=out.index)).to_numpy(float)
    w_ert = float(fusion["base_weight_ert"]) * out.get("ert_confidence", pd.Series(0, index=out.index)).to_numpy(float)
    w_insar = float(fusion["base_weight_insar"]) * out.get("insar_confidence", pd.Series(0, index=out.index)).to_numpy(float)
    w_bh = float(fusion["base_weight_borehole"]) * out.get("borehole_confidence", pd.Series(0, index=out.index)).to_numpy(float)
    numerator = w_ert * ert_prob + w_insar * insar_prob + w_bh * bh_prob
    denominator = w_ert + w_insar + w_bh + 1e-9
    p = np.clip(numerator / denominator, 0, 1)
    hard = out.get("hard_constrained", pd.Series(False, index=out.index)).to_numpy(bool)
    p[hard] = bh_prob[hard]
    out["weight_ert"] = w_ert
    out["weight_insar"] = w_insar
    out["weight_borehole"] = w_bh
    out["fusion_anomaly_probability"] = p
    return out


def assign_final_categories(model: pd.DataFrame, settings: dict[str, Any]) -> pd.DataFrame:
    out = model.copy()
    fusion = settings["fusion"]
    conflict_thr = float(fusion["conflict_threshold"])
    uncertainty_thr = float(fusion["uncertainty_threshold"])
    out["final_category"] = "normal_zone"
    hard = out.get("hard_constrained", pd.Series(False, index=out.index))
    out.loc[hard, "final_category"] = "known_lithology"
    out.loc[(out["low_resistivity_probability"] >= 0.50) & (~hard), "final_category"] = "low_resistivity_anomaly"
    out.loc[(out["high_resistivity_probability"] >= 0.55) & (~hard), "final_category"] = "high_resistivity_anomaly"
    active = (
        (out["insar_activity"] >= 0.42)
        & ((out["ert_anomaly_probability"] >= 0.28) | (out["fusion_anomaly_probability"] >= 0.38))
        & (~hard)
    )
    out.loc[active, "final_category"] = "active_anomaly_zone"
    out.loc[(out["conflict_index"] >= conflict_thr) & (~hard), "final_category"] = "conflict_zone"
    uncertainty_mask = (
        (out["uncertainty_index"] >= uncertainty_thr)
        & (~hard)
        & (out["final_category"] == "normal_zone")
    )
    out.loc[uncertainty_mask, "final_category"] = "high_uncertainty_zone"
    return out


def model_summary(model: pd.DataFrame) -> dict[str, Any]:
    return {
        "voxel_count": int(len(model)),
        "category_counts": {str(k): int(v) for k, v in model["final_category"].value_counts().items()} if "final_category" in model else {},
        "mean_uncertainty": float(model["uncertainty_index"].mean()) if "uncertainty_index" in model else None,
        "mean_conflict": float(model["conflict_index"].mean()) if "conflict_index" in model else None,
        "max_anomaly_probability": float(model["fusion_anomaly_probability"].max()) if "fusion_anomaly_probability" in model else None,
    }
