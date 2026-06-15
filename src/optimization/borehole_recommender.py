from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def recommend_boreholes(
    model: pd.DataFrame,
    existing_boreholes: pd.DataFrame | None,
    settings: dict[str, Any],
) -> pd.DataFrame:
    """Recommend supplementary borehole collars from model uncertainty/conflict fields."""
    if model is None or model.empty:
        return pd.DataFrame()
    fusion = settings["fusion"]
    target_count = int(fusion["recommended_borehole_count"])
    min_spacing = float(fusion["min_borehole_spacing"])

    xy_groups = model.groupby(["x", "y"], as_index=False).agg(
        uncertainty_score=("uncertainty_index", "max"),
        conflict_score=("conflict_index", "max"),
        insar_activity_score=("insar_activity", "max"),
        ert_anomaly_score=("ert_anomaly_probability", "max"),
        deformation_gradient=("deformation_gradient", "max"),
        surface_elevation=("surface_elevation", "max"),
        min_z=("z", "min"),
        max_depth=("depth", "max"),
    )
    boundary_margin = _boundary_margin(xy_groups)
    xy_groups["boundary_penalty"] = 1 - np.clip(boundary_margin / max(np.nanpercentile(boundary_margin, 40), 1.0), 0, 1)

    if existing_boreholes is not None and not existing_boreholes.empty:
        bh_xy = existing_boreholes[["x", "y"]].drop_duplicates().to_numpy(float)
        dist, _ = cKDTree(bh_xy).query(xy_groups[["x", "y"]].to_numpy(float), k=1, workers=-1)
    else:
        dist = np.full(len(xy_groups), min_spacing * 2)
    xy_groups["distance_to_existing_borehole"] = dist
    distance_score = np.clip(dist / max(min_spacing * 2.0, 1.0), 0, 1)
    xy_groups["priority_score"] = np.clip(
        0.34 * xy_groups["uncertainty_score"]
        + 0.22 * xy_groups["conflict_score"]
        + 0.16 * xy_groups["insar_activity_score"]
        + 0.16 * xy_groups["ert_anomaly_score"]
        + 0.10 * distance_score
        - 0.10 * xy_groups["boundary_penalty"],
        0,
        1,
    )
    candidates = xy_groups.sort_values("priority_score", ascending=False)
    selected: list[dict] = []
    selected_xy: list[tuple[float, float]] = []
    for row in candidates.itertuples(index=False):
        xy = (float(row.x), float(row.y))
        if any(np.hypot(xy[0] - sx, xy[1] - sy) < min_spacing for sx, sy in selected_xy):
            continue
        if row.distance_to_existing_borehole < min_spacing * 0.65:
            continue
        recommended_depth = min(float(row.max_depth), float(settings["grid"]["model_depth"]))
        selected.append(
            {
                "priority": len(selected) + 1,
                "x": round(float(row.x), 3),
                "y": round(float(row.y), 3),
                "recommended_depth": round(recommended_depth, 2),
                "uncertainty_score": round(float(row.uncertainty_score), 3),
                "conflict_score": round(float(row.conflict_score), 3),
                "insar_activity_score": round(float(row.insar_activity_score), 3),
                "ert_anomaly_score": round(float(row.ert_anomaly_score), 3),
                "distance_to_existing_borehole": round(float(row.distance_to_existing_borehole), 2),
                "recommendation_reason": _reason(row),
                "priority_score": round(float(row.priority_score), 3),
            }
        )
        selected_xy.append(xy)
        if len(selected) >= target_count:
            break
    return pd.DataFrame(selected)


def _boundary_margin(df: pd.DataFrame) -> np.ndarray:
    x = df["x"].to_numpy(float)
    y = df["y"].to_numpy(float)
    return np.minimum.reduce([x - x.min(), x.max() - x, y - y.min(), y.max() - y])


def _reason(row) -> str:
    if row.conflict_score >= 0.55 and row.insar_activity_score >= 0.45:
        return "InSAR 形变梯度较高，地下模型存在多源数据冲突。"
    if row.ert_anomaly_score >= 0.6 and row.uncertainty_score >= 0.55:
        return "位于明显低阻或高阻异常边界，建议验证异常体范围。"
    if row.uncertainty_score >= 0.62:
        return "位于高不确定性区，附近缺少钻孔控制。"
    if row.insar_activity_score >= 0.45 and row.ert_anomaly_score >= 0.45:
        return "位于潜在活动异常区，建议开展优先验证。"
    return "模型约束相对薄弱，建议作为补充控制孔候选。"

