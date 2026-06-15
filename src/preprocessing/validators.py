from __future__ import annotations

import numpy as np
import pandas as pd


def _base_quality(df: pd.DataFrame) -> dict:
    missing = df.isna().sum()
    return {
        "row_count": int(len(df)),
        "missing_values": {k: int(v) for k, v in missing[missing > 0].items()},
        "messages": [],
        "warnings": [],
    }


def validate_terrain(df: pd.DataFrame) -> dict:
    q = _base_quality(df)
    dup = int(df.duplicated(subset=["x", "y"]).sum())
    if dup:
        q["warnings"].append(f"发现 {dup} 个重复地形平面点。")
    if df[["x", "y", "elevation"]].isna().any().any():
        q["warnings"].append("地形数据存在空值，请检查 DEM 点。")
    q["ranges"] = {
        "x": [float(df["x"].min()), float(df["x"].max())],
        "y": [float(df["y"].min()), float(df["y"].max())],
        "elevation": [float(df["elevation"].min()), float(df["elevation"].max())],
    }
    if not q["warnings"]:
        q["messages"].append("地形数据基础检查通过。")
    return q


def validate_insar(df: pd.DataFrame) -> dict:
    q = _base_quality(df)
    q["duplicate_points"] = int(df.duplicated(subset=["x", "y"]).sum())
    if q["duplicate_points"]:
        q["warnings"].append(f"发现 {q['duplicate_points']} 个重复 InSAR 平面点。")
    low_coh = int((df["coherence"] < 0.45).sum())
    if low_coh:
        q["warnings"].append(f"存在 {low_coh} 个低相干性点，建模时将降低其可信度。")
    extreme = int((df["velocity_mm_year"].abs() > 120).sum())
    if extreme:
        q["warnings"].append(f"存在 {extreme} 个形变速率极端值，请结合质量标记复核。")
    q["velocity_stats"] = _series_stats(df["velocity_mm_year"])
    q["coherence_stats"] = _series_stats(df["coherence"])
    if not q["warnings"]:
        q["messages"].append("InSAR 数据质量检查未发现明显问题。")
    return q


def validate_ert(df: pd.DataFrame) -> dict:
    q = _base_quality(df)
    nonpositive = int((df["resistivity_ohm_m"] <= 0).sum())
    if nonpositive:
        q["warnings"].append(f"存在 {nonpositive} 个非正电阻率值，插值时将被忽略。")
    high_error = int((df.get("inversion_error", pd.Series(0, index=df.index)) > 0.35).sum())
    if high_error:
        q["warnings"].append(f"存在 {high_error} 个高反演误差点，可信度将被惩罚。")
    q["resistivity_stats"] = _series_stats(df["resistivity_ohm_m"])
    positive = df["resistivity_ohm_m"][df["resistivity_ohm_m"] > 0]
    q["log_resistivity_stats"] = _series_stats(np.log10(positive)) if len(positive) else {}
    q["ranges"] = {
        "x": [float(df["x"].min()), float(df["x"].max())],
        "y": [float(df["y"].min()), float(df["y"].max())],
        "z": [float(df["z"].min()), float(df["z"].max())],
    }
    if not q["warnings"]:
        q["messages"].append("电阻率数据质量检查未发现明显问题。")
    return q


def validate_boreholes(df: pd.DataFrame) -> dict:
    q = _base_quality(df)
    q["borehole_count"] = int(df["borehole_id"].nunique())
    q["max_depth"] = float(df["bottom_depth"].max()) if len(df) else 0.0
    q["lithology_counts"] = {str(k): int(v) for k, v in df["lithology"].value_counts().items()}
    gaps = []
    overlaps = []
    for bh_id, g in df.sort_values(["borehole_id", "top_depth"]).groupby("borehole_id"):
        prev_bottom = None
        for row in g.itertuples():
            if row.bottom_depth <= row.top_depth:
                overlaps.append(str(bh_id))
            if prev_bottom is not None:
                diff = float(row.top_depth - prev_bottom)
                if diff > 0.05:
                    gaps.append(str(bh_id))
                if diff < -0.05:
                    overlaps.append(str(bh_id))
            prev_bottom = row.bottom_depth
    if gaps:
        q["warnings"].append(f"钻孔 {sorted(set(gaps))} 存在分层空缺。")
    if overlaps:
        q["warnings"].append(f"钻孔 {sorted(set(overlaps))} 存在分层重叠或深度异常。")
    if not q["warnings"]:
        q["messages"].append("钻孔分层连续性检查通过。")
    return q


def _series_stats(series: pd.Series) -> dict:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {}
    return {
        "min": float(clean.min()),
        "p10": float(clean.quantile(0.1)),
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "p90": float(clean.quantile(0.9)),
        "max": float(clean.max()),
        "std": float(clean.std(ddof=0)),
    }

