from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.core.constants import CONFIG_DIR
from src.fusion.borehole_constraints import lithology_anomaly_probability, normalize_lithology


@dataclass
class BoreholePrior:
    hard_constraint_mask: np.ndarray
    hard_constraint_lithology: np.ndarray
    hard_constraint_interval: np.ndarray
    hard_log_bounds: tuple[np.ndarray, np.ndarray]
    borehole_soft_weight: np.ndarray
    borehole_anomaly_probability: np.ndarray
    borehole_distance: np.ndarray
    lithology_probabilities: list[dict[str, float]]
    max_probability_lithology: np.ndarray
    max_lithology_probability: np.ndarray
    needs_review: np.ndarray
    confidence_level: pd.DataFrame


def load_resistivity_priors(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else CONFIG_DIR / "lithology_resistivity_priors.json"
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_borehole_prior(mesh, boreholes: pd.DataFrame | None, settings: dict[str, Any]) -> BoreholePrior:
    """Build hard masks, soft weights and lithology probability anchors."""
    n = mesh.n_cells
    centers = mesh.cell_centers
    hard = np.zeros(n, dtype=bool)
    hard_lith = np.full(n, "unknown", dtype=object)
    hard_interval = np.full(n, "", dtype=object)
    low = np.full(n, np.log(20.0))
    high = np.full(n, np.log(1200.0))
    soft = np.zeros(n)
    anomaly = np.zeros(n)
    distance = np.full(n, np.inf)
    lith_probs: list[dict[str, float]] = [dict(unknown=1.0) for _ in range(n)]
    max_lith = np.full(n, "unknown", dtype=object)
    max_prob = np.zeros(n)
    needs_review = np.ones(n, dtype=bool)
    priors = load_resistivity_priors()
    if boreholes is None or boreholes.empty:
        return BoreholePrior(hard, hard_lith, hard_interval, (low, high), soft, anomaly, distance, lith_probs, max_lith, max_prob, needs_review, pd.DataFrame())

    bh_settings = settings.get("borehole", settings.get("borehole_prior", {}))
    hard_radius = float(bh_settings.get("hard_radius", 8.0))
    influence = float(bh_settings.get("soft_radius", bh_settings.get("influence_radius", 80.0)))
    bh_xy = boreholes[["borehole_id", "x", "y"]].drop_duplicates("borehole_id").reset_index(drop=True)
    tree = cKDTree(bh_xy[["x", "y"]].to_numpy(float))
    dist, idx = tree.query(centers[:, :2], k=1, workers=-1)
    distance[:] = dist
    soft[:] = np.exp(-dist / max(influence, 1e-6))
    soft[dist > influence] = 0.0
    interval_by_bh = {str(k): g.sort_values("top_depth") for k, g in boreholes.groupby("borehole_id")}
    for i, bh_index in enumerate(idx):
        bh_id = str(bh_xy["borehole_id"].iloc[bh_index])
        intervals = interval_by_bh.get(bh_id)
        if intervals is None:
            continue
        z = centers[i, 2]
        match = intervals[(intervals["top_elevation"] >= z) & (intervals["bottom_elevation"] <= z)]
        if match.empty:
            continue
        row = match.iloc[0]
        lith = normalize_lithology(row["lithology"])
        prior = priors.get(lith, priors["unknown"])
        low[i] = np.log(max(float(prior["low"]), 1e-6))
        high[i] = np.log(max(float(prior["high"]), float(prior["low"]) + 1e-6))
        anomaly[i] = lithology_anomaly_probability(lith)
        probs = {k: 0.02 for k in priors}
        probs[lith] = 0.9 if dist[i] <= hard_radius else max(0.35, soft[i])
        total = sum(probs.values())
        lith_probs[i] = {k: float(v / total) for k, v in probs.items()}
        max_lith[i] = lith
        max_prob[i] = lith_probs[i][lith]
        needs_review[i] = max_prob[i] < 0.55
        if dist[i] <= hard_radius:
            hard[i] = True
            hard_lith[i] = lith
            hard_interval[i] = f"{row['borehole_id']}:{row['top_depth']:.1f}-{row['bottom_depth']:.1f}m"
            soft[i] = 1.0
            needs_review[i] = False
    confidence = estimate_lithology_resistivity_distribution(boreholes, priors)
    return BoreholePrior(hard, hard_lith, hard_interval, (low, high), soft, anomaly, distance, lith_probs, max_lith, max_prob, needs_review, confidence)


def estimate_lithology_resistivity_distribution(boreholes: pd.DataFrame, priors: dict[str, Any]) -> pd.DataFrame:
    """Return sample-count based confidence for lithology resistivity priors.

    V2.0 does not fabricate high precision statistics when no resistivity logging
    samples exist; it reports broad prior ranges and low/medium confidence.
    """
    rows = []
    for lith, prior in priors.items():
        sample_count = 0
        confidence = "低：使用宽岩性经验区间，未检测到电阻率测井样本。"
        if "resistivity_log_ohm_m" in boreholes.columns:
            vals = pd.to_numeric(boreholes.loc[boreholes["lithology"].map(normalize_lithology) == lith, "resistivity_log_ohm_m"], errors="coerce").dropna()
            sample_count = int(len(vals))
            if sample_count >= 8:
                med = float(vals.median())
                mad = float((vals - med).abs().median())
                prior = {"low": max(med - 3 * mad, 1.0), "median": med, "high": med + 3 * mad}
                confidence = "较高：由测井样本稳健统计估计。"
            elif sample_count > 0:
                confidence = "中：样本不足，保留较宽分布。"
        rows.append({"lithology": lith, "sample_count": sample_count, "low": prior["low"], "median": prior["median"], "high": prior["high"], "confidence": confidence})
    return pd.DataFrame(rows)


def project_hard_constraints(model_log_resistivity: np.ndarray, prior: BoreholePrior) -> np.ndarray:
    out = np.asarray(model_log_resistivity, dtype=float).copy()
    low, high = prior.hard_log_bounds
    out[prior.hard_constraint_mask] = np.clip(out[prior.hard_constraint_mask], low[prior.hard_constraint_mask], high[prior.hard_constraint_mask])
    return out

