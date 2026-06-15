from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.core.constants import CONFIG_DIR


def load_lithology_mapping(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else CONFIG_DIR / "lithology_mapping.json"
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def lithology_anomaly_probability(lithology: str, mapping: dict[str, Any] | None = None) -> float:
    mapping = mapping or load_lithology_mapping()
    key = normalize_lithology(lithology)
    if key in mapping:
        return float(mapping[key].get("anomaly_probability", 0.45))
    text = str(lithology).lower()
    if any(word in text for word in ["fractured", "破碎", "fault", "断层"]):
        return 0.85
    if any(word in text for word in ["weak", "软弱", "clay", "黏土", "泥"]):
        return 0.65
    return float(mapping.get("unknown", {}).get("anomaly_probability", 0.45))


def normalize_lithology(lithology: str) -> str:
    text = str(lithology).strip().lower()
    aliases = {
        "灰岩": "limestone",
        "limestone": "limestone",
        "砂岩": "sandstone",
        "sandstone": "sandstone",
        "泥岩": "mudstone",
        "mudstone": "mudstone",
        "破碎带": "fractured_zone",
        "fractured_zone": "fractured_zone",
        "软弱夹层": "weak_interlayer",
        "weak_interlayer": "weak_interlayer",
        "强风化岩": "weathered_rock",
        "weathered_rock": "weathered_rock",
        "黏土": "clay",
        "clay": "clay",
    }
    return aliases.get(text, text if text else "unknown")


def apply_borehole_constraints(
    grid: pd.DataFrame,
    boreholes: pd.DataFrame | None,
    settings: dict[str, Any],
    lithology_mapping: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Apply borehole hard and soft constraints to voxels."""
    out = grid.copy()
    out["borehole_lithology"] = "unknown"
    out["borehole_distance"] = np.inf
    out["borehole_confidence"] = 0.0
    out["hard_constrained"] = False
    out["borehole_anomaly_probability"] = 0.0
    out["nearest_borehole_id"] = ""
    if boreholes is None or boreholes.empty:
        return out

    params = settings["borehole"]
    hard_radius = float(params["hard_radius"])
    soft_radius = float(params["soft_radius"])
    decay = max(float(params["decay"]), 1e-6)
    bh_locations = (
        boreholes[["borehole_id", "x", "y"]]
        .drop_duplicates("borehole_id")
        .reset_index(drop=True)
    )
    tree = cKDTree(bh_locations[["x", "y"]].to_numpy(float))
    distances, indices = tree.query(out[["x", "y"]].to_numpy(float), k=1, workers=-1)
    out["borehole_distance"] = distances
    out["nearest_borehole_id"] = bh_locations["borehole_id"].iloc[indices].to_numpy()
    soft_conf = np.exp(-distances / decay)
    soft_conf[distances > soft_radius] = 0.0
    out["borehole_confidence"] = np.clip(soft_conf, 0, 1)

    mapping = lithology_mapping or load_lithology_mapping()
    hard_candidates = out.index[distances <= hard_radius].to_numpy()
    intervals_by_bh = {str(k): g.sort_values("top_depth") for k, g in boreholes.groupby("borehole_id")}
    for idx in hard_candidates:
        bh_id = str(out.at[idx, "nearest_borehole_id"])
        intervals = intervals_by_bh.get(bh_id)
        if intervals is None:
            continue
        z = float(out.at[idx, "z"])
        match = intervals[(intervals["top_elevation"] >= z) & (intervals["bottom_elevation"] <= z)]
        if match.empty:
            continue
        row = match.iloc[0]
        lith = normalize_lithology(row["lithology"])
        out.at[idx, "borehole_lithology"] = lith
        out.at[idx, "hard_constrained"] = True
        out.at[idx, "borehole_confidence"] = 1.0
        out.at[idx, "borehole_anomaly_probability"] = lithology_anomaly_probability(lith, mapping)

    # For non-hard voxels close to a borehole, borrow the lithology of the matching interval as a soft cue.
    soft_candidates = out.index[(out["borehole_confidence"] > 0) & (~out["hard_constrained"])].to_numpy()
    for idx in soft_candidates:
        bh_id = str(out.at[idx, "nearest_borehole_id"])
        intervals = intervals_by_bh.get(bh_id)
        if intervals is None:
            continue
        z = float(out.at[idx, "z"])
        match = intervals[(intervals["top_elevation"] >= z) & (intervals["bottom_elevation"] <= z)]
        if match.empty:
            continue
        lith = normalize_lithology(match.iloc[0]["lithology"])
        out.at[idx, "borehole_lithology"] = lith
        out.at[idx, "borehole_anomaly_probability"] = lithology_anomaly_probability(lith, mapping)
    return out

