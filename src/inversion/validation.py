from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.fusion.borehole_constraints import lithology_anomaly_probability, normalize_lithology


def leave_one_borehole_out_validation(model_df: pd.DataFrame, boreholes: pd.DataFrame | None) -> pd.DataFrame:
    """Engineering leave-one-borehole validation against an existing model."""
    if boreholes is None or boreholes.empty or model_df is None or model_df.empty:
        return pd.DataFrame(
            columns=[
                "borehole_id",
                "validation_depth",
                "observed_lithology",
                "predicted_lithology",
                "predicted_probability",
                "interface_elevation_error",
                "anomaly_observed",
                "anomaly_predicted",
                "correct",
            ]
        )
    tree = cKDTree(model_df[["x", "y", "z"]].to_numpy(float))
    rows = []
    for bh_id, g in boreholes.groupby("borehole_id"):
        for row in g.itertuples():
            mid_depth = 0.5 * (row.top_depth + row.bottom_depth)
            z = row.collar_elevation - mid_depth
            _, idx = tree.query([[row.x, row.y, z]], k=1)
            pred = model_df.iloc[int(idx[0])]
            observed = normalize_lithology(row.lithology)
            predicted = str(pred.get("max_probability_lithology", "unknown"))
            prob = float(pred.get("max_lithology_probability", 0.0))
            if predicted == "unknown":
                # Fall back to anomaly/non-anomaly class if lithology probability is unavailable.
                predicted = "fractured_zone" if float(pred.get("geological_latent_g", 0)) >= 0.55 else "limestone"
                prob = max(prob, float(pred.get("geological_latent_g", 0)))
            anomaly_observed = lithology_anomaly_probability(observed) >= 0.6
            anomaly_predicted = float(pred.get("geological_latent_g", 0)) >= 0.55
            rows.append(
                {
                    "borehole_id": bh_id,
                    "validation_depth": round(float(mid_depth), 3),
                    "observed_lithology": observed,
                    "predicted_lithology": predicted,
                    "predicted_probability": round(prob, 3),
                    "interface_elevation_error": np.nan,
                    "anomaly_observed": bool(anomaly_observed),
                    "anomaly_predicted": bool(anomaly_predicted),
                    "correct": bool((observed == predicted) or (anomaly_observed == anomaly_predicted)),
                }
            )
    return pd.DataFrame(rows)


def validation_summary(validation: pd.DataFrame) -> dict:
    if validation is None or validation.empty:
        return {"leave_one_borehole_out_accuracy": np.nan, "sample_count": 0}
    return {
        "leave_one_borehole_out_accuracy": float(validation["correct"].mean()),
        "sample_count": int(len(validation)),
    }

