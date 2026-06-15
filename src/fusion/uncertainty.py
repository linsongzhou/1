from __future__ import annotations

import numpy as np
import pandas as pd


def compute_uncertainty(model: pd.DataFrame) -> pd.DataFrame:
    """Compute uncertainty index where 0 is confident and 1 is uncertain."""
    out = model.copy()
    bh_dist = out.get("borehole_distance", pd.Series(np.inf, index=out.index)).to_numpy(float)
    finite_dist = bh_dist[np.isfinite(bh_dist)]
    dist_scale = max(float(np.nanpercentile(finite_dist, 85)) if finite_dist.size else 1.0, 1.0)
    u_bh = np.clip(bh_dist / dist_scale, 0, 1)
    ert_conf = out.get("ert_confidence", pd.Series(0, index=out.index)).to_numpy(float)
    insar_conf = out.get("insar_confidence", pd.Series(0, index=out.index)).to_numpy(float)
    conflict = out.get("conflict_index", pd.Series(0, index=out.index)).to_numpy(float)
    missing = (
        (ert_conf <= 0.02).astype(float)
        + (insar_conf <= 0.02).astype(float)
        + (~np.isfinite(out.get("resistivity_ohm_m", pd.Series(np.nan, index=out.index)).to_numpy(float))).astype(float)
    ) / 3.0
    x = out["x"].to_numpy(float)
    y = out["y"].to_numpy(float)
    z = out["z"].to_numpy(float)
    margin = np.minimum.reduce([
        x - np.nanmin(x),
        np.nanmax(x) - x,
        y - np.nanmin(y),
        np.nanmax(y) - y,
        z - np.nanmin(z),
        np.nanmax(z) - z,
    ])
    boundary_scale = max(np.nanpercentile(margin, 35), 1.0)
    u_boundary = np.clip(1.0 - margin / boundary_scale, 0, 1)
    hard = out.get("hard_constrained", pd.Series(False, index=out.index)).to_numpy(bool)
    uncertainty = np.clip(
        0.24 * u_bh
        + 0.22 * (1 - ert_conf)
        + 0.14 * (1 - insar_conf)
        + 0.18 * conflict
        + 0.12 * missing
        + 0.10 * u_boundary,
        0,
        1,
    )
    uncertainty[hard] = np.minimum(uncertainty[hard], 0.12)
    out["uncertainty_index"] = uncertainty
    out["boundary_uncertainty"] = u_boundary
    return out

