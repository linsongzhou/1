from __future__ import annotations

import numpy as np
import pandas as pd


def compute_conflict_index(model: pd.DataFrame) -> pd.DataFrame:
    """Compute normalized multi-source conflict index."""
    out = model.copy()
    ert = out.get("ert_anomaly_probability", pd.Series(0, index=out.index)).to_numpy(float)
    insar = out.get("insar_activity", pd.Series(0, index=out.index)).to_numpy(float)
    bh = out.get("borehole_anomaly_probability", pd.Series(0, index=out.index)).to_numpy(float)
    bh_conf = out.get("borehole_confidence", pd.Series(0, index=out.index)).to_numpy(float)
    hard = out.get("hard_constrained", pd.Series(False, index=out.index)).to_numpy(bool)
    low = out.get("low_resistivity_probability", pd.Series(0, index=out.index)).to_numpy(float)
    high = out.get("high_resistivity_probability", pd.Series(0, index=out.index)).to_numpy(float)

    bh_ert = np.abs(bh - ert) * bh_conf
    active_no_ert = np.maximum(insar - ert, 0) * out.get("insar_confidence", pd.Series(0, index=out.index)).to_numpy(float)
    ert_no_active = np.maximum(ert - insar, 0) * out.get("ert_confidence", pd.Series(0, index=out.index)).to_numpy(float) * 0.55
    hard_normal_vs_ert = ((bh < 0.35) & hard).astype(float) * ert
    low_high_ambiguity = np.minimum(low, high) * 0.4
    conflict = np.clip(0.38 * bh_ert + 0.22 * active_no_ert + 0.18 * ert_no_active + 0.17 * hard_normal_vs_ert + 0.05 * low_high_ambiguity, 0, 1)
    out["conflict_index"] = conflict
    return out

