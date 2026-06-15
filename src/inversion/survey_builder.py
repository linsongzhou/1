from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DCSurvey:
    electrodes: pd.DataFrame
    measurements: pd.DataFrame
    electrode_positions: np.ndarray
    abmn_indices: np.ndarray
    electrode_id_to_index: dict[str, int]

    @property
    def n_electrodes(self) -> int:
        return int(len(self.electrodes))

    @property
    def n_data(self) -> int:
        return int(len(self.measurements))


def build_dc_survey(electrodes: pd.DataFrame, measurements: pd.DataFrame) -> DCSurvey:
    """Map electrode ids in ABMN measurements to integer indices."""
    if electrodes is None or electrodes.empty:
        raise ValueError("缺少电极坐标，无法构建电法观测系统。")
    if measurements is None or measurements.empty:
        raise ValueError("缺少电法原始观测数据。")
    elec = electrodes.drop_duplicates("electrode_id").reset_index(drop=True).copy()
    id_to_idx = {str(eid): i for i, eid in enumerate(elec["electrode_id"].astype(str))}
    abmn = []
    missing = []
    for row in measurements[["a_id", "b_id", "m_id", "n_id"]].itertuples(index=False):
        ids = [str(v) for v in row]
        if any(v not in id_to_idx for v in ids):
            missing.extend([v for v in ids if v not in id_to_idx])
            abmn.append([-1, -1, -1, -1])
        else:
            abmn.append([id_to_idx[v] for v in ids])
    if missing:
        raise ValueError(f"观测数据引用了不存在的电极编号：{sorted(set(missing))[:10]}")
    meas = measurements.copy().reset_index(drop=True)
    geom = pseudosection_geometry(elec, meas, np.asarray(abmn, dtype=int))
    for key, values in geom.items():
        meas[key] = values
    return DCSurvey(
        electrodes=elec,
        measurements=meas,
        electrode_positions=elec[["x", "y", "z"]].to_numpy(float),
        abmn_indices=np.asarray(abmn, dtype=int),
        electrode_id_to_index=id_to_idx,
    )


def pseudosection_geometry(electrodes: pd.DataFrame, measurements: pd.DataFrame, abmn_indices: np.ndarray) -> dict[str, np.ndarray]:
    pos = electrodes[["x", "y", "z"]].to_numpy(float)
    a = pos[abmn_indices[:, 0]]
    b = pos[abmn_indices[:, 1]]
    m = pos[abmn_indices[:, 2]]
    n = pos[abmn_indices[:, 3]]
    midpoint = (a + b + m + n) / 4.0
    ab = np.linalg.norm(a[:, :2] - b[:, :2], axis=1)
    mn = np.linalg.norm(m[:, :2] - n[:, :2], axis=1)
    am = np.linalg.norm(a[:, :2] - m[:, :2], axis=1)
    bn = np.linalg.norm(b[:, :2] - n[:, :2], axis=1)
    pseudo_depth = np.maximum((am + bn + ab + mn) / 8.0, 1.0)
    return {
        "pseudo_x": midpoint[:, 0],
        "pseudo_y": midpoint[:, 1],
        "pseudo_z": midpoint[:, 2] - pseudo_depth,
        "pseudo_depth": pseudo_depth,
        "array_length": np.maximum.reduce([ab, mn, am, bn]),
    }

