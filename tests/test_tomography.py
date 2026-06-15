import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.demo.generate_tomography_demo import generate_tomography_demo
from src.io.borehole_loader import load_boreholes_file
from src.io.insar_loader import load_insar_file
from src.io.tomography_loader import (
    build_tomography_survey,
    load_tomography_points_file,
    load_tomography_travel_times_file,
)
from src.tomography.grid import build_tomography_grid
from src.tomography.ray_matrix import build_straight_ray_matrix
from src.tomography.sirt import slowness_to_velocity, velocity_to_slowness
from src.tomography.workflow import run_tomography_inversion


def _load_demo(case_name: str):
    paths = generate_tomography_demo(Path("tests") / "_tomography_tmp" / case_name)
    sources, q_s = load_tomography_points_file(paths["sources"], "震源")
    receivers, q_r = load_tomography_points_file(paths["receivers"], "接收点")
    travel_times, q_t = load_tomography_travel_times_file(paths["travel_times"], sources, receivers)
    boreholes, _ = load_boreholes_file(paths["boreholes"])
    insar, _ = load_insar_file(paths["insar"])
    settings = json.loads(paths["settings"].read_text(encoding="utf-8"))
    return paths, sources, receivers, travel_times, boreholes, insar, settings, q_s, q_r, q_t


def test_tomography_loaders_and_mapping():
    _, sources, receivers, travel_times, *_rest, q_s, q_r, q_t = _load_demo("loaders")
    assert len(sources) > 5
    assert len(receivers) > 5
    assert len(travel_times) > 30
    assert not q_s["warnings"]
    assert not q_r["warnings"]
    assert "走时观测数量" in q_t["messages"][0]
    survey = build_tomography_survey(sources, receivers, travel_times)
    assert survey.source_index.min() >= 0
    assert survey.receiver_index.max() < len(receivers)


def test_slowness_velocity_conversion_roundtrip():
    velocity = np.array([1200.0, 2200.0, 3500.0])
    slowness = velocity_to_slowness(velocity)
    assert np.all(slowness > 0)
    assert np.allclose(slowness_to_velocity(slowness), velocity)


def test_straight_ray_matrix_has_path_lengths():
    _, sources, receivers, travel_times, _boreholes, _insar, settings, *_ = _load_demo("ray_matrix")
    settings["grid"]["dx"] = 40
    settings["grid"]["dz"] = 30
    grid = build_tomography_grid(sources, receivers, settings)
    survey = build_tomography_survey(sources, receivers, travel_times.head(10))
    survey.source_profile = grid.profile.project(sources[["x", "y", "z"]].to_numpy(float))
    survey.receiver_profile = grid.profile.project(receivers[["x", "y", "z"]].to_numpy(float))
    matrix = build_straight_ray_matrix(grid, survey)
    assert matrix.shape == (len(survey.travel_times), grid.n_cells)
    assert matrix.nnz > len(survey.travel_times)
    assert np.asarray(matrix.sum(axis=1)).ravel().min() > 0


def test_tomography_inversion_reduces_misfit_and_keeps_positive_velocity():
    _, sources, receivers, travel_times, boreholes, insar, settings, *_ = _load_demo("inversion")
    settings["grid"]["dx"] = 24
    settings["grid"]["dz"] = 16
    settings["grid"]["max_cells"] = 1600
    settings["inversion"]["max_iterations"] = 18
    result = run_tomography_inversion(sources, receivers, travel_times, settings, boreholes=boreholes, insar=insar)
    assert not result.model_dataframe.empty
    assert result.model_dataframe["velocity_m_s"].gt(0).all()
    assert len(result.convergence) >= 3
    assert result.convergence["rmse_s"].iloc[-1] < result.convergence["rmse_s"].iloc[0]


def test_tomography_hard_velocity_constraint_is_projected():
    _, sources, receivers, travel_times, boreholes, insar, settings, *_ = _load_demo("hard_constraint")
    boreholes = boreholes.copy()
    boreholes["velocity_m_s"] = pd.NA
    boreholes.loc[boreholes["borehole_id"] == "BH-T2", "velocity_m_s"] = 1600.0
    settings["grid"]["dx"] = 28
    settings["grid"]["dz"] = 18
    settings["grid"]["max_cells"] = 1400
    settings["inversion"]["max_iterations"] = 6
    settings["borehole_prior"]["hard_radius_m"] = 22.0
    result = run_tomography_inversion(sources, receivers, travel_times, settings, boreholes=boreholes, insar=insar)
    hard = result.model_dataframe[result.model_dataframe["hard_constrained"]]
    assert not hard.empty
    assert np.allclose(hard["velocity_m_s"].to_numpy(float), 1600.0, rtol=0.02, atol=5.0)
