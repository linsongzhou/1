from src.inversion.ablation_study import run_ablation_study
from tests.v2_helpers import load_forward_case


def test_ablation_study_runs_and_exports_metrics(tmp_path):
    paths, electrodes, measurements, terrain, insar, boreholes, ert, settings, *_ = load_forward_case(tmp_path)
    import pandas as pd

    true_model = pd.read_csv(paths["true_model"])
    table, outputs = run_ablation_study(terrain, insar, ert, boreholes, electrodes, measurements, settings, true_model)
    assert len(table) == 4
    assert {"method", "normalized_data_misfit", "runtime_seconds", "converged"}.issubset(table.columns)
    assert "cooperative" in outputs
    out_csv = tmp_path / "ablation.csv"
    table.to_csv(out_csv, index=False)
    assert out_csv.exists()

