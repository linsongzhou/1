import pandas as pd

from src.demo.generate_forward_demo import generate_forward_demo


def test_forward_demo_outputs(tmp_path):
    paths = generate_forward_demo(tmp_path / "forward")
    for key in ["terrain", "electrodes", "measurements", "measurements_clean", "true_model", "boreholes", "insar"]:
        assert paths[key].exists()
    meas = pd.read_csv(paths["measurements"])
    truth = pd.read_csv(paths["true_model"])
    assert len(meas) > 100
    assert truth["true_resistivity_ohm_m"].gt(0).all()
    assert "true_anomaly_g" in truth.columns

