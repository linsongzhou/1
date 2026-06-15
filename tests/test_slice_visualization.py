import numpy as np
import pandas as pd

from src.visualization.plots_2d import horizontal_slice_subset, model_slice, slice_summary


def _sample_model() -> pd.DataFrame:
    xs = np.linspace(0, 40, 5)
    ys = np.linspace(0, 30, 4)
    zs = np.array([-20.0, -10.0, 0.0])
    rows = []
    for z in zs:
        for x in xs:
            for y in ys:
                rows.append(
                    {
                        "x": x,
                        "y": y,
                        "z": z,
                        "resistivity_ohm_m": 100 + x * 2 + y + abs(z),
                        "fusion_anomaly_probability": min((x + y) / 80.0, 1.0),
                        "uncertainty_index": min(abs(z) / 30.0 + x / 200.0, 1.0),
                        "conflict_index": min(y / 40.0, 1.0),
                    }
                )
    return pd.DataFrame(rows)


def test_horizontal_slice_subset_and_summary():
    model = _sample_model()
    subset = horizontal_slice_subset(model, z_value=-10.0, tolerance=0.1)
    assert not subset.empty
    assert subset["z"].nunique() == 1
    summary = slice_summary(subset, "resistivity_ohm_m")
    assert summary["count"] == len(subset)
    assert summary["max"] > summary["min"]
    assert summary["mean"] is not None


def test_model_slice_renders_heatmap_and_overlays():
    model = _sample_model()
    boreholes = pd.DataFrame({"borehole_id": ["BH1"], "x": [10.0], "y": [15.0]})
    recs = pd.DataFrame({"priority": [1], "x": [35.0], "y": [20.0]})
    fig = model_slice(
        model,
        "fusion_anomaly_probability",
        z_value=-10.0,
        tolerance=0.1,
        boreholes=boreholes,
        recommendations=recs,
        show_points=True,
        show_contours=True,
        grid_resolution=60,
    )
    trace_names = {getattr(trace, "name", "") for trace in fig.data}
    assert "插值切片" in trace_names
    assert "等值线" in trace_names
    assert "钻孔" in trace_names
    assert "推荐补充钻孔" in trace_names
