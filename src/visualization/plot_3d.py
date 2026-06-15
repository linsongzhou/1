from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go


CATEGORY_COLORS = {
    "known_lithology": "#2f4858",
    "normal_zone": "#9aa0a6",
    "low_resistivity_anomaly": "#1f77b4",
    "high_resistivity_anomaly": "#d62728",
    "active_anomaly_zone": "#ff7f0e",
    "conflict_zone": "#7b2cbf",
    "high_uncertainty_zone": "#6c757d",
}


def terrain_surface_trace(terrain: pd.DataFrame | None) -> go.Surface | None:
    if terrain is None or terrain.empty:
        return None
    pivot = terrain.pivot_table(index="y", columns="x", values="elevation", aggfunc="mean")
    if pivot.shape[0] < 2 or pivot.shape[1] < 2:
        return None
    return go.Surface(
        x=pivot.columns.to_numpy(),
        y=pivot.index.to_numpy(),
        z=pivot.to_numpy(),
        colorscale="Earth",
        opacity=0.72,
        name="地形表面",
        showscale=False,
    )


def build_3d_overview(
    terrain: pd.DataFrame | None = None,
    insar: pd.DataFrame | None = None,
    ert: pd.DataFrame | None = None,
    boreholes: pd.DataFrame | None = None,
    model: pd.DataFrame | None = None,
    recommendations: pd.DataFrame | None = None,
    opacity: float = 0.45,
    point_size: int = 4,
    max_points: int = 6500,
) -> go.Figure:
    """Build the main interactive 3D scene."""
    fig = go.Figure()
    trace = terrain_surface_trace(terrain)
    if trace:
        fig.add_trace(trace)
    if insar is not None and not insar.empty:
        fig.add_trace(
            go.Scatter3d(
                x=insar["x"],
                y=insar["y"],
                z=insar["elevation"],
                mode="markers",
                marker=dict(size=point_size, color=insar["velocity_mm_year"], colorscale="RdBu", colorbar=dict(title="mm/a")),
                name="InSAR 形变点",
                text=insar.get("point_id", ""),
                hovertemplate="InSAR<br>x=%{x:.1f}<br>y=%{y:.1f}<br>v=%{marker.color:.2f} mm/a<extra></extra>",
            )
        )
    if boreholes is not None and not boreholes.empty:
        _add_borehole_traces(fig, boreholes)
    if model is not None and not model.empty:
        _add_model_category_traces(fig, model, opacity, point_size, max_points)
    elif ert is not None and not ert.empty:
        sample = _sample(ert, max_points)
        fig.add_trace(
            go.Scatter3d(
                x=sample["x"],
                y=sample["y"],
                z=sample["z"],
                mode="markers",
                marker=dict(size=point_size, color=np.log10(sample["resistivity_ohm_m"]), colorscale="Viridis", opacity=opacity),
                name="电阻率点",
                hovertemplate="电阻率=%{text:.1f} Ω·m<extra></extra>",
                text=sample["resistivity_ohm_m"],
            )
        )
    if recommendations is not None and not recommendations.empty:
        fig.add_trace(
            go.Scatter3d(
                x=recommendations["x"],
                y=recommendations["y"],
                z=np.zeros(len(recommendations)) + _surface_reference(terrain, recommendations),
                mode="markers+text",
                marker=dict(symbol="diamond", size=9, color="#00b4d8", line=dict(color="#023e8a", width=1.5)),
                text=[f"R{p}" for p in recommendations["priority"]],
                name="推荐补充钻孔",
                hovertemplate="推荐孔 R%{text}<br>x=%{x:.1f}<br>y=%{y:.1f}<extra></extra>",
            )
        )
    fig.update_layout(
        title="三维多源协同地质模型",
        scene=dict(
            xaxis_title="X / m",
            yaxis_title="Y / m",
            zaxis_title="高程 / m",
            aspectmode="data",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=0, r=0, t=70, b=0),
        height=720,
    )
    return fig


def _add_model_category_traces(fig: go.Figure, model: pd.DataFrame, opacity: float, point_size: int, max_points: int) -> None:
    categories = [
        "low_resistivity_anomaly",
        "high_resistivity_anomaly",
        "active_anomaly_zone",
        "conflict_zone",
        "high_uncertainty_zone",
        "known_lithology",
    ]
    names = {
        "low_resistivity_anomaly": "低阻异常体",
        "high_resistivity_anomaly": "高阻异常体",
        "active_anomaly_zone": "活动异常区",
        "conflict_zone": "冲突区",
        "high_uncertainty_zone": "高不确定性区",
        "known_lithology": "钻孔硬约束岩层",
    }
    for cat in categories:
        subset = model[model["final_category"] == cat]
        if subset.empty:
            continue
        sample = _sample(subset, max(300, max_points // len(categories)))
        fig.add_trace(
            go.Scatter3d(
                x=sample["x"],
                y=sample["y"],
                z=sample["z"],
                mode="markers",
                marker=dict(size=point_size, color=CATEGORY_COLORS.get(cat, "#999999"), opacity=opacity),
                name=names[cat],
                customdata=np.stack(
                    [
                        sample.get("fusion_anomaly_probability", pd.Series(0, index=sample.index)),
                        sample.get("uncertainty_index", pd.Series(0, index=sample.index)),
                        sample.get("conflict_index", pd.Series(0, index=sample.index)),
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    f"{names[cat]}<br>x=%{{x:.1f}}<br>y=%{{y:.1f}}<br>z=%{{z:.1f}}"
                    "<br>异常概率=%{customdata[0]:.2f}<br>不确定性=%{customdata[1]:.2f}<br>冲突=%{customdata[2]:.2f}<extra></extra>"
                ),
            )
        )


def _add_borehole_traces(fig: go.Figure, boreholes: pd.DataFrame) -> None:
    colors = {
        "limestone": "#8e9aaf",
        "sandstone": "#d4a373",
        "mudstone": "#8d6e63",
        "fractured_zone": "#d62828",
        "weak_interlayer": "#f77f00",
        "weathered_rock": "#fcbf49",
        "clay": "#b08968",
    }
    for bh_id, g in boreholes.groupby("borehole_id"):
        g = g.sort_values("top_depth")
        x = float(g["x"].iloc[0])
        y = float(g["y"].iloc[0])
        fig.add_trace(
            go.Scatter3d(
                x=[x, x],
                y=[y, y],
                z=[float(g["collar_elevation"].iloc[0]), float(g["bottom_elevation"].min())],
                mode="lines",
                line=dict(color="#111827", width=5),
                name=f"钻孔 {bh_id}",
                showlegend=False,
                hovertemplate=f"钻孔 {bh_id}<extra></extra>",
            )
        )
        for row in g.itertuples():
            fig.add_trace(
                go.Scatter3d(
                    x=[x, x],
                    y=[y, y],
                    z=[row.top_elevation, row.bottom_elevation],
                    mode="lines",
                    line=dict(color=colors.get(str(row.lithology), "#adb5bd"), width=9),
                    name="钻孔地层",
                    showlegend=False,
                    hovertemplate=f"{bh_id}<br>{row.lithology}<br>{row.top_depth:.1f}-{row.bottom_depth:.1f} m<extra></extra>",
                )
            )


def _sample(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    if len(df) <= max_points:
        return df
    return df.sample(max_points, random_state=42)


def _surface_reference(terrain: pd.DataFrame | None, recs: pd.DataFrame) -> np.ndarray:
    if terrain is None or terrain.empty:
        return np.zeros(len(recs))
    from scipy.spatial import cKDTree

    tree = cKDTree(terrain[["x", "y"]].to_numpy(float))
    _, idx = tree.query(recs[["x", "y"]].to_numpy(float), k=1)
    return terrain["elevation"].to_numpy(float)[idx] + 8


def save_figure_html(fig: go.Figure, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(target), include_plotlyjs=True, full_html=True)
    return target
