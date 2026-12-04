"""Plotly 3D views for trajectories and orbital uncertainty."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from solar_radar.models import Trajectory


def empty_scene(message: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title={"text": message, "x": 0.5},
        template="plotly_dark",
        height=600,
        margin={"l": 0, "r": 0, "t": 50, "b": 0},
        scene={
            "xaxis": {"title": {"text": "x [au]"}},
            "yaxis": {"title": {"text": "y [au]"}},
            "zaxis": {"title": {"text": "z [au]"}},
            "aspectmode": "cube",
        },
    )
    return fig


def trajectory_figure(trajectories: list[Trajectory]) -> go.Figure:
    if not trajectories:
        return empty_scene("No trajectory data: run a prediction first")

    fig = empty_scene(
        f"{len(trajectories)} trajectory(s), frame: {trajectories[0].frame}"
    )
    fig.update_layout(scene_aspectmode="data")

    for trajectory in trajectories:
        positions = trajectory.positions_au
        fig.add_trace(
            go.Scatter3d(
                x=positions[:, 0],
                y=positions[:, 1],
                z=positions[:, 2],
                mode="lines",
                name=trajectory.designation,
            )
        )

    return fig


def _validated_uncertainty_entry(
    report: dict,
    result_index: int,
) -> tuple[dict, np.ndarray, np.ndarray, float]:
    """Validate one covariance result before rendering it."""
    if not isinstance(report, dict):
        raise ValueError("The uncertainty report must be a dictionary.")

    results = report.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError("The uncertainty report contains no results.")

    if (
        not isinstance(result_index, int)
        or result_index < 0
        or result_index >= len(results)
    ):
        raise ValueError("The requested uncertainty result index is invalid.")

    result = results[result_index]
    try:
        uncertainty = result["uncertainty"]
        axes = np.asarray(
            uncertainty["principal_axes_1sigma_km"],
            dtype=float,
        )
        directions = np.asarray(
            uncertainty["principal_directions"],
            dtype=float,
        )
        day = float(result["days_since_covariance_epoch"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "The covariance result is missing valid uncertainty fields."
        ) from exc

    if axes.shape != (3,) or directions.shape != (3, 3):
        raise ValueError("The uncertainty ellipsoid must have three axes.")

    if (
        not np.all(np.isfinite(axes))
        or not np.all(np.isfinite(directions))
        or not np.isfinite(day)
        or np.any(axes <= 0)
    ):
        raise ValueError("The uncertainty ellipsoid contains invalid values.")

    # The report stores the three principal directions as orthonormal rows.
    if not np.allclose(
        directions @ directions.T,
        np.eye(3),
        rtol=0.0,
        atol=1e-4,
    ):
        raise ValueError(
            "The reported principal directions are not orthonormal."
        )

    return result, axes, directions, day


def uncertainty_figure(
    report: dict,
    result_index: int = 0,
) -> go.Figure:
    """Render a 1-sigma position ellipsoid using physical kilometre axes.

    Coordinates are offsets from the mean position, so the small uncertainty
    region remains legible instead of disappearing on an AU-scale solar-system
    plot.
    """
    _, axes, directions, day_since_covariance = (
        _validated_uncertainty_entry(report, result_index)
    )

    results = report["results"]
    forecast_day = (
        day_since_covariance
        - float(results[0]["days_since_covariance_epoch"])
    )

    azimuth = np.linspace(0.0, 2.0 * np.pi, 48)
    polar = np.linspace(0.0, np.pi, 28)
    azimuth_grid, polar_grid = np.meshgrid(azimuth, polar)

    unit_sphere = np.stack(
        (
            np.cos(azimuth_grid) * np.sin(polar_grid),
            np.sin(azimuth_grid) * np.sin(polar_grid),
            np.cos(polar_grid),
        ),
        axis=-1,
    )

    # Principal directions are stored as rows, one eigenvector per axis.
    local_points = unit_sphere * axes.reshape(1, 1, 3)
    global_offsets = local_points @ directions

    fig = go.Figure()

    fig.add_trace(
        go.Surface(
            x=global_offsets[..., 0],
            y=global_offsets[..., 1],
            z=global_offsets[..., 2],
            name="1σ position ellipsoid",
            colorscale=[[0, "#2878B5"], [1, "#A9D7F5"]],
            opacity=0.62,
            showscale=False,
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=[0.0],
            y=[0.0],
            z=[0.0],
            mode="markers",
            marker={"size": 5, "color": "#FFFFFF"},
            name="Mean position",
        )
    )

    for axis_index, axis_label in enumerate(
        ("Largest principal axis", "Middle principal axis", "Smallest principal axis")
    ):
        endpoint = axes[axis_index] * directions[axis_index]

        fig.add_trace(
            go.Scatter3d(
                x=[-endpoint[0], endpoint[0]],
                y=[-endpoint[1], endpoint[1]],
                z=[-endpoint[2], endpoint[2]],
                mode="lines",
                name=f"{axis_label}: {axes[axis_index]:.3f} km",
                line={"width": 4},
            )
        )

    fig.update_layout(
        title={
            "text": f"Apophis 1σ position ellipsoid · +{forecast_day:.0f} days",
            "x": 0.5,
        },
        template="plotly_dark",
        height=600,
        margin={"l": 0, "r": 0, "t": 55, "b": 0},
        scene={
            "xaxis": {"title": {"text": "ΔX [km]"}},
            "yaxis": {"title": {"text": "ΔY [km]"}},
            "zaxis": {"title": {"text": "ΔZ [km]"}},
            "aspectmode": "data",
        },
        legend={"orientation": "h"},
    )

    return fig


def uncertainty_growth_figure(report: dict) -> go.Figure:
    """Plot all three principal 1-sigma position axes across the forecast."""
    results = report.get("results") if isinstance(report, dict) else None

    if not isinstance(results, list) or not results:
        raise ValueError("The uncertainty report contains no results.")

    first_day = float(results[0]["days_since_covariance_epoch"])
    forecast_days: list[float] = []
    principal_axes: list[list[float]] = []

    for index in range(len(results)):
        _, axes, _, day = _validated_uncertainty_entry(report, index)
        forecast_days.append(day - first_day)
        principal_axes.append(axes.tolist())

    values = np.asarray(principal_axes, dtype=float)

    fig = go.Figure()
    labels = ("Largest", "Intermediate", "Smallest")

    for axis_index, label in enumerate(labels):
        fig.add_trace(
            go.Scatter(
                x=forecast_days,
                y=values[:, axis_index],
                mode="lines+markers",
                name=label,
            )
        )

    fig.update_layout(
        title={"text": "Apophis position uncertainty", "x": 0.5},
        template="plotly_dark",
        height=380,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        xaxis_title="Days after forecast start",
        yaxis_title="1σ principal semi-axis [km]",
        legend={"orientation": "h"},
    )

    return fig
