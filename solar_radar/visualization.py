"""Plotly 3D views. Plots only what it is given; never generates positions."""
from __future__ import annotations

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
    fig = empty_scene(f"{len(trajectories)} trajectory(s), frame: {trajectories[0].frame}")
    fig.update_layout(scene_aspectmode="data")
    for t in trajectories:
        p = t.positions_au
        fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="lines", name=t.designation))
    return fig
