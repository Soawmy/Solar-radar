"""Plotly views for predicted Solar-System trajectories and orbital uncertainty.

The 3-D trajectory view only plots positions returned by the numerical
integrator. It does not invent complete orbital periods when the prediction
window is shorter than one.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from solar_radar.models import Trajectory
from solar_radar.config import GM_SUN_AU3_DAY2


BODY_COLORS = {
    "sun": "#FFC857",
    "mercury": "#A9B0BC",
    "venus": "#E6B566",
    "earth": "#4C9AFF",
    "moon": "#D6DEE8",
    "mars": "#FF765E",
    "jupiter": "#DFA66B",
    "saturn": "#E8D19A",
    "uranus": "#75D9E8",
    "neptune": "#638CFF",
}


def _base_layout(title: str, *, height: int = 680) -> dict:
    axis = {
        "showbackground": False,
        "showgrid": True,
        "gridcolor": "rgba(148,163,184,0.17)",
        "zeroline": True,
        "zerolinecolor": "rgba(148,163,184,0.22)",
        "showline": False,
        "ticks": "outside",
        "tickfont": {"color": "#94A3B8", "size": 10},
        "title": {"font": {"color": "#CBD5E1", "size": 12}},
    }
    return {
        "title": {"text": title, "x": 0.02, "xanchor": "left", "font": {"size": 17, "color": "#F8FAFC"}},
        "template": "plotly_dark",
        "height": height,
        "margin": {"l": 0, "r": 0, "t": 58, "b": 8},
        "paper_bgcolor": "#080D18",
        "plot_bgcolor": "#080D18",
        "font": {"color": "#DCE5F2", "family": "Inter, system-ui, sans-serif"},
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 10},
            "bgcolor": "rgba(8,13,24,0.65)",
        },
        "hoverlabel": {"bgcolor": "#111827", "bordercolor": "#334155", "font": {"color": "#F8FAFC"}},
        "scene": {
            "xaxis": {**axis, "title": {"text": "X · AU", "font": {"color": "#CBD5E1"}}},
            "yaxis": {**axis, "title": {"text": "Y · AU", "font": {"color": "#CBD5E1"}}},
            "zaxis": {**axis, "title": {"text": "Z · AU", "font": {"color": "#CBD5E1"}}},
            # The ecliptic is physically very thin at Solar-System scale. A
            # modest vertical exaggeration makes the 3-D scene readable.
            "aspectmode": "manual",
            "aspectratio": {"x": 1.0, "y": 1.0, "z": 0.38},
            "camera": {
                "eye": {"x": 1.65, "y": -1.85, "z": 1.18},
                "up": {"x": 0, "y": 0, "z": 1},
                "projection": {"type": "perspective"},
            },
            "bgcolor": "#080D18",
        },
        "uirevision": "solar-radar-trajectory-v2",
    }


def empty_scene(message: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(**_base_layout(message, height=620))
    fig.add_annotation(
        text="Run a prediction to populate this view with integrated trajectory samples.",
        x=0.5,
        y=0.48,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 13, "color": "#94A3B8"},
    )
    return fig


def _validated_trajectory(trajectory: Trajectory) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = np.asarray(trajectory.times_jd_tdb, dtype=float)
    positions = np.asarray(trajectory.positions_au, dtype=float)
    velocities = np.asarray(trajectory.velocities_au_per_day, dtype=float)
    if times.ndim != 1 or len(times) < 2:
        raise ValueError(f"{trajectory.designation}: at least two time samples are required.")
    if positions.shape != (len(times), 3) or velocities.shape != (len(times), 3):
        raise ValueError(f"{trajectory.designation}: invalid position/velocity array shape.")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(positions)) or not np.all(np.isfinite(velocities)):
        raise ValueError(f"{trajectory.designation}: non-finite trajectory values.")
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{trajectory.designation}: trajectory times must increase.")
    return times, positions, velocities


def _osculating_orbit_guide(
    position: np.ndarray,
    velocity: np.ndarray,
    sun_position: np.ndarray,
    sun_velocity: np.ndarray,
    *,
    samples: int = 180,
) -> np.ndarray | None:
    """Return a two-body osculating orbit guide for a bound initial state.

    The guide is context only. The bright solid trajectory remains the actual
    multi-body numerical integration returned by ASSIST/REBOUND.
    """
    r = np.asarray(position, dtype=float) - np.asarray(sun_position, dtype=float)
    v = np.asarray(velocity, dtype=float) - np.asarray(sun_velocity, dtype=float)
    radius = float(np.linalg.norm(r))
    if not np.isfinite(radius) or radius <= 0:
        return None
    h_vec = np.cross(r, v)
    h_norm = float(np.linalg.norm(h_vec))
    if not np.isfinite(h_norm) or h_norm <= 0:
        return None
    h_hat = h_vec / h_norm
    mu = float(GM_SUN_AU3_DAY2)
    e_vec = np.cross(v, h_vec) / mu - r / radius
    eccentricity = float(np.linalg.norm(e_vec))
    energy = float(np.dot(v, v) / 2.0 - mu / radius)
    if not np.isfinite(energy) or energy >= 0.0 or eccentricity >= 0.999999:
        # Hyperbolic/parabolic bodies do not have a closed ellipse to draw.
        return None
    semi_major = -mu / (2.0 * energy)
    if not np.isfinite(semi_major) or semi_major <= 0:
        return None
    if eccentricity > 1e-8:
        p_hat = e_vec / eccentricity
    else:
        p_hat = r / radius
    q_hat = np.cross(h_hat, p_hat)
    q_norm = float(np.linalg.norm(q_hat))
    if q_norm <= 0:
        return None
    q_hat /= q_norm
    theta = np.linspace(0.0, 2.0 * np.pi, samples)
    semi_latus = semi_major * (1.0 - eccentricity**2)
    denominator = 1.0 + eccentricity * np.cos(theta)
    radial = semi_latus / denominator
    relative = (radial * np.cos(theta))[:, None] * p_hat + (radial * np.sin(theta))[:, None] * q_hat
    return relative + np.asarray(sun_position, dtype=float)


def trajectory_figure(
    trajectories: list[Trajectory],
    *,
    focus_mode: str = "inner",
    target_designation: str | None = None,
    animate: bool = True,
) -> go.Figure:
    """Render integrated trajectories with focus modes and a time slider.

    Parameters
    ----------
    trajectories:
        Actual target and massive-body trajectories returned by the integrator.
    focus_mode:
        ``inner`` shows the inner planets and target; ``full`` shows every
        supplied body; ``target`` translates the scene to the target's initial
        position for a local relative view.
    target_designation:
        User-selected target name. If omitted, the first non-planet trajectory
        is treated as the target.
    animate:
        Add a Plotly timeline slider and play/pause controls.
    """
    if not trajectories:
        return empty_scene("Solar System · no prediction loaded")

    body_names = set(BODY_COLORS)
    target = None
    if target_designation:
        key = target_designation.strip().casefold()
        target = next(
            (item for item in trajectories if item.designation.strip().casefold() == key),
            None,
        )
    if target is None:
        target = next(
            (item for item in trajectories if item.designation.strip().casefold() not in body_names),
            trajectories[-1],
        )

    mode = focus_mode.strip().casefold().replace(" ", "_")
    if mode in {"inner", "inner_solar_system"}:
        allowed = {"sun", "mercury", "venus", "earth", "moon", "mars"}
        visible = [
            item for item in trajectories
            if item is target or item.designation.strip().casefold() in allowed
        ]
        title_mode = "Inner Solar System"
    elif mode in {"target", "target_centered", "target-centred", "target_centered_neighborhood"}:
        visible = list(trajectories)
        title_mode = "Target-centred view"
    elif mode in {"full", "full_solar_system"}:
        visible = list(trajectories)
        title_mode = "Full Solar System"
    else:
        raise ValueError("focus_mode must be 'inner', 'full', or 'target'.")

    if target not in visible:
        visible.append(target)

    validated = []
    for item in visible:
        times, positions, velocities = _validated_trajectory(item)
        validated.append((item, times, positions, velocities))

    target_entry = next(entry for entry in validated if entry[0] is target)
    target_times = target_entry[1]
    target_positions = target_entry[2]
    sun_entry = next((entry for entry in validated if entry[0].designation.strip().casefold() == "sun"), None)
    origin = target_positions[0].copy() if mode in {"target", "target_centered", "target-centred", "target_centered_neighborhood"} else np.zeros(3)

    transformed = []
    all_points = []
    for item, times, positions, velocities in validated:
        shifted = positions - origin
        transformed.append((item, times, shifted, velocities))
        all_points.append(shifted)

    sun_entry = next((entry for entry in validated if entry[0].designation.strip().casefold() == "sun"), None)
    orbit_guides = []
    # Draw faint, mathematically derived osculating orbit guides. These are
    # two-body context curves based on the initial state, not N-body output.
    if sun_entry is not None:
        sun_position = sun_entry[2][0]
        sun_velocity = sun_entry[3][0]
        for item, times, positions, velocities in transformed:
            if item.designation.strip().casefold() == "sun":
                continue
            guide = _osculating_orbit_guide(
                np.asarray(item.positions_au, dtype=float)[0],
                velocities[0],
                sun_position,
                sun_velocity,
            )
            if guide is not None:
                guide = guide - origin
                orbit_guides.append((item, guide))
                all_points.append(guide)

    all_xyz = np.vstack(all_points)
    finite_abs = np.abs(all_xyz[np.isfinite(all_xyz)])
    limit = float(np.max(finite_abs)) if finite_abs.size else 1.0
    if not np.isfinite(limit) or limit < 1e-6:
        limit = 1.0
    limit *= 1.12

    horizon = float(target_times[-1] - target_times[0])
    title = f"{title_mode} · {target.designation} · {horizon:.1f}-day forecast"
    fig = go.Figure()
    moving_trace_indices: list[int] = []
    frame_sources: list[tuple[np.ndarray, np.ndarray]] = []
    start_target = None
    end_target = None

    for item, guide in orbit_guides:
        guide_key = item.designation.strip().casefold()
        guide_color = "#FF8BA0" if item is target else BODY_COLORS.get(guide_key, "#FF8BA0")
        fig.add_trace(go.Scatter3d(
            x=guide[:, 0], y=guide[:, 1], z=guide[:, 2],
            mode="lines",
            name=f"{item.designation} · osculating orbit guide",
            legendgroup=item.designation,
            line={"color": guide_color, "width": 1.2, "dash": "dot"},
            opacity=0.36,
            hoverinfo="skip",
        ))

    for item, times, positions, velocities in transformed:
        name_key = item.designation.strip().casefold()
        is_target = item is target
        color = "#FF5577" if is_target else BODY_COLORS.get(name_key, "#FF5577")
        width = 5 if is_target else (3 if name_key in {"sun", "earth", "mars", "venus"} else 2)
        custom_days = times - times[0]

        fig.add_trace(go.Scatter3d(
            x=positions[:, 0],
            y=positions[:, 1],
            z=positions[:, 2],
            mode="lines",
            name=f"{item.designation} · predicted track" if is_target else item.designation,
            legendgroup=item.designation,
            line={"color": color, "width": width},
            customdata=custom_days,
            hovertemplate=(
                f"<b>{item.designation}</b><br>"
                "Forecast day: +%{customdata:.2f} d<br>"
                "X: %{x:.5f} AU<br>Y: %{y:.5f} AU<br>Z: %{z:.5f} AU"
                "<extra></extra>"
            ),
        ))

        if is_target:
            start_target = positions[0]
            end_target = positions[-1]
            fig.add_trace(go.Scatter3d(
                x=[start_target[0]], y=[start_target[1]], z=[start_target[2]],
                mode="markers", name="Prediction start",
                marker={"size": 7, "symbol": "diamond", "color": "#FFFFFF", "line": {"color": "#FF5577", "width": 2}},
                hovertemplate="<b>Prediction start</b><extra></extra>",
            ))
            fig.add_trace(go.Scatter3d(
                x=[end_target[0]], y=[end_target[1]], z=[end_target[2]],
                mode="markers", name="Predicted end",
                marker={"size": 10, "symbol": "diamond", "color": "#FF5577", "line": {"color": "#FFFFFF", "width": 1}},
                hovertemplate="<b>Predicted end</b><extra></extra>",
            ))

        marker_size = 8 if is_target else (13 if name_key == "sun" else 5)
        marker_symbol = "circle" if not is_target else "circle"
        moving_trace_indices.append(len(fig.data))
        fig.add_trace(go.Scatter3d(
            x=[positions[0, 0]], y=[positions[0, 1]], z=[positions[0, 2]],
            mode="markers",
            name=f"{item.designation} · current marker",
            legendgroup=item.designation,
            showlegend=False,
            marker={"size": marker_size, "symbol": marker_symbol, "color": color, "line": {"color": "#FFFFFF", "width": 0.5}},
            customdata=[0.0],
            hovertemplate=f"<b>{item.designation}</b><br>Forecast day: +%{{customdata:.2f}} d<extra></extra>",
        ))
        frame_sources.append((times - times[0], positions))

    # Animate all body markers together. Limit frame count so a long, finely
    # sampled prediction remains responsive in a browser.
    if animate and moving_trace_indices:
        sample_count = min(len(frame_sources[0][0]), 61)
        frame_indices = np.unique(np.linspace(
            0, len(frame_sources[0][0]) - 1, sample_count, dtype=int
        ))
        frames = []
        slider_steps = []
        for frame_index in frame_indices:
            frame_data = []
            days = float(frame_sources[0][0][frame_index])
            for days_axis, positions in frame_sources:
                idx = min(frame_index, len(positions) - 1)
                frame_data.append(go.Scatter3d(
                    x=[positions[idx, 0]],
                    y=[positions[idx, 1]],
                    z=[positions[idx, 2]],
                    customdata=[float(days_axis[idx])],
                ))
            frame_name = f"sample-{int(frame_index)}"
            frames.append(go.Frame(
                name=frame_name,
                data=frame_data,
                traces=moving_trace_indices,
            ))
            slider_steps.append({
                "method": "animate",
                "label": f"+{days:.1f} d",
                "args": [[frame_name], {
                    "mode": "immediate",
                    "frame": {"duration": 0, "redraw": True},
                    "transition": {"duration": 0},
                }],
            })
        fig.frames = frames
        fig.update_layout(
            updatemenus=[{
                "type": "buttons",
                "showactive": False,
                "x": 1.0,
                "y": 1.12,
                "xanchor": "right",
                "yanchor": "top",
                "buttons": [
                    {"label": "▶ Play", "method": "animate", "args": [None, {"fromcurrent": True, "frame": {"duration": 75, "redraw": True}, "transition": {"duration": 0}}]},
                    {"label": "Ⅱ Pause", "method": "animate", "args": [[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}, "transition": {"duration": 0}}]},
                ],
                "font": {"color": "#F8FAFC"},
                "bgcolor": "#172033",
                "bordercolor": "#334155",
            }],
            sliders=[{
                "active": 0,
                "x": 0.03,
                "len": 0.88,
                "y": -0.02,
                "currentvalue": {"prefix": "Forecast time: ", "font": {"color": "#E2E8F0"}},
                "steps": slider_steps,
                "bgcolor": "#1E293B",
                "bordercolor": "#334155",
                "font": {"color": "#CBD5E1", "size": 10},
            }],
        )

    axis_range = [-limit, limit]
    layout = _base_layout(title)
    layout["scene"].update({
        "xaxis": {**layout["scene"]["xaxis"], "range": axis_range},
        "yaxis": {**layout["scene"]["yaxis"], "range": axis_range},
        "zaxis": {**layout["scene"]["zaxis"], "range": axis_range},
    })
    if mode in {"target", "target_centered", "target-centred", "target_centered_neighborhood"}:
        layout["scene"]["xaxis"]["title"]["text"] = "ΔX from target start · AU"
        layout["scene"]["yaxis"]["title"]["text"] = "ΔY from target start · AU"
        layout["scene"]["zaxis"]["title"]["text"] = "ΔZ from target start · AU"
    fig.update_layout(**layout)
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

    if not isinstance(result_index, int) or result_index < 0 or result_index >= len(results):
        raise ValueError("The requested uncertainty result index is invalid.")

    result = results[result_index]
    try:
        uncertainty = result["uncertainty"]
        axes = np.asarray(uncertainty["principal_axes_1sigma_km"], dtype=float)
        directions = np.asarray(uncertainty["principal_directions"], dtype=float)
        day = float(result["days_since_covariance_epoch"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("The covariance result is missing valid uncertainty fields.") from exc

    if axes.shape != (3,) or directions.shape != (3, 3):
        raise ValueError("The uncertainty ellipsoid must have three axes.")
    if not np.all(np.isfinite(axes)) or not np.all(np.isfinite(directions)) or not np.isfinite(day) or np.any(axes <= 0):
        raise ValueError("The uncertainty ellipsoid contains invalid values.")
    if not np.allclose(directions @ directions.T, np.eye(3), rtol=0.0, atol=1e-4):
        raise ValueError("The reported principal directions are not orthonormal.")
    return result, axes, directions, day


def uncertainty_figure(report: dict, result_index: int = 0) -> go.Figure:
    """Render the reported 1-sigma position ellipsoid in kilometre offsets."""
    _, axes, directions, day_since_covariance = _validated_uncertainty_entry(report, result_index)
    results = report["results"]
    forecast_day = day_since_covariance - float(results[0]["days_since_covariance_epoch"])

    azimuth = np.linspace(0.0, 2.0 * np.pi, 48)
    polar = np.linspace(0.0, np.pi, 28)
    azimuth_grid, polar_grid = np.meshgrid(azimuth, polar)
    unit_sphere = np.stack((
        np.cos(azimuth_grid) * np.sin(polar_grid),
        np.sin(azimuth_grid) * np.sin(polar_grid),
        np.cos(polar_grid),
    ), axis=-1)
    local_points = unit_sphere * axes.reshape(1, 1, 3)
    global_offsets = local_points @ directions

    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=global_offsets[..., 0], y=global_offsets[..., 1], z=global_offsets[..., 2],
        name="1σ position ellipsoid",
        colorscale=[[0, "#2878B5"], [1, "#A9D7F5"]],
        opacity=0.62, showscale=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter3d(
        x=[0.0], y=[0.0], z=[0.0], mode="markers",
        marker={"size": 5, "color": "#FFFFFF"}, name="Mean position",
    ))
    for axis_index, axis_label in enumerate(("Largest", "Middle", "Smallest")):
        endpoint = axes[axis_index] * directions[axis_index]
        fig.add_trace(go.Scatter3d(
            x=[-endpoint[0], endpoint[0]], y=[-endpoint[1], endpoint[1]], z=[-endpoint[2], endpoint[2]],
            mode="lines", name=f"{axis_label} principal axis: {axes[axis_index]:.3f} km",
            line={"width": 4},
        ))
    fig.update_layout(**_base_layout(f"Apophis 1σ position ellipsoid · +{forecast_day:.0f} days", height=610))
    fig.update_layout(scene={
        "xaxis": {"title": "ΔX [km]"},
        "yaxis": {"title": "ΔY [km]"},
        "zaxis": {"title": "ΔZ [km]"},
        "aspectmode": "data",
        "camera": {"eye": {"x": 1.5, "y": -1.6, "z": 1.0}},
    })
    return fig


def uncertainty_growth_figure(report: dict) -> go.Figure:
    """Plot the three principal 1-sigma position axes across the forecast."""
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
    for column, label in enumerate(labels):
        fig.add_trace(go.Scatter(
            x=forecast_days,
            y=values[:, column],
            mode="lines+markers",
            name=label,
        ))
    fig.update_layout(
        title={"text": "Position uncertainty growth", "x": 0.02},
        template="plotly_dark",
        height=420,
        margin={"l": 10, "r": 10, "t": 55, "b": 10},
        xaxis_title="Days after covariance epoch",
        yaxis_title="1σ principal semi-axis · km",
        paper_bgcolor="#080D18",
        plot_bgcolor="#080D18",
        legend={"orientation": "h", "y": 1.02},
    )
    return fig
