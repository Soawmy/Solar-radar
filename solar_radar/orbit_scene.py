"""Cinematic, full-canvas 3D view of Solar Radar's numerical trajectories.

This module is presentation-only. Positions and paths are taken exclusively
from the supplied integrated trajectories. Planet symbol radii are exaggerated
for legibility; all trajectory coordinates remain in astronomical units.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import plotly.graph_objects as go


_BODY_STYLE = {
    "sun": ("#ffd166", 1.45),
    "mercury": ("#9ca3ad", 0.58),
    "venus": ("#e6bd83", 0.78),
    "earth": ("#4d9eff", 0.82),
    "moon": ("#d3d8df", 0.42),
    "mars": ("#e87857", 0.70),
    "jupiter": ("#d9b18a", 1.18),
    "saturn": ("#e6d3a8", 1.08),
    "uranus": ("#86dce3", 0.95),
    "neptune": ("#628bff", 0.94),
    "pluto": ("#b8a5d6", 0.56),
}
_TARGET_COLOR = "#ffc65c"
_BACKGROUND = "#050811"
_MU_SUN_AU3_DAY2 = 0.0002959122082855911


@dataclass(frozen=True)
class _Track:
    name: str
    times: np.ndarray
    xyz: np.ndarray
    velocity0: np.ndarray | None
    target: bool
    color: str
    radius_factor: float


def _get_track(item: object) -> tuple[str, np.ndarray, np.ndarray, np.ndarray | None] | None:
    name = str(getattr(item, "designation", "")).strip() or "Unknown body"
    try:
        times = np.asarray(getattr(item, "times_jd_tdb"), dtype=float).reshape(-1)
        xyz = np.asarray(getattr(item, "positions_au"), dtype=float)
    except (TypeError, ValueError, AttributeError):
        return None
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(times) != len(xyz) or len(times) < 1:
        return None
    velocities = None
    try:
        candidate = np.asarray(getattr(item, "velocities_au_per_day"), dtype=float)
        if candidate.ndim == 2 and candidate.shape == xyz.shape:
            velocities = candidate
    except (TypeError, ValueError, AttributeError):
        pass
    finite = np.isfinite(times) & np.all(np.isfinite(xyz), axis=1)
    if velocities is not None:
        finite &= np.all(np.isfinite(velocities), axis=1)
    if not np.any(finite):
        return None
    first_valid = int(np.flatnonzero(finite)[0])
    velocity0 = velocities[first_valid].copy() if velocities is not None else None
    return name, times[finite], xyz[finite], velocity0


def _is_target(name: str, designation: str | None) -> bool:
    if not designation:
        return False
    candidate = name.casefold().strip()
    requested = designation.casefold().strip()
    return candidate == requested or candidate.startswith(requested + " ")


def _closest_index(times: np.ndarray, epoch: float) -> int:
    if len(times) == 1:
        return 0
    return int(np.argmin(np.abs(times - epoch)))


def _camera(camera_mode: str) -> dict:
    mode = str(camera_mode or "oblique").casefold().replace("_", "-")
    if mode == "side-view":
        mode = "side"
    eyes = {
        "oblique": (1.35, 1.48, 1.12),
        "top-down": (0.02, 0.02, 2.45),
        "edge-on": (0.02, 2.55, 0.10),
        "side": (2.55, 0.02, 0.10),
    }
    return {
        "eye": dict(zip(("x", "y", "z"), eyes.get(mode, eyes["oblique"]))),
        "up": {"x": 0, "y": 0, "z": 1},
        "projection": {"type": "orthographic"},
    }


def _osculating_orbit(position: np.ndarray, velocity: np.ndarray | None) -> np.ndarray | None:
    """Return a two-body osculating conic guide from a body's initial state."""
    if velocity is None:
        return None
    r = np.asarray(position, dtype=float)
    v = np.asarray(velocity, dtype=float)
    r_norm = float(np.linalg.norm(r))
    h = np.cross(r, v)
    h_norm = float(np.linalg.norm(h))
    if r_norm <= 0 or h_norm <= 0 or not np.all(np.isfinite(h)):
        return None
    h_hat = h / h_norm
    e_vec = np.cross(v, h) / _MU_SUN_AU3_DAY2 - r / r_norm
    eccentricity = float(np.linalg.norm(e_vec))
    if not np.isfinite(eccentricity) or eccentricity >= 20:
        return None
    p = h_norm * h_norm / _MU_SUN_AU3_DAY2
    peri_hat = r / r_norm if eccentricity < 1e-8 else e_vec / eccentricity
    transverse_hat = np.cross(h_hat, peri_hat)
    transverse_norm = float(np.linalg.norm(transverse_hat))
    if transverse_norm <= 0:
        return None
    transverse_hat /= transverse_norm
    if eccentricity < 1.0:
        theta = np.linspace(-np.pi, np.pi, 481)
    else:
        limit = float(np.arccos(-1.0 / eccentricity))
        theta = np.linspace(-limit + 1e-4, limit - 1e-4, 481)
    denominator = 1.0 + eccentricity * np.cos(theta)
    valid = denominator > 1e-8
    if not np.any(valid):
        return None
    radius = p / denominator[valid]
    return radius[:, None] * (
        np.cos(theta[valid])[:, None] * peri_hat
        + np.sin(theta[valid])[:, None] * transverse_hat
    )


def _sphere_geometry(latitudes: int = 13, longitudes: int = 25):
    lat = np.linspace(-np.pi / 2, np.pi / 2, latitudes)
    lon = np.linspace(0, 2 * np.pi, longitudes, endpoint=False)
    vertices = np.array([
        (np.cos(phi) * np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi))
        for phi in lat for theta in lon
    ], dtype=float)
    faces_i, faces_j, faces_k = [], [], []
    for row in range(latitudes - 1):
        for col in range(longitudes):
            a = row * longitudes + col
            b = row * longitudes + (col + 1) % longitudes
            c = (row + 1) * longitudes + col
            d = (row + 1) * longitudes + (col + 1) % longitudes
            faces_i.extend((a, b))
            faces_j.extend((c, c))
            faces_k.extend((d, d))
    return vertices, np.asarray(faces_i), np.asarray(faces_j), np.asarray(faces_k)


_SPHERE, _FACE_I, _FACE_J, _FACE_K = _sphere_geometry(11, 21)


def _sphere_xyz(center: np.ndarray, radius: float) -> tuple[list[float], list[float], list[float]]:
    points = _SPHERE * radius + np.asarray(center, dtype=float)[None, :]
    return points[:, 0].tolist(), points[:, 1].tolist(), points[:, 2].tolist()


def _star_field(radius: float, z_radius: float) -> go.Scatter3d:
    rng = np.random.default_rng(20261204)
    count = 220
    x = rng.uniform(-radius, radius, count)
    y = rng.uniform(-radius, radius, count)
    z = rng.uniform(-z_radius, z_radius, count)
    sizes = rng.choice([1, 1, 1, 1.5, 2], count)
    return go.Scatter3d(
        x=x, y=y, z=z, mode="markers",
        marker=dict(size=sizes, color="rgba(180,205,235,0.42)"),
        hoverinfo="skip", showlegend=False, name="Decorative star field",
    )


def _radius_for_view(view_radius: float) -> float:
    # Symbol sizes are deliberately detached from physical radii, but remain
    # modest so that the Sun cannot cover the inner planets.
    return min(0.11, max(0.025, view_radius * 0.003))


def trajectory_figure(
    trajectories: Iterable[object],
    *,
    focus_mode: str = "inner",
    target_designation: str | None = None,
    animate: bool = True,
    camera_mode: str = "oblique",
) -> go.Figure:
    """Render integrated body tracks, orbital guides, shaded bodies and timeline.

    ``focus_mode`` accepts ``inner``, ``full`` or ``target``. Coordinates remain
    in the heliocentric frame with AU units. Planet symbol radii are visual aids.
    """
    parsed = [track for item in trajectories if (track := _get_track(item)) is not None]
    fig = go.Figure()
    if not parsed:
        fig.update_layout(
            paper_bgcolor=_BACKGROUND, plot_bgcolor=_BACKGROUND,
            height=820, margin=dict(l=0, r=0, t=30, b=0),
            annotations=[dict(
                text="Generate a prediction to load real integrated trajectories",
                x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                font=dict(size=17, color="#b7c8df"),
            )],
        )
        return fig

    requested = str(target_designation or "").strip()
    target_flags = [_is_target(name, requested) for name, _, _, _ in parsed]
    if requested and not any(target_flags):
        names = ", ".join(name for name, _, _, _ in parsed)
        raise ValueError(
            f"The requested target {requested!r} is not present in the returned trajectories. "
            f"Received: {names}. Refusing to relabel another body as the asteroid."
        )
    if not requested:
        raise ValueError("A target designation is required to render the prediction scene.")

    sun_origin = np.zeros(3, dtype=float)
    sun_velocity = np.zeros(3, dtype=float)
    for name, _, xyz, velocity0 in parsed:
        if name.casefold() == "sun":
            sun_origin = xyz[0].copy()
            if velocity0 is not None:
                sun_velocity = velocity0.copy()
            break

    tracks: list[_Track] = []
    for (name, times, xyz, velocity0), is_target in zip(parsed, target_flags):
        relative = xyz - sun_origin
        relative_velocity0 = velocity0 - sun_velocity if velocity0 is not None else None
        base_color, radius_factor = _BODY_STYLE.get(name.casefold(), ("#a9bad0", 0.72))
        if is_target:
            base_color, radius_factor = _TARGET_COLOR, 0.72
        tracks.append(_Track(name, times, relative, relative_velocity0, is_target, base_color, radius_factor))

    target_track = next(track for track in tracks if track.target)
    start_epoch = float(target_track.times[0])
    end_epoch = float(target_track.times[-1])
    span_days = max(0.0, end_epoch - start_epoch)
    mode = str(focus_mode or "inner").casefold()

    if mode == "full":
        center = np.zeros(3, dtype=float)
        radius = max(33.0, max(float(np.max(np.linalg.norm(t.xyz, axis=1))) for t in tracks) * 1.08)
        focus_label = "Solar System · full view"
    elif mode == "target":
        center = target_track.xyz[0].copy()
        # A true target close-up scales to the asteroid's own integrated segment,
        # rather than including distant planets that would defeat the zoom.
        local_extent = float(np.max(np.linalg.norm(target_track.xyz - center, axis=1)))
        radius = max(0.18, local_extent * 2.6 + 0.06)
        focus_label = f"Target close-up · {target_track.name}"
    else:
        center = np.zeros(3, dtype=float)
        target_extent = float(np.max(np.linalg.norm(target_track.xyz, axis=1)))
        radius = max(2.15, target_extent * 1.16 + 0.30)
        focus_label = "Inner Solar System"

    z_radius = max(0.55, radius * (0.34 if mode != "full" else 0.30))
    base_symbol_radius = _radius_for_view(radius)
    fig.add_trace(_star_field(radius * 1.05, z_radius * 1.05))

    # A quiet, layered halo and a shaded spherical Sun anchor the scene.
    sun_track = next((t for t in tracks if t.name.casefold() == "sun"), None)
    if sun_track is not None:
        sun_point = sun_track.xyz[0] - center
        fig.add_trace(go.Scatter3d(
            x=[sun_point[0]], y=[sun_point[1]], z=[sun_point[2]], mode="markers",
            marker=dict(size=28, color="rgba(255,174,56,0.12)", line=dict(width=0)),
            hoverinfo="skip", showlegend=False, name="Solar halo",
        ))
        sx, sy, sz = _sphere_xyz(sun_point, base_symbol_radius * sun_track.radius_factor)
        fig.add_trace(go.Mesh3d(
            x=sx, y=sy, z=sz, i=_FACE_I, j=_FACE_J, k=_FACE_K,
            color="#ffc34f", opacity=1, flatshading=False,
            lighting=dict(ambient=0.38, diffuse=0.88, specular=0.55, roughness=0.36, fresnel=0.16),
            lightposition=dict(x=-float(center[0]), y=-float(center[1]), z=-float(center[2])),
            name="Sun", showlegend=True,
            hovertemplate="Sun · heliocentric origin<extra></extra>",
        ))

    body_tracks = [t for t in tracks if t.name.casefold() != "sun"]
    moving_tracks: list[_Track] = []
    body_mesh_indices: list[int] = []
    body_radii: list[float] = []
    text_trace_index: int | None = None

    # Full osculating curves are contextual two-body guides; the highlighted
    # asteroid path and short solid planetary segments are the N-body samples.
    for track in body_tracks:
        coords = track.xyz - center
        guide = _osculating_orbit(track.xyz[0], track.velocity0)
        if guide is not None:
            guide = guide - center
            guide_rgba = track.color
            fig.add_trace(go.Scatter3d(
                x=guide[:, 0], y=guide[:, 1], z=guide[:, 2],
                mode="lines",
                line=dict(color=guide_rgba, width=2.0 if track.target else 1.25, dash="dot"),
                opacity=0.58 if track.target else 0.30,
                name=f"{track.name} · orbit guide",
                showlegend=not track.target,
                hovertemplate=f"{track.name} · two-body osculating guide<extra></extra>",
            ))

        if track.target:
            fig.add_trace(go.Scatter3d(
                x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
                mode="lines", line=dict(color="rgba(255,190,75,0.20)", width=13),
                hoverinfo="skip", showlegend=False, name="Target path glow",
            ))
            fig.add_trace(go.Scatter3d(
                x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
                mode="lines", line=dict(color=_TARGET_COLOR, width=6),
                name=f"{track.name} · numerical prediction", showlegend=True,
                hovertemplate=(
                    f"{track.name} · actual N-body prediction"
                    "<br>X %{x:.5f} AU<br>Y %{y:.5f} AU<br>Z %{z:.5f} AU<extra></extra>"
                ),
            ))
        else:
            fig.add_trace(go.Scatter3d(
                x=coords[:, 0], y=coords[:, 1], z=coords[:, 2], mode="lines",
                line=dict(color=track.color, width=2.2), opacity=0.70,
                showlegend=False, name=f"{track.name} · integrated samples",
                hovertemplate=(
                    f"{track.name} · actual integrated samples"
                    "<br>X %{x:.5f} AU<br>Y %{y:.5f} AU<br>Z %{z:.5f} AU<extra></extra>"
                ),
            ))

        radius_au = base_symbol_radius * track.radius_factor
        body_radii.append(radius_au)
        initial = track.xyz[_closest_index(track.times, start_epoch)] - center
        mx, my, mz = _sphere_xyz(initial, radius_au)
        body_mesh_indices.append(len(fig.data))
        fig.add_trace(go.Mesh3d(
            x=mx, y=my, z=mz, i=_FACE_I, j=_FACE_J, k=_FACE_K,
            color=track.color, opacity=1, flatshading=False,
            lighting=dict(ambient=0.30, diffuse=0.90, specular=0.52, roughness=0.42, fresnel=0.12),
            lightposition=dict(x=-float(center[0]), y=-float(center[1]), z=-float(center[2])),
            name=f"{track.name} · body symbol", showlegend=False,
            hovertemplate=f"{track.name}<extra></extra>",
        ))
        moving_tracks.append(track)

    if moving_tracks:
        first_positions = [t.xyz[_closest_index(t.times, start_epoch)] - center for t in moving_tracks]
        text_trace_index = len(fig.data)
        fig.add_trace(go.Scatter3d(
            x=[p[0] for p in first_positions],
            y=[p[1] for p in first_positions],
            z=[p[2] for p in first_positions],
            mode="text",
            text=[t.name for t in moving_tracks],
            textposition="top center",
            textfont=dict(size=9, color="#d9e3f2", family="Arial"),
            showlegend=False, hoverinfo="skip", name="Body labels",
        ))

    # The frames move the shaded body meshes along the exact integrated samples.
    if animate and len(target_track.times) > 1 and moving_tracks:
        frame_indices = np.unique(
            np.linspace(0, len(target_track.times) - 1, min(48, len(target_track.times))).round().astype(int)
        )
        frames = []
        slider_steps = []
        for frame_no, sample_index in enumerate(frame_indices):
            epoch = float(target_track.times[sample_index])
            elapsed = epoch - start_epoch
            frame_data = []
            frame_trace_indices = []
            label_positions = []
            for track, radius_au, trace_index in zip(moving_tracks, body_radii, body_mesh_indices):
                idx = _closest_index(track.times, epoch)
                point = track.xyz[idx] - center
                mx, my, mz = _sphere_xyz(point, radius_au)
                frame_data.append(go.Mesh3d(x=mx, y=my, z=mz))
                frame_trace_indices.append(trace_index)
                label_positions.append(point)
            if text_trace_index is not None:
                frame_data.append(go.Scatter3d(
                    x=[p[0] for p in label_positions],
                    y=[p[1] for p in label_positions],
                    z=[p[2] for p in label_positions],
                ))
                frame_trace_indices.append(text_trace_index)
            frames.append(go.Frame(
                name=str(frame_no), data=frame_data, traces=frame_trace_indices,
                layout=go.Layout(),
            ))
            slider_steps.append(dict(
                label=f"{elapsed:.1f} d", method="animate",
                args=[[str(frame_no)], {
                    "mode": "immediate",
                    "frame": {"duration": 0, "redraw": True},
                    "transition": {"duration": 0},
                }],
            ))
        fig.frames = frames
        fig.update_layout(
            sliders=[dict(
                active=0, steps=slider_steps, x=0.055, y=0.015, len=0.89,
                currentvalue=dict(prefix="DAY  +", suffix=" d", font=dict(color="#e6edf8", size=12)),
                tickcolor="rgba(155,178,210,0.55)",
                font=dict(color="#9aabc2", size=9),
                bgcolor="rgba(12,20,34,0.84)",
                bordercolor="rgba(115,145,185,0.16)",
                borderwidth=1,
                lenmode="fraction",
            )],
            updatemenus=[dict(
                type="buttons", direction="left", x=0.055, y=0.09,
                bgcolor="rgba(12,20,34,0.84)",
                bordercolor="rgba(115,145,185,0.18)", borderwidth=1,
                font=dict(color="#e6edf8", size=11),
                buttons=[
                    dict(label="▶  Play", method="animate", args=[None, {
                        "fromcurrent": True,
                        "frame": {"duration": 95, "redraw": True},
                        "transition": {"duration": 0},
                    }]),
                    dict(label="Ⅱ  Pause", method="animate", args=[[None], {
                        "mode": "immediate",
                        "frame": {"duration": 0, "redraw": False},
                        "transition": {"duration": 0},
                    }]),
                ],
            )],
        )

    # Remove the graph-paper cage. Hover reports exact AU coordinates when needed.
    hidden_axis = dict(
        visible=False, showbackground=False, showgrid=False,
        zeroline=False, showline=False, showticklabels=False,
        ticks="", title="", backgroundcolor=_BACKGROUND,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=_BACKGROUND,
        plot_bgcolor=_BACKGROUND,
        height=850,
        autosize=True,
        margin=dict(l=0, r=0, t=54, b=92),
        title=dict(
            text=(
                f"<b>{focus_label}</b>"
                f"<br><sup>HELIOCENTRIC ECLIPTIC J2000&nbsp; · &nbsp;{span_days:.1f}-DAY NUMERICAL INTEGRATION</sup>"
            ),
            x=0.035, y=0.985, xanchor="left", yanchor="top",
            font=dict(size=19, color="#f0f5ff", family="Arial"),
        ),
        legend=dict(
            orientation="h", x=0.5, y=0.925, xanchor="center", yanchor="top",
            bgcolor="rgba(8,14,25,0.28)",
            borderwidth=0,
            font=dict(color="#bccbe0", size=9),
            itemsizing="constant",
            tracegroupgap=8,
        ),
        scene=dict(
            domain=dict(x=[0, 1], y=[0, 0.86]),
            bgcolor=_BACKGROUND,
            xaxis={**hidden_axis, "range": [-radius, radius]},
            yaxis={**hidden_axis, "range": [-radius, radius]},
            zaxis={**hidden_axis, "range": [-z_radius, z_radius]},
            aspectmode="manual",
            aspectratio={"x": 1.0, "y": 1.0, "z": 0.38 if mode != "full" else 0.30},
            camera=_camera(camera_mode),
            dragmode="orbit",
        ),
        uirevision=f"solar-radar-v2-{mode}-{camera_mode}-{requested.casefold()}",
        hoverlabel=dict(bgcolor="#101a2b", bordercolor="#536987", font=dict(color="#f0f5ff", size=11)),
        annotations=[dict(
            text="GOLD = ACTUAL ASTEROID INTEGRATION  ·  DOTTED = TWO-BODY ORBIT GUIDES  ·  BODY SYMBOLS ENLARGED",
            x=0.5, y=0.885, xref="paper", yref="paper", yanchor="top",
            showarrow=False, font=dict(size=9, color="#8296b2"),
        )],
    )
    return fig
