"""High-contrast interactive 3D view of the actual integrated Solar Radar tracks.

This module is presentation-only: it does not calculate or alter any orbit.
All curves and moving markers come from the supplied SimulationOutput trajectories.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import plotly.graph_objects as go


_BODY_STYLE = {
    "sun": ("#ffd166", 17),
    "mercury": ("#a6a6a6", 5),
    "venus": ("#e7bd83", 7),
    "earth": ("#4da3ff", 8),
    "moon": ("#c8d0d8", 3),
    "mars": ("#ef805d", 6),
    "jupiter": ("#d7ad86", 12),
    "saturn": ("#e6d3a8", 10),
    "uranus": ("#8bdde4", 9),
    "neptune": ("#638bff", 9),
    "pluto": ("#b8a5d6", 4),
}
_TARGET_COLOR = "#ffca65"
_BACKGROUND = "#050914"
_MU_SUN_AU3_DAY2 = 0.0002959122082855911
_GRID = "rgba(132, 160, 198, 0.18)"


@dataclass(frozen=True)
class _Track:
    name: str
    times: np.ndarray
    xyz: np.ndarray
    velocity0: np.ndarray | None
    target: bool
    color: str
    marker_size: int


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
        candidate_velocities = np.asarray(getattr(item, "velocities_au_per_day"), dtype=float)
        if candidate_velocities.ndim == 2 and candidate_velocities.shape == xyz.shape:
            velocities = candidate_velocities
    except (TypeError, ValueError, AttributeError):
        pass
    finite = np.isfinite(times) & np.all(np.isfinite(xyz), axis=1)
    if velocities is not None:
        finite &= np.all(np.isfinite(velocities), axis=1)
    if not np.any(finite):
        return None
    velocity0 = velocities[np.flatnonzero(finite)[0]].copy() if velocities is not None else None
    times, xyz = times[finite], xyz[finite]
    return name, times, xyz, velocity0


def _is_target(name: str, designation: str | None) -> bool:
    if not designation:
        return False
    candidate = name.casefold().strip()
    requested = designation.casefold().strip()
    return candidate == requested or candidate.startswith(requested + " ") or requested in candidate


def _closest_index(times: np.ndarray, epoch: float) -> int:
    if len(times) == 1:
        return 0
    return int(np.argmin(np.abs(times - epoch)))


def _camera(camera_mode: str) -> dict:
    mode = str(camera_mode or "oblique").casefold().replace("_", "-")
    if mode == "side-view":
        mode = "side"
    eyes = {
        "oblique": (1.55, 1.55, 1.05),
        "top-down": (0.03, 0.03, 2.65),
        "edge-on": (0.03, 2.65, 0.12),
        "side": (2.65, 0.03, 0.12),
    }
    return {
        "eye": dict(zip(("x", "y", "z"), eyes.get(mode, eyes["oblique"]))),
        "up": {"x": 0, "y": 0, "z": 1},
        "projection": {"type": "perspective"},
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
    if eccentricity < 1e-8:
        peri_hat = r / r_norm
    else:
        peri_hat = e_vec / eccentricity
    transverse_hat = np.cross(h_hat, peri_hat)
    transverse_norm = float(np.linalg.norm(transverse_hat))
    if transverse_norm <= 0:
        return None
    transverse_hat /= transverse_norm
    if eccentricity < 1.0:
        theta = np.linspace(-np.pi, np.pi, 361)
    else:
        theta_limit = float(np.arccos(-1.0 / eccentricity))
        theta = np.linspace(-theta_limit + 1e-4, theta_limit - 1e-4, 361)
    denominator = 1.0 + eccentricity * np.cos(theta)
    valid = denominator > 1e-8
    if not np.any(valid):
        return None
    radius = p / denominator[valid]
    return (
        radius[:, None]
        * (np.cos(theta[valid])[:, None] * peri_hat + np.sin(theta[valid])[:, None] * transverse_hat)
    )


def _with_alpha(hex_color: str, alpha: float) -> str:
    value = hex_color.lstrip("#")
    if len(value) != 6:
        return f"rgba(160,180,210,{alpha})"
    red, green, blue = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({red},{green},{blue},{alpha})"


def trajectory_figure(
    trajectories: Iterable[object],
    *,
    focus_mode: str = "inner",
    target_designation: str | None = None,
    animate: bool = True,
    camera_mode: str = "oblique",
) -> go.Figure:
    """Render integrated trajectories with a scrubber and play/pause controls.

    ``focus_mode`` accepts ``inner``, ``full`` or ``target``.  Marker sizes are
    deliberately enlarged for legibility; coordinates and orbit paths stay in AU.
    """
    parsed: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]] = []
    for item in trajectories:
        track = _get_track(item)
        if track is not None:
            parsed.append(track)

    fig = go.Figure()
    if not parsed:
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor=_BACKGROUND,
            plot_bgcolor=_BACKGROUND,
            height=760,
            margin=dict(l=0, r=0, t=48, b=0),
            annotations=[dict(
                text="Run a prediction to load real integrated trajectories",
                x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                font=dict(size=17, color="#a8b7cc"),
            )],
        )
        return fig

    requested = str(target_designation or "").strip()
    target_flags = [_is_target(name, requested) for name, _, _, _ in parsed]
    if not any(target_flags):
        # App passes perturber tracks followed by target tracks. If a name alias
        # does not match, the final trajectory is the safest target candidate.
        target_flags[-1] = True

    sun_origin = np.zeros(3, dtype=float)
    sun_velocity = np.zeros(3, dtype=float)
    for (name, _, xyz, velocity0) in parsed:
        if name.casefold() == "sun":
            sun_origin = xyz[0].copy()
            if velocity0 is not None:
                sun_velocity = velocity0.copy()
            break

    tracks: list[_Track] = []
    for (name, times, xyz, velocity0), is_target in zip(parsed, target_flags):
        relative = xyz - sun_origin
        relative_velocity0 = velocity0 - sun_velocity if velocity0 is not None else None
        style = _BODY_STYLE.get(name.casefold(), ("#9caec7", 6))
        color, size = style
        if is_target:
            color, size = _TARGET_COLOR, 8
        tracks.append(_Track(name, times, relative, relative_velocity0, is_target, color, size))

    target_track = next(track for track in tracks if track.target)
    reference_times = target_track.times
    start_epoch = float(reference_times[0])
    end_epoch = float(reference_times[-1])
    span_days = max(0.0, end_epoch - start_epoch)

    mode = str(focus_mode or "inner").casefold()
    if mode == "full":
        center = np.zeros(3, dtype=float)
        radius = 32.5
        z_radius = 10.0
        focus_label = "Full Solar System"
    elif mode == "target":
        center = target_track.xyz[0].copy()
        relative_target = target_track.xyz - center
        extent = float(np.max(np.linalg.norm(relative_target, axis=1))) if len(relative_target) else 0.0
        radius = min(3.0, max(0.18, extent * 2.2))
        z_radius = max(0.10, min(radius, radius * 0.42))
        focus_label = f"Target-centred · {target_track.name}"
    else:
        center = np.zeros(3, dtype=float)
        radius = 2.25
        z_radius = 0.85
        focus_label = "Inner Solar System"

    # A small deterministic star field is decorative only. It is not astronomy data.
    rng = np.random.default_rng(20261204)
    stars_n = 150
    star_x = rng.uniform(-radius * 1.8, radius * 1.8, stars_n)
    star_y = rng.uniform(-radius * 1.8, radius * 1.8, stars_n)
    star_z = rng.uniform(-z_radius * 2.2, z_radius * 2.2, stars_n)
    fig.add_trace(go.Scatter3d(
        x=star_x, y=star_y, z=star_z, mode="markers",
        marker=dict(size=1.5, color="rgba(180,205,235,0.34)"),
        hoverinfo="skip", showlegend=False, name="Background stars",
    ))

    # The Sun stays at the heliocentric origin. Soft layers provide depth without
    # pretending that the symbol size represents the physical solar radius.
    if any(track.name.casefold() == "sun" for track in tracks):
        fig.add_trace(go.Scatter3d(
            x=[-center[0]], y=[-center[1]], z=[-center[2]], mode="markers",
            marker=dict(size=38, color="rgba(255,190,75,0.10)", line=dict(width=0)),
            hoverinfo="skip", showlegend=False, name="Sun glow",
        ))
        fig.add_trace(go.Scatter3d(
            x=[-center[0]], y=[-center[1]], z=[-center[2]], mode="markers+text",
            marker=dict(size=18, color="#ffd166", line=dict(color="#fff0b0", width=1.2)),
            text=["SUN"], textposition="top center",
            textfont=dict(size=11, color="#ffe7a3"),
            hovertemplate="Sun<br>Heliocentric origin<extra></extra>",
            showlegend=True, name="Sun",
        ))

    marker_trace_indices: list[int] = []
    moving_tracks: list[_Track] = []

    for track in tracks:
        if track.name.casefold() == "sun":
            continue
        coords = track.xyz - center
        if track.target:
            # A subtle wider underlay makes the selected forecast easy to follow.
            fig.add_trace(go.Scatter3d(
                x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
                mode="lines", line=dict(color="rgba(255,190,75,0.20)", width=10),
                hoverinfo="skip", showlegend=False, name=f"{track.name} track glow",
            ))
            fig.add_trace(go.Scatter3d(
                x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
                mode="lines", line=dict(color=_TARGET_COLOR, width=5),
                name=f"{track.name} · predicted track", legendgroup="target",
                hovertemplate=(
                    f"{track.name} · integrated prediction"
                    "<br>X %{x:.5f} AU<br>Y %{y:.5f} AU<br>Z %{z:.5f} AU<extra></extra>"
                ),
            ))
        else:
            fig.add_trace(go.Scatter3d(
                x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
                mode="lines", line=dict(color=track.color, width=1.7),
                opacity=0.62, name=f"{track.name} · integrated orbit",
                legendgroup=track.name,
                hovertemplate=(
                    f"{track.name} · integrated path"
                    "<br>X %{x:.4f} AU<br>Y %{y:.4f} AU<br>Z %{z:.4f} AU<extra></extra>"
                ),
            ))

        guide = _osculating_orbit(track.xyz[0], track.velocity0)
        if guide is not None:
            guide = guide - center
            guide_color = _with_alpha(track.color, 0.28 if track.target else 0.20)
            fig.add_trace(go.Scatter3d(
                x=guide[:, 0], y=guide[:, 1], z=guide[:, 2],
                mode="lines",
                line=dict(color=guide_color, width=1.5, dash="dot"),
                name=f"{track.name} · osculating guide",
                legendgroup=f"{track.name}-guide",
                showlegend=False,
                hovertemplate=f"{track.name} · two-body osculating guide<extra></extra>",
            ))

        moving_tracks.append(track)
        idx = _closest_index(track.times, start_epoch)
        point = track.xyz[idx] - center
        marker_trace_indices.append(len(fig.data))
        label = f"{track.name}" + (" · TARGET" if track.target else "")
        fig.add_trace(go.Scatter3d(
            x=[point[0]], y=[point[1]], z=[point[2]],
            mode="markers+text", text=[label], textposition="top center",
            textfont=dict(size=10 if track.target else 9, color="#ffe7b0" if track.target else "#cfdaeb"),
            marker=dict(
                size=track.marker_size + (2 if track.target else 0),
                color=track.color,
                line=dict(color="#fff3d4" if track.target else "rgba(255,255,255,0.55)", width=1),
                opacity=1.0,
            ),
            name=f"{track.name} · current position",
            showlegend=False,
            hovertemplate=(
                f"{track.name}<br>Day %{{customdata[0]:.2f}}"
                "<br>X %{x:.5f} AU<br>Y %{y:.5f} AU<br>Z %{z:.5f} AU<extra></extra>"
            ),
            customdata=[[0.0]],
        ))

    # Frames move the body markers along the exact sampled integration; the full
    # path remains visible as context. Use at most 72 frames to keep the figure light.
    if animate and len(reference_times) > 1 and marker_trace_indices:
        frame_indices = np.unique(np.linspace(0, len(reference_times) - 1, min(72, len(reference_times))).round().astype(int))
        frames = []
        slider_steps = []
        for frame_no, sample_index in enumerate(frame_indices):
            epoch = float(reference_times[sample_index])
            elapsed = epoch - start_epoch
            frame_data = []
            for track in moving_tracks:
                idx = _closest_index(track.times, epoch)
                point = track.xyz[idx] - center
                frame_data.append(go.Scatter3d(
                    x=[point[0]], y=[point[1]], z=[point[2]],
                    customdata=[[elapsed]],
                ))
            frame_name = str(frame_no)
            frames.append(go.Frame(name=frame_name, data=frame_data, traces=marker_trace_indices))
            slider_steps.append(dict(
                label=f"{elapsed:.1f} d",
                method="animate",
                args=[[frame_name], {
                    "mode": "immediate",
                    "frame": {"duration": 0, "redraw": True},
                    "transition": {"duration": 0},
                }],
            ))
        fig.frames = frames
        fig.update_layout(
            sliders=[dict(
                active=0, steps=slider_steps, x=0.08, y=0.02, len=0.84,
                currentvalue=dict(prefix="SIMULATION DAY  +", suffix=" d", font=dict(color="#d5e0f0", size=11)),
                tickcolor="#8296b2", font=dict(color="#9eafc5", size=10),
                bgcolor="rgba(14,24,42,0.92)", bordercolor="rgba(115,145,185,0.25)",
            )],
            updatemenus=[dict(
                type="buttons", direction="left", x=0.08, y=0.105,
                bgcolor="rgba(14,24,42,0.90)", bordercolor="rgba(115,145,185,0.25)",
                font=dict(color="#dbe7f6", size=11),
                buttons=[
                    dict(label="▶ Play", method="animate", args=[None, {
                        "fromcurrent": True,
                        "frame": {"duration": 80, "redraw": True},
                        "transition": {"duration": 0},
                    }]),
                    dict(label="Ⅱ Pause", method="animate", args=[[None], {
                        "mode": "immediate", "frame": {"duration": 0, "redraw": False},
                        "transition": {"duration": 0},
                    }]),
                ],
            )],
        )

    bounds = [(-radius, radius), (-radius, radius), (-z_radius, z_radius)]
    axis_common = dict(
        showbackground=False,
        showgrid=True,
        gridcolor=_GRID,
        zeroline=True,
        zerolinecolor="rgba(145,170,205,0.26)",
        showline=False,
        ticks="",
        showticklabels=True,
        tickfont=dict(color="#8296b2", size=9),
        backgroundcolor=_BACKGROUND,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=_BACKGROUND,
        plot_bgcolor=_BACKGROUND,
        height=800,
        margin=dict(l=0, r=0, t=66, b=82),
        title=dict(
            text=(
                f"<b>{focus_label}</b>"
                f"<br><sup>HELIOCENTRIC ECLIPTIC J2000 · {span_days:.1f}-DAY INTEGRATION · DISTANCES IN AU</sup>"
            ),
            x=0.035, y=0.975, xanchor="left",
            font=dict(size=18, color="#edf4ff"),
        ),
        legend=dict(
            title=dict(text="INTEGRATED BODIES", font=dict(size=10, color="#9fb1c9")),
            bgcolor="rgba(7,14,27,0.78)",
            bordercolor="rgba(115,145,185,0.22)", borderwidth=1,
            font=dict(color="#c7d4e5", size=10),
            x=0.015, y=0.90,
        ),
        scene=dict(
            bgcolor=_BACKGROUND,
            xaxis={**axis_common, "range": bounds[0], "title": {"text": "X · AU", "font": {"color": "#9fb1c9", "size": 10}}},
            yaxis={**axis_common, "range": bounds[1], "title": {"text": "Y · AU", "font": {"color": "#9fb1c9", "size": 10}}},
            zaxis={**axis_common, "range": bounds[2], "title": {"text": "Z · AU", "font": {"color": "#9fb1c9", "size": 10}}},
            aspectmode="manual",
            aspectratio={"x": 1.0, "y": 1.0, "z": 0.46 if mode != "full" else 0.34},
            camera=_camera(camera_mode),
            dragmode="orbit",
        ),
        uirevision=f"solar-radar-{mode}-{camera_mode}",
        hoverlabel=dict(bgcolor="#101b2c", bordercolor="#516783", font=dict(color="#edf4ff", size=11)),
        annotations=[dict(
            text="Actual numerical trajectories · symbol sizes enlarged · decorative star field is not data",
            x=0.5, y=0.995, xref="paper", yref="paper", showarrow=False,
            font=dict(size=9, color="#7388a5"),
        )],
    )
    return fig
