"""Regression tests for the Solar Radar 3D Explorer's scene framing."""

import numpy as np
import pytest

from solar_radar.models import Trajectory
from solar_radar.visualization import trajectory_figure

FRAME = "Solar System Barycentric, ecliptic J2000"
TIMES = np.array([2450000.5, 2450001.5, 2450002.5])


def trajectory(name, positions, velocities):
    return Trajectory(
        designation=name,
        times_jd_tdb=TIMES.copy(),
        positions_au=np.asarray(positions, dtype=float),
        velocities_au_per_day=np.asarray(velocities, dtype=float),
        frame=FRAME,
    )


def test_solar_view_translates_barycentric_tracks_to_sun_start():
    sun = trajectory(
        "Sun",
        [[10.0, 2.0, 0.0], [10.001, 2.0, 0.0], [10.002, 2.0, 0.0]],
        [[0.001, 0.0, 0.0]] * 3,
    )
    earth = trajectory(
        "Earth",
        [[11.0, 2.0, 0.0], [10.99, 2.1, 0.0], [10.97, 2.2, 0.0]],
        [[0.0, 0.017, 0.0]] * 3,
    )
    target = trajectory(
        "99942",
        [[10.8, 2.1, 0.0], [10.79, 2.12, 0.0], [10.77, 2.14, 0.0]],
        [[0.0, 0.024, 0.0]] * 3,
    )

    fig = trajectory_figure([sun, earth, target], target_designation="99942", animate=False)
    sun_track = next(t for t in fig.data if (t.name or "").startswith("Sun") and t.mode == "lines")
    target_track = next(t for t in fig.data if "N-body prediction" in (t.name or ""))

    assert list(sun_track.x) == pytest.approx([0.0, 0.001, 0.002])
    assert list(target_track.x) == pytest.approx([0.8, 0.79, 0.77])
    assert list(target_track.y) == pytest.approx([0.1, 0.12, 0.14])


def test_scene_uses_a_clear_top_down_orthographic_camera_and_no_grid_cage():
    sun = trajectory("Sun", [[0, 0, 0]] * 3, [[0, 0, 0]] * 3)
    earth = trajectory("Earth", [[1, 0, 0], [0.99, 0.1, 0], [0.96, 0.2, 0]], [[0, 0.017, 0]] * 3)
    target = trajectory("99942", [[0.8, 0.1, 0], [0.79, 0.12, 0], [0.77, 0.14, 0]], [[-0.002, 0.02, 0]] * 3)

    fig = trajectory_figure([sun, earth, target], target_designation="99942", animate=False)

    assert fig.layout.scene.camera.projection.type == "orthographic"
    assert fig.layout.scene.camera.eye.z > 2.0
    assert fig.layout.scene.aspectratio.z <= 0.15
    assert fig.layout.scene.xaxis.visible is False
    assert fig.layout.scene.yaxis.visible is False
    assert fig.layout.scene.zaxis.visible is False


def test_inner_focus_is_not_scaled_to_neptune_but_full_focus_is():
    sun = trajectory("Sun", [[0, 0, 0]] * 3, [[0, 0, 0]] * 3)
    earth = trajectory("Earth", [[1, 0, 0], [0.99, 0.1, 0], [0.96, 0.2, 0]], [[0, 0.017, 0]] * 3)
    neptune = trajectory("Neptune", [[30, 0, 0], [29.99, 0.1, 0], [29.96, 0.2, 0]], [[0, 0.001, 0]] * 3)
    target = trajectory("99942", [[0.8, 0.1, 0], [0.79, 0.12, 0], [0.77, 0.14, 0]], [[-0.002, 0.02, 0]] * 3)

    inner = trajectory_figure([sun, earth, neptune, target], focus_mode="inner", animate=False)
    full = trajectory_figure([sun, earth, neptune, target], focus_mode="full", animate=False)

    inner_radius = max(abs(value) for value in inner.layout.scene.xaxis.range)
    full_radius = max(abs(value) for value in full.layout.scene.xaxis.range)
    assert inner_radius < 3.0
    assert full_radius > 20.0
    assert not any("Neptune" in (trace.name or "") for trace in inner.data)
    assert any("Neptune" in (trace.name or "") for trace in full.data)


def test_actual_target_track_is_short_integration_and_orbit_guide_is_separate():
    sun = trajectory("Sun", [[0, 0, 0]] * 3, [[0, 0, 0]] * 3)
    target = trajectory(
        "99942",
        [[0.8, 0, 0], [0.799, 0.02, 0], [0.796, 0.04, 0]],
        [[0.0, 0.024, 0.0]] * 3,
    )

    fig = trajectory_figure([sun, target], target_designation="99942", animate=False)
    guide = next(trace for trace in fig.data if "osculating orbit" in (trace.name or ""))
    integrated = next(trace for trace in fig.data if "N-body prediction" in (trace.name or ""))

    assert len(guide.x) == 360
    assert len(integrated.x) == len(TIMES)
    assert guide.line.dash == "dot"
    assert integrated.line.width > guide.line.width
