from types import SimpleNamespace

import numpy as np
import pytest

from solar_radar.orbit_scene import trajectory_figure


def make_track(name, radius, phase=0.0, samples=9):
    times = np.linspace(2460000.5, 2460000.5 + 30.0, samples)
    angle = np.linspace(phase, phase + 0.08, samples)
    xyz = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), np.zeros(samples)))
    speed = np.sqrt(0.0002959122082855911 / radius)
    velocity = np.column_stack((-speed * np.sin(angle), speed * np.cos(angle), np.zeros(samples)))
    return SimpleNamespace(
        designation=name,
        times_jd_tdb=times,
        positions_au=xyz,
        velocities_au_per_day=velocity,
    )


def test_scene_uses_requested_target_and_has_shaded_planet_meshes():
    tracks = [
        make_track("Sun", 0.01),
        make_track("Earth", 1.0),
        make_track("Mars", 1.52, 0.5),
        make_track("2024 YR4", 2.8, 1.0),
    ]
    fig = trajectory_figure(tracks, target_designation="2024 YR4", animate=True)

    names = [trace.name for trace in fig.data]
    assert any("2024 YR4 · numerical prediction" == name for name in names)
    assert sum(trace.type == "mesh3d" for trace in fig.data) >= 4
    assert len(fig.frames) > 0
    assert fig.layout.scene.xaxis.visible is False
    assert fig.layout.legend.orientation == "h"


def test_scene_refuses_to_relabel_an_unmatched_body_as_the_target():
    with pytest.raises(ValueError, match="not present in the returned trajectories"):
        trajectory_figure(
            [make_track("Sun", 0.01), make_track("99942", 0.9)],
            target_designation="2024 YR4",
        )


def test_scene_expands_inner_view_to_keep_distant_target_visible():
    tracks = [make_track("Sun", 0.01), make_track("Earth", 1.0), make_track("2024 YR4", 4.0)]
    fig = trajectory_figure(tracks, target_designation="2024 YR4", animate=False)
    assert max(fig.layout.scene.xaxis.range) >= 4.9


def test_scene_camera_modes_change_camera():
    tracks = [make_track("Sun", 0.01), make_track("Earth", 1.0), make_track("2024 YR4", 2.0)]
    top = trajectory_figure(tracks, target_designation="2024 YR4", animate=False, camera_mode="top-down")
    side = trajectory_figure(tracks, target_designation="2024 YR4", animate=False, camera_mode="side")
    assert top.layout.scene.camera.eye.z > 2.0
    assert side.layout.scene.camera.eye.x > 2.0


def test_empty_scene_is_honest():
    fig = trajectory_figure([], target_designation="2024 YR4", animate=False)
    assert any("Generate a prediction" in str(a.text) for a in fig.layout.annotations)



def test_target_focus_is_a_real_close_up_of_the_target_segment():
    tracks = [make_track("Sun", 0.01), make_track("Earth", 1.0), make_track("2024 YR4", 2.8, 1.0)]
    fig = trajectory_figure(tracks, target_designation="2024 YR4", focus_mode="target", animate=False)
    assert max(fig.layout.scene.xaxis.range) < 0.7
