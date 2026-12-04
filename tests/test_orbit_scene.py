from types import SimpleNamespace

import numpy as np

from solar_radar.orbit_scene import trajectory_figure


def track(name, xyz):
    xyz = np.asarray(xyz, dtype=float)
    phase = np.linspace(0.0, 0.08, len(xyz))
    velocities = np.zeros_like(xyz) if name.casefold() == "sun" else np.column_stack((-0.0172 * np.sin(phase), 0.0172 * np.cos(phase), np.zeros(len(xyz))))
    return SimpleNamespace(
        designation=name,
        times_jd_tdb=np.linspace(2460000.5, 2460010.5, len(xyz)),
        positions_au=xyz,
        velocities_au_per_day=velocities,
    )


def test_scene_uses_real_integrated_paths_and_highlights_target():
    sun = track("Sun", [[0, 0, 0], [0, 0, 0], [0, 0, 0]])
    earth = track("Earth", [[1, 0, 0], [0.99, 0.14, 0], [0.96, 0.28, 0]])
    asteroid = track("2024 YR4", [[1.1, 0.1, 0.02], [1.12, 0.13, 0.02], [1.14, 0.16, 0.03]])
    fig = trajectory_figure([sun, earth, asteroid], target_designation="2024 YR4")
    names = [trace.name or "" for trace in fig.data]
    assert any("2024 YR4" in name and "predicted track" in name for name in names)
    assert any("Earth · integrated orbit" in name for name in names)
    assert any("Earth · osculating guide" in name for name in names)
    assert len(fig.frames) > 0
    assert fig.layout.paper_bgcolor == "#050914"


def test_scene_camera_and_focus_modes_are_supported():
    sun = track("Sun", [[0, 0, 0], [0, 0, 0]])
    earth = track("Earth", [[1, 0, 0], [0.99, 0.1, 0]])
    asteroid = track("Apophis", [[0.9, 0.2, 0.01], [0.91, 0.22, 0.01]])
    fig = trajectory_figure(
        [sun, earth, asteroid], target_designation="Apophis",
        focus_mode="target", camera_mode="top-down",
    )
    assert fig.layout.scene.camera.eye.z > 2
    assert fig.layout.scene.xaxis.range[1] < 4


def test_empty_scene_has_an_honest_empty_state():
    fig = trajectory_figure([])
    assert len(fig.data) == 0
    assert any("Run a prediction" in item.text for item in fig.layout.annotations)
