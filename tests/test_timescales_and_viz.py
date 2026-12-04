from datetime import datetime, timezone

import numpy as np
import pytest

from solar_radar.models import Trajectory
from solar_radar.timescales import utc_to_jd_tdb
from solar_radar.visualization import trajectory_figure


def make_trajectory(name, positions, *, times=None):
    positions = np.asarray(positions, dtype=float)
    if times is None:
        times = np.arange(len(positions), dtype=float) + 2450000.5
    return Trajectory(
        designation=name,
        times_jd_tdb=np.asarray(times, dtype=float),
        positions_au=positions,
        velocities_au_per_day=np.zeros_like(positions),
        frame="Solar System Barycentric, ecliptic J2000",
    )


def test_j2000_epoch():
    jd = utc_to_jd_tdb(datetime(2000, 1, 1, 11, 58, 55, 816000, tzinfo=timezone.utc))
    assert jd == pytest.approx(2451545.0, abs=1e-7)


def test_naive_datetime_rejected():
    with pytest.raises(ValueError):
        utc_to_jd_tdb(datetime(2000, 1, 1))


def test_empty_figure_has_no_traces():
    assert len(trajectory_figure([]).data) == 0


def test_figure_plots_exactly_the_target_samples_it_is_given():
    target = make_trajectory("99942", [[1, 0, 0], [1.01, 0.02, 0.001], [1.02, 0.04, 0.002]])
    fig = trajectory_figure([target], animate=False)
    target_line = next(trace for trace in fig.data if "predicted track" in (trace.name or ""))
    assert list(target_line.x) == pytest.approx([1.0, 1.01, 1.02])
    assert list(target_line.y) == pytest.approx([0.0, 0.02, 0.04])
    assert fig.layout.scene.aspectmode == "manual"


def test_figure_adds_start_end_markers_and_timeline_frames():
    target = make_trajectory("99942", [[1, 0, 0], [1.01, 0.02, 0.001], [1.02, 0.04, 0.002]])
    fig = trajectory_figure([target], animate=True)
    names = {trace.name for trace in fig.data}
    assert "Prediction start" in names
    assert "Predicted end" in names
    assert len(fig.frames) == 3
    assert fig.layout.sliders


def test_inner_focus_hides_outer_planets_but_keeps_target():
    target = make_trajectory("99942", [[1, 0, 0], [1.01, 0.01, 0]])
    earth = make_trajectory("Earth", [[1, 0, 0], [0.99, 0.1, 0]])
    neptune = make_trajectory("Neptune", [[30, 0, 0], [29.99, 0.1, 0]])
    inner = trajectory_figure([earth, neptune, target], focus_mode="inner", animate=False)
    full = trajectory_figure([earth, neptune, target], focus_mode="full", animate=False)
    inner_names = {trace.name for trace in inner.data}
    full_names = {trace.name for trace in full.data}
    assert "Neptune" not in inner_names
    assert "Neptune" in full_names
    assert any("99942" in name for name in inner_names)


def test_target_centered_scene_translates_target_start_to_origin():
    target = make_trajectory("99942", [[1.0, 2.0, 0.1], [1.1, 2.1, 0.2]])
    fig = trajectory_figure([target], focus_mode="target", animate=False)
    target_line = next(trace for trace in fig.data if "predicted track" in (trace.name or ""))
    assert list(target_line.x)[0] == pytest.approx(0.0)
    assert list(target_line.y)[0] == pytest.approx(0.0)
    assert list(target_line.z)[0] == pytest.approx(0.0)
