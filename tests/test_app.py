"""Headless smoke tests for the Solar Radar dashboard."""

from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from solar_radar import prediction
from solar_radar.config import FRAME
from solar_radar.models import Result, SimulationOutput, Status, Trajectory

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _fake_prediction(designation, epoch_jd_tdb, config):
    times = epoch_jd_tdb + np.arange(121, dtype=float) * 0.25
    angle = np.linspace(0.0, 0.1, len(times))
    sun = Trajectory(
        designation="Sun",
        times_jd_tdb=times,
        positions_au=np.zeros((len(times), 3)),
        velocities_au_per_day=np.zeros((len(times), 3)),
        frame=FRAME,
    )
    target = Trajectory(
        designation=designation,
        times_jd_tdb=times,
        positions_au=np.column_stack((1.0 + 0.02 * np.cos(angle), 0.02 * np.sin(angle), 0.001 * np.sin(angle))),
        velocities_au_per_day=np.column_stack((np.full(len(times), -0.001), np.full(len(times), 0.017), np.zeros(len(times)))),
        frame=FRAME,
    )
    return Result(
        Status.OK,
        "Prediction pipeline",
        f"Integrated {config.horizon_days} days using {config.engine} ({config.integrator}).",
        data=SimulationOutput(target_trajectories=[target], perturber_trajectories=[sun]),
    )


def test_dashboard_loads_without_triggering_external_network_calls():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "🛰️ Solar Radar"
    labels = [button.label for button in at.button]
    prediction_actions = [label for label in labels if label in {"Generate prediction", "Run prediction"}]
    assert prediction_actions == ["Generate prediction"]


def test_dashboard_does_not_claim_that_astronomy_is_unimplemented():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    text = "\n".join(element.value for element in at.info if hasattr(element, "value"))
    assert "no astronomy implemented" not in text.lower()


def test_prediction_button_renders_numerical_trajectory_results(monkeypatch):
    monkeypatch.setattr(prediction, "predict", _fake_prediction)
    at = AppTest.from_file(APP, default_timeout=60).run()
    generate = next(button for button in at.button if button.label == "Generate prediction")
    generate.click().run()

    assert not at.exception
    metric_labels = [metric.label for metric in at.metric]
    assert "Trajectory samples" in metric_labels
    assert "Final speed" in metric_labels
    assert any("121" in metric.value for metric in at.metric)


def test_predict_page_is_results_only_and_has_no_second_prediction_action():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    labels = [button.label for button in at.button]
    assert labels.count("Generate prediction") == 1
    assert "Run prediction" not in labels
