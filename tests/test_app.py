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
    next(widget for widget in at.text_input if widget.key == "mission_control_target_v2").set_value("99942")
    at.run()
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


def test_mission_control_exposes_editable_perturbers_and_integrator_accuracy():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any(widget.label == "ASSIST reference-body tracks" for widget in at.multiselect)
    assert any(widget.label == "IAS15 accuracy · ε" for widget in at.number_input)
    markdown = "\n".join(item.value for item in at.markdown)
    assert "Selected inputs · live from Mission Control" in markdown


def test_prediction_uses_current_mission_control_widget_values(monkeypatch):
    captured = {}

    def capture_prediction(designation, epoch_jd_tdb, config):
        captured["designation"] = designation
        captured["epoch_jd_tdb"] = epoch_jd_tdb
        captured["config"] = config
        return _fake_prediction(designation, epoch_jd_tdb, config)

    monkeypatch.setattr(prediction, "predict", capture_prediction)
    at = AppTest.from_file(APP, default_timeout=60).run()

    next(widget for widget in at.text_input if widget.key == "mission_control_target_v2").set_value("2024 YR4")
    next(widget for widget in at.number_input if widget.label == "Forecast horizon · days").set_value(45.0)
    next(widget for widget in at.number_input if widget.label == "Output interval · days").set_value(0.5)
    next(widget for widget in at.multiselect if widget.label == "ASSIST reference-body tracks").set_value(["Sun", "Earth", "Jupiter"])
    next(widget for widget in at.number_input if widget.label == "IAS15 accuracy · ε").set_value(1e-10)
    next(widget for widget in at.selectbox if widget.label == "Prediction engine").set_value("rebound")
    at.run()

    next(button for button in at.button if button.label == "Generate prediction").click().run()

    assert not at.exception
    assert captured["designation"] == "2024 YR4"
    assert captured["config"].engine == "rebound"
    assert captured["config"].horizon_days == 45.0
    assert captured["config"].output_step_days == 0.5
    assert captured["config"].perturbers == ("Sun", "Earth", "Jupiter")
    assert captured["config"].ias15_epsilon == 1e-10



def test_new_session_does_not_silently_select_apophis():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    target = next(widget for widget in at.text_input if widget.key == "mission_control_target_v2")
    assert target.value == ""


def test_mission_control_label_changes_when_rebound_is_selected():
    at = AppTest.from_file(APP, default_timeout=60).run()
    next(widget for widget in at.selectbox if widget.label == "Prediction engine").set_value("rebound")
    at.run()
    assert not at.exception
    assert any(widget.label == "REBOUND gravitational perturbers" for widget in at.multiselect)
