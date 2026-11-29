
"""Headless smoke tests for the Solar Radar dashboard."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from solar_radar import prediction
from solar_radar.models import Result, Status

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_dashboard_runs_with_honest_empty_states():
    at = AppTest.from_file(APP, default_timeout=60).run()

    assert not at.exception
    assert at.title[0].value == "🛰️ Solar Radar"
    assert len(at.success) == 0
    assert any("not implemented yet" in i.value for i in at.info)


def test_run_prediction_shows_rebound_blocking_stage(monkeypatch):
    monkeypatch.setattr(
        prediction,
        "predict",
        lambda *_: Result(
            Status.NOT_IMPLEMENTED,
            "Prediction pipeline",
            "Blocked at REBOUND N-body: integration not implemented.",
        ),
    )

    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].input("99942").run()
    at.button[0].click().run()

    assert not at.exception
    assert any(
        "Blocked at REBOUND N-body" in i.value
        for i in at.info
    )
