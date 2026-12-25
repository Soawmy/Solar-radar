"""FastAPI contract tests using mocked scientific services."""

from datetime import datetime, timezone

import numpy as np
from fastapi.testclient import TestClient

from solar_radar import api
from solar_radar.config import FRAME
from solar_radar.models import Result, SimulationOutput, Status, Trajectory


client = TestClient(api.app)


def _fake_output(designation: str, start_jd: float):
    times = start_jd + np.array([0.0, 1.0])
    target = Trajectory(
        designation=designation,
        times_jd_tdb=times,
        positions_au=np.array([[1.0, 0.0, 0.0], [1.01, 0.01, 0.0]]),
        velocities_au_per_day=np.array([[0.0, 0.017, 0.0], [0.0, 0.017, 0.0]]),
        frame=FRAME,
    )
    sun = Trajectory(
        designation="Sun",
        times_jd_tdb=times,
        positions_au=np.zeros((2, 3)),
        velocities_au_per_day=np.zeros((2, 3)),
        frame=FRAME,
    )
    return SimulationOutput([target], [sun])


def test_health_endpoint():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_rate_limiter_returns_http_json_429_and_retry_header(monkeypatch):
    monkeypatch.setattr(api, "RATE_LIMIT_MAX_REQUESTS", 2)
    monkeypatch.setattr(api, "RATE_LIMIT_WINDOW_SECONDS", 60.0)
    with api._request_lock:
        api._request_timestamps.clear()

    assert client.get("/api/v1/not-a-route").status_code == 404
    assert client.get("/api/v1/not-a-route").status_code == 404
    response = client.get("/api/v1/not-a-route")

    assert response.status_code == 429
    assert response.json() == {
        "detail": "Request rate limit exceeded. Retry shortly."
    }
    assert int(response.headers["retry-after"]) >= 1

    with api._request_lock:
        api._request_timestamps.clear()


def test_prediction_request_validation_rejects_small_output_step():
    response = client.post("/api/v1/predictions", json={
        "designation": "99942",
        "epoch_utc": "2026-01-01T00:00:00Z",
        "horizon_days": 30,
        "output_step_days": 0.001,
    })
    assert response.status_code == 422


def test_prediction_request_rejects_oversized_output():
    response = client.post("/api/v1/predictions", json={
        "designation": "99942",
        "epoch_utc": "2026-01-01T00:00:00Z",
        "horizon_days": 36525,
        "output_step_days": 0.01,
    })
    assert response.status_code == 422
    assert "250,000" in response.json()["detail"]


def test_prediction_returns_mocked_workflow(monkeypatch):
    def fake_predict(designation, epoch, config):
        return Result(
            Status.OK,
            "mock",
            "mocked prediction",
            data=_fake_output(designation, epoch),
            retrieved_at=datetime.now(timezone.utc),
        )

    monkeypatch.setattr(api.prediction, "predict", fake_predict)
    response = client.post("/api/v1/predictions", json={
        "designation": "99942",
        "epoch_utc": "2026-01-01T00:00:00Z",
        "horizon_days": 1,
        "output_step_days": 1,
        "engine": "assist",
        "integrator": "ias15",
        "physics_mode": "newtonian",
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["designation"] == "99942"
    assert len(payload["samples"]) == 2
    assert payload["position_unit"] == "AU"
    assert payload["velocity_unit"] == "km/s"
