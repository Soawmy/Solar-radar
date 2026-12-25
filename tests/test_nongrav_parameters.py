"""Object, provenance, engine, prediction, and backtest guards for A1/A2/A3."""

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from solar_radar import api
from solar_radar.config import NonGravitationalProvenance, load_object_nongrav_parameters
from solar_radar.models import Result, SimulationConfig, SimulationOutput, Status, Trajectory


def _cache_payload():
    return {
        "designation": "99942",
        "covariance_epoch_jd_tdb": 2459215.5,
        "labels": ["e", "q", "tp", "node", "peri", "i", "A1", "A2"],
        "model_parameters": [
            {"name": "A1", "value": 5e-13, "units": "au/d^2", "kind": "EST"},
            {"name": "A2", "value": -2.9e-14, "units": "au/d^2", "kind": "EST"},
        ],
        "solution_date": "2024-06-25 10:48:08",
    }


def _provenance():
    return NonGravitationalProvenance(
        designation="99942",
        epoch_jd_tdb=2459215.5,
        units="AU/day^2",
        source="JPL SBDB orbit.model_pars",
        solution_date="2024-06-25 10:48:08",
        a3_applicability="A3 absent from the two-parameter SBDB solution; fixed at zero",
        values_au_day2=(5e-13, -2.9e-14, 0.0),
    )


def test_parameter_loader_validates_object_units_epoch_and_a3_applicability(
    tmp_path, monkeypatch,
):
    cache = tmp_path / ".cache/solar-radar-assist/sbdb/99942_covariance.json"
    cache.parent.mkdir(parents=True)
    import json

    cache.write_text(json.dumps(_cache_payload()))
    monkeypatch.setenv("HOME", str(tmp_path))

    parameter_set, metadata = load_object_nongrav_parameters("Apophis")
    assert parameter_set is not None
    assert parameter_set.values_au_day2 == (5e-13, -2.9e-14, 0.0)
    assert parameter_set.epoch_jd_tdb == 2459215.5
    assert parameter_set.source == "JPL SBDB orbit.model_pars"
    assert metadata["a3_applicability"].startswith("A3 absent")

    not_apophis, _ = load_object_nongrav_parameters("101955")
    assert not_apophis is None


@pytest.mark.parametrize("name", ["A1", "A2"])
def test_parameter_loader_rejects_wrong_units_for_every_fitted_parameter(
    tmp_path, monkeypatch, name,
):
    import json

    cache = tmp_path / ".cache/solar-radar-assist/sbdb/99942_covariance.json"
    cache.parent.mkdir(parents=True)
    payload = _cache_payload()
    next(item for item in payload["model_parameters"] if item["name"] == name)["units"] = "au"
    cache.write_text(json.dumps(payload))
    monkeypatch.setenv("HOME", str(tmp_path))

    parameter_set, result = load_object_nongrav_parameters("99942")
    assert parameter_set is None
    assert f"{name} model parameter units" in result["reason"]


def test_parameter_loader_rejects_mismatched_cache_identity(tmp_path, monkeypatch):
    import json

    cache = tmp_path / ".cache/solar-radar-assist/sbdb/99942_covariance.json"
    cache.parent.mkdir(parents=True)
    payload = _cache_payload()
    payload["designation"] = "Bennu"
    cache.write_text(json.dumps(payload))
    monkeypatch.setenv("HOME", str(tmp_path))

    parameter_set, result = load_object_nongrav_parameters("99942")
    assert parameter_set is None
    assert "designation" in result["reason"]


def test_simulation_config_rejects_unprovenanced_or_rebound_nongrav_parameters():
    with pytest.raises(ValueError, match="provenance"):
        SimulationConfig(engine="assist", non_gravitational_parameters=(1e-12, 0, 0))
    with pytest.raises(ValueError, match="REBOUND does not implement"):
        SimulationConfig(
            engine="rebound",
            non_gravitational_parameters=_provenance().values_au_day2,
            non_gravitational_provenance=_provenance(),
        )


def _fake_output(designation, epoch):
    times = np.asarray([epoch, epoch + 1])
    target = Trajectory(
        designation=designation,
        times_jd_tdb=times,
        positions_au=np.asarray([[1.0, 0, 0], [1.01, 0.01, 0]]),
        velocities_au_per_day=np.asarray([[0, 0.017, 0], [0, 0.017, 0]]),
        frame="Solar System Barycentric, ecliptic J2000",
    )
    sun = Trajectory(
        designation="Sun",
        times_jd_tdb=times,
        positions_au=np.zeros((2, 3)),
        velocities_au_per_day=np.zeros((2, 3)),
        frame=target.frame,
    )
    return SimulationOutput([target], [sun])


@pytest.mark.parametrize("engine", ["assist", "rebound"])
def test_prediction_and_backtest_apply_parameters_only_for_assist(monkeypatch, engine):
    params = _provenance().values_au_day2
    monkeypatch.setattr(
        api,
        "load_object_nongrav_parameters",
        lambda _: (_provenance(), {"available": True}),
    )
    captured = {}

    def fake_predict(designation, epoch, config):
        captured["prediction"] = config
        return Result(Status.OK, "mock", "ok", data=_fake_output(designation, epoch))

    monkeypatch.setattr(api.prediction, "predict", fake_predict)
    client = TestClient(api.app)
    prediction_response = client.post("/api/v1/predictions", json={
        "designation": "99942",
        "epoch_utc": "2026-01-01T00:00:00Z",
        "horizon_days": 1,
        "output_step_days": 1,
        "engine": engine,
        "perturbers": ["Sun"],
    })
    assert prediction_response.status_code == 200
    assert captured["prediction"].non_gravitational_parameters == (
        params if engine == "assist" else (0.0, 0.0, 0.0)
    )
    assert prediction_response.json()["configuration"]["non_gravitational_parameters"]["provenance"]["active"] is (
        engine == "assist"
    )

    def fake_backtest(designation, epoch, config, checkpoints):
        captured["backtest"] = config
        point = SimpleNamespace(
            epoch_jd_tdb=epoch,
            day_after_start=0.0,
            position_error_km=1.0,
            velocity_error_km_s=0.001,
            predicted_position_au=(1.0, 0.0, 0.0),
            reference_position_au=(1.0, 0.0, 0.0),
        )
        return Result(
            Status.OK,
            "mock",
            "ok",
            data=SimpleNamespace(points=[point]),
        )

    monkeypatch.setattr(api.backtesting, "run_backtest", fake_backtest)
    backtest_response = client.post("/api/v1/backtests", json={
        "designation": "99942",
        "start_epoch_utc": "2026-01-01T00:00:00Z",
        "horizon_days": 1,
        "checkpoint_step_days": 1,
        "engine": engine,
        "perturbers": ["Sun"],
    })
    assert backtest_response.status_code == 200
    assert captured["backtest"].non_gravitational_parameters == (
        params if engine == "assist" else (0.0, 0.0, 0.0)
    )


def test_rebound_api_rejects_explicit_non_gravitational_forces(monkeypatch):
    monkeypatch.setattr(
        api,
        "load_object_nongrav_parameters",
        lambda _: (_provenance(), {"available": True}),
    )
    response = TestClient(api.app).post("/api/v1/predictions", json={
        "designation": "99942",
        "epoch_utc": "2026-01-01T00:00:00Z",
        "horizon_days": 1,
        "output_step_days": 1,
        "engine": "rebound",
        "non_gravitational_parameters": [5e-13, -2.9e-14, 0],
        "perturbers": ["Sun"],
    })
    assert response.status_code == 422
    assert "REBOUND does not implement" in response.json()["detail"]
