import json
from types import SimpleNamespace

import numpy as np
import pytest

from solar_radar import assist_engine
from solar_radar.config import FRAME
from solar_radar.models import SimulationConfig, StateVector, Status


def make_state(frame=FRAME, epoch=2461285.500800725):
    return StateVector(
        designation="99942",
        epoch_jd_tdb=epoch,
        position_au=(1.0, 0.2, 0.1),
        velocity_au_per_day=(0.01, 0.02, 0.003),
        frame=frame,
        source="test",
    )


def fake_response():
    return {
        "target_trajectories": [{
            "designation": "99942",
            "times_jd_tdb": [2461285.5, 2461286.5],
            "positions_au": [[1.0, 0.2, 0.1], [1.01, 0.22, 0.103]],
            "velocities_au_per_day": [
                [0.01, 0.02, 0.003],
                [0.01, 0.02, 0.003],
            ],
            "frame": FRAME,
        }],
        "perturber_trajectories": [{
            "designation": "Sun",
            "times_jd_tdb": [2461285.5, 2461286.5],
            "positions_au": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "velocities_au_per_day": [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            "frame": FRAME,
        }],
    }


def configure_fake_worker(monkeypatch, tmp_path, response=None, returncode=0):
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()

    site_packages = tmp_path / "site-packages"
    site_packages.mkdir()

    monkeypatch.setenv("SOLAR_RADAR_ASSIST_PYTHON", str(python))
    monkeypatch.setenv("SOLAR_RADAR_ASSIST_SITE_PACKAGES", str(site_packages))

    def fake_run(*args, **kwargs):
        return SimpleNamespace(
            returncode=returncode,
            stdout=json.dumps(response or fake_response()),
            stderr="simulated worker failure" if returncode else "",
        )

    monkeypatch.setattr(assist_engine.subprocess, "run", fake_run)


def test_existing_engine_remains_default():
    assert SimulationConfig().engine == "rebound"


def test_assist_engine_config():
    config = SimulationConfig(engine="assist")
    assert config.engine == "assist"


def test_unknown_engine_rejected():
    with pytest.raises(ValueError, match="engine"):
        SimulationConfig(engine="unknown")


def test_non_gravitational_parameter_validation():
    with pytest.raises(ValueError, match="three finite numbers"):
        SimulationConfig(non_gravitational_parameters=(1.0, 2.0))

    with pytest.raises(ValueError, match="three finite numbers"):
        SimulationConfig(
            non_gravitational_parameters=(1.0, float("nan"), 0.0)
        )


def test_adapter_converts_worker_result_to_simulation_output(
    monkeypatch, tmp_path
):
    configure_fake_worker(monkeypatch, tmp_path)

    result = assist_engine.run_assist_simulation(
        [],
        [make_state()],
        SimulationConfig(engine="assist", horizon_days=1.0),
    )

    assert result.status is Status.OK
    assert len(result.data.target_trajectories) == 1
    assert len(result.data.perturber_trajectories) == 1

    trajectory = result.data.target_trajectories[0]
    assert trajectory.designation == "99942"
    assert trajectory.positions_au.shape == (2, 3)
    assert trajectory.velocities_au_per_day.shape == (2, 3)
    assert np.all(np.isfinite(trajectory.positions_au))


def test_adapter_rejects_bad_frame():
    result = assist_engine.run_assist_simulation(
        [],
        [make_state(frame="incorrect")],
        SimulationConfig(engine="assist"),
    )

    assert result.status is Status.ERROR
    assert "expected frame" in result.message


def test_adapter_rejects_missing_targets():
    result = assist_engine.run_assist_simulation(
        [],
        [],
        SimulationConfig(engine="assist"),
    )

    assert result.status is Status.EMPTY


def test_adapter_rejects_mismatched_target_epochs():
    result = assist_engine.run_assist_simulation(
        [],
        [make_state(), make_state(epoch=2461286.0)],
        SimulationConfig(engine="assist"),
    )

    assert result.status is Status.ERROR
    assert "share the same epoch" in result.message


def test_adapter_reports_worker_failure(monkeypatch, tmp_path):
    configure_fake_worker(
        monkeypatch,
        tmp_path,
        returncode=1,
    )

    result = assist_engine.run_assist_simulation(
        [],
        [make_state()],
        SimulationConfig(engine="assist"),
    )

    assert result.status is Status.ERROR
    assert "simulated worker failure" in result.message


def test_adapter_rejects_missing_python(monkeypatch):
    monkeypatch.setenv(
        "SOLAR_RADAR_ASSIST_PYTHON",
        "/missing/assist/python",
    )

    result = assist_engine.run_assist_simulation(
        [],
        [make_state()],
        SimulationConfig(engine="assist"),
    )

    assert result.status is Status.ERROR
    assert "environment not found" in result.message



def test_assist_worker_inherits_ephemeris_overrides(monkeypatch, tmp_path):
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()

    site_packages = tmp_path / "site-packages"
    site_packages.mkdir()

    monkeypatch.setenv("SOLAR_RADAR_ASSIST_PYTHON", str(python))
    monkeypatch.setenv("SOLAR_RADAR_ASSIST_SITE_PACKAGES", str(site_packages))
    monkeypatch.setenv("SOLAR_RADAR_ASSIST_PLANET_FILE", "/ephemeris/de441.441")
    monkeypatch.setenv("SOLAR_RADAR_ASSIST_ASTEROID_FILE", "/ephemeris/sb441-n16.bsp")

    captured = {}

    def fake_run(*args, **kwargs):
        captured["env"] = kwargs["env"]
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(fake_response()),
            stderr="",
        )

    monkeypatch.setattr(assist_engine.subprocess, "run", fake_run)

    result = assist_engine.run_assist_simulation(
        [],
        [make_state()],
        SimulationConfig(engine="assist", horizon_days=1.0),
    )

    assert result.status is Status.OK
    assert captured["env"]["SOLAR_RADAR_ASSIST_PLANET_FILE"] == (
        "/ephemeris/de441.441"
    )
    assert captured["env"]["SOLAR_RADAR_ASSIST_ASTEROID_FILE"] == (
        "/ephemeris/sb441-n16.bsp"
    )
