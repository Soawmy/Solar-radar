
"""Tests for unimplemented stages and shared data contracts."""

import pytest

from solar_radar import encounters, horizons, orbits, prediction, simulation
from solar_radar.models import (
    Encounter,
    Result,
    SimulationConfig,
    StateVector,
    Status,
    Trajectory,
    columns,
)
from solar_radar.sources import mpc, nasa

CFG = SimulationConfig()
J2000 = 2451545.0

STUBS = {
    "mpc.neocp": lambda: mpc.fetch_neocp(),
    "mpc.pccp": lambda: mpc.fetch_pccp(),
    "mpc.orbit": lambda: mpc.fetch_orbit("99942"),
    "nasa.scout": lambda: nasa.fetch_scout(),
    "nasa.sbdb": lambda: nasa.fetch_sbdb_elements("99942"),
    "nasa.cad": lambda: nasa.fetch_close_approach_reference("99942"),
    "orbits": lambda: orbits.get_orbit("99942"),
}


@pytest.mark.parametrize("call", STUBS.values(), ids=STUBS.keys())
def test_unimplemented_stages_return_no_data(call):
    result = call()

    assert isinstance(result, Result)
    assert result.status is Status.NOT_IMPLEMENTED
    assert result.data is None
    assert not result.ok


def test_blank_designation_is_empty_not_error():
    assert orbits.get_orbit("  ").status is Status.EMPTY
    assert prediction.predict("", J2000, CFG).status is Status.EMPTY

def test_simulation_without_targets_returns_empty():
    result = simulation.run_simulation([], [], CFG)

    assert result.status is Status.EMPTY
    assert result.data is None
    assert not result.ok


def test_prediction_reaches_rebound_when_horizons_succeeds(monkeypatch):
    state = StateVector(
        designation="99942",
        epoch_jd_tdb=J2000,
        position_au=(1.0, 0.0, 0.0),
        velocity_au_per_day=(0.0, 0.01, 0.0),
        frame="test frame",
        source="test fixture",
    )

    monkeypatch.setattr(
        horizons,
        "get_state_vector",
        lambda *_: Result(
            Status.OK,
            "JPL Horizons",
            "Test vector",
            data=state,
        ),
    )

    monkeypatch.setattr(
        horizons,
        "get_perturber_states",
        lambda *_: Result(
            Status.OK,
            "JPL Horizons",
            "Test vectors",
            data=[],
        ),
    )

    monkeypatch.setattr(
        simulation,
        "run_simulation",
        lambda *_: Result.not_implemented(
            "REBOUND N-body",
            "N-body integration",
            phase=2,
        ),
    )

    result = prediction.predict("99942", J2000, CFG)

    assert result.status is Status.NOT_IMPLEMENTED
    assert "Blocked at REBOUND N-body" in result.message


def test_simulation_config_validation():
    with pytest.raises(ValueError):
        SimulationConfig(integrator="leapfrog-magic")

    with pytest.raises(ValueError):
        SimulationConfig(horizon_days=0)


def test_schema_columns():
    assert columns(Encounter) == [
        "designation",
        "body",
        "time_jd_tdb",
        "distance_au",
        "relative_speed_km_s",
    ]

    assert "positions_au" in columns(Trajectory)

def test_simulation_config_ias15_epsilon_validation():
    assert CFG.ias15_epsilon == pytest.approx(1e-9)

    config = SimulationConfig(ias15_epsilon=1e-11)
    assert config.ias15_epsilon == pytest.approx(1e-11)

    invalid_values = (
        0.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
    )

    for epsilon in invalid_values:
        with pytest.raises(ValueError):
            SimulationConfig(ias15_epsilon=epsilon)


def test_simulation_config_physics_model_validation():
    assert CFG.physics_model == "newtonian"
    assert SimulationConfig(physics_model="gr_full").physics_model == "gr_full"

    with pytest.raises(ValueError):
        SimulationConfig(physics_model="unknown")
