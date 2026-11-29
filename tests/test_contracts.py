"""Phase 0 contracts: unimplemented stages must say so and must never return data."""
import pytest

from solar_radar import encounters, horizons, orbits, prediction, simulation
from solar_radar.models import Encounter, Result, SimulationConfig, Status, Trajectory, columns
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
    "horizons.state": lambda: horizons.get_state_vector("99942", J2000),
    "horizons.perturbers": lambda: horizons.get_perturber_states(CFG.perturbers, J2000),
    "simulation": lambda: simulation.run_simulation([], [], CFG),
    "encounters": lambda: encounters.find_close_approaches(None, []),
}


@pytest.mark.parametrize("call", STUBS.values(), ids=STUBS.keys())
def test_unimplemented_stages_return_no_data(call):
    r = call()
    assert isinstance(r, Result)
    assert r.status is Status.NOT_IMPLEMENTED
    assert r.data is None and not r.ok


def test_blank_designation_is_empty_not_error():
    assert orbits.get_orbit("  ").status is Status.EMPTY
    assert prediction.predict("", J2000, CFG).status is Status.EMPTY


def test_prediction_reports_the_blocking_stage():
    r = prediction.predict("99942", J2000, CFG)
    assert r.status is Status.NOT_IMPLEMENTED
    assert "Blocked at JPL Horizons" in r.message


def test_simulation_config_validation():
    with pytest.raises(ValueError):
        SimulationConfig(integrator="leapfrog-magic")
    with pytest.raises(ValueError):
        SimulationConfig(horizon_days=0)


def test_schema_columns():
    assert columns(Encounter) == ["designation", "body", "time_jd_tdb", "distance_au", "relative_speed_km_s"]
    assert "positions_au" in columns(Trajectory)
