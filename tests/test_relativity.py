"""Tests for optional relativistic simulation mode."""

import sys
from types import ModuleType

from solar_radar.config import FRAME, SPEED_OF_LIGHT_AU_PER_DAY
from solar_radar.models import SimulationConfig, StateVector, Status
from solar_radar.simulation import run_simulation


def test_gr_full_mode_attaches_reboundx_force(monkeypatch):
    events = {}

    class FakeForce:
        def __init__(self):
            self.params = {}

    class FakeExtras:
        def __init__(self, sim):
            self.force = FakeForce()

        def load_force(self, name):
            events["force_name"] = name
            events["force"] = self.force
            return self.force

        def add_force(self, force):
            events["attached"] = force

    fake_module = ModuleType("reboundx")
    fake_module.Extras = FakeExtras
    monkeypatch.setitem(sys.modules, "reboundx", fake_module)

    epoch = 2451545.0

    sun = StateVector(
        designation="Sun",
        epoch_jd_tdb=epoch,
        position_au=(0.0, 0.0, 0.0),
        velocity_au_per_day=(0.0, 0.0, 0.0),
        frame=FRAME,
        source="test fixture",
    )

    asteroid = StateVector(
        designation="Test asteroid",
        epoch_jd_tdb=epoch,
        position_au=(1.0, 0.0, 0.0),
        velocity_au_per_day=(0.0, 0.0172, 0.0),
        frame=FRAME,
        source="test fixture",
    )

    config = SimulationConfig(
        horizon_days=0.1,
        output_step_days=0.1,
        perturbers=("Sun",),
        physics_model="gr_full",
    )

    result = run_simulation([sun], [asteroid], config)

    assert result.status is Status.OK, result.message
    assert events["force_name"] == "gr_full"
    assert events["attached"] is events["force"]
    assert events["force"].params["c"] == SPEED_OF_LIGHT_AU_PER_DAY
