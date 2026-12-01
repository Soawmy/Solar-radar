"""Prediction pipeline: Horizons state, then perturbers, then REBOUND."""

from __future__ import annotations

from solar_radar import horizons, simulation
from solar_radar.models import (
    Result,
    SimulationConfig,
    SimulationOutput,
    Status,
)

SOURCE = "Prediction pipeline"


def _blocked(stage: Result) -> Result[SimulationOutput]:
    return Result(
        stage.status,
        SOURCE,
        f"Blocked at {stage.source}: {stage.message}",
    )


def predict(
    designation: str,
    epoch_jd_tdb: float,
    config: SimulationConfig,
) -> Result[SimulationOutput]:

    if not designation.strip():
        return Result.empty(SOURCE, "No designation entered.")

    state = horizons.get_state_vector(designation, epoch_jd_tdb)
    if not state.ok:
        return _blocked(state)

    perturbers = horizons.get_perturber_states(
        config.perturbers,
        epoch_jd_tdb,
    )
    if not perturbers.ok:
        return _blocked(perturbers)

    sim = simulation.run_simulation(
        perturbers.data,
        [state.data],
        config,
    )

    if not sim.ok:
        return _blocked(sim)

    return Result(
        Status.OK,
        SOURCE,
        (
            f"Integrated {config.horizon_days} days with "
            f"{config.integrator}."
        ),
        data=sim.data,
    )