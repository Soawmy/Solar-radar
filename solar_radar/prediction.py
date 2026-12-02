"""Prediction pipeline: Horizons state, then perturbers, then REBOUND."""

from __future__ import annotations

from solar_radar import assist_engine, horizons, simulation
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

    if config.engine == "assist":
        # ASSIST obtains all massive perturber positions directly from
        # the JPL ephemeris files, so extra Horizons calls are unnecessary.
        sim = assist_engine.run_assist_simulation(
            [],
            [state.data],
            config,
        )
    else:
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
            f"Integrated {config.horizon_days} days using "
            f"{config.engine} ({config.integrator})."
        ),
        data=sim.data,
    )