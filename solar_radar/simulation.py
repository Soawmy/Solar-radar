"""REBOUND N-body engine.

Phase 2 plan: rebound.Simulation with units (AU, day, Msun); add perturbers
(massive) and target bodies (test particles) from Horizons barycentric states;
integrate with the configured integrator; sample every output_step_days.
"""
from __future__ import annotations

from solar_radar.models import Result, SimulationConfig, StateVector, Trajectory

SOURCE = "REBOUND N-body"


def run_simulation(
    perturbers: list[StateVector],
    bodies: list[StateVector],
    config: SimulationConfig,
) -> Result[list[Trajectory]]:
    return Result.not_implemented(SOURCE, "N-body integration", phase=2)
