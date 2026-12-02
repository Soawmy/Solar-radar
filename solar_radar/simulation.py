
"""REBOUND N-body gravitational simulation engine."""
from __future__ import annotations

import math

import numpy as np
import rebound

from solar_radar.config import (
    FRAME,
    GM_SUN_AU3_DAY2,
    REBOUND_MASSES_MSUN,
    UNITS,
    SPEED_OF_LIGHT_AU_PER_DAY,
)
from solar_radar.models import (
    Result,
    SimulationConfig,
    SimulationOutput,
    StateVector,
    Status,
    Trajectory,
)

SOURCE = "REBOUND N-body"

MASS_NAMES = {
    name.casefold(): name for name in REBOUND_MASSES_MSUN
}

MAX_OUTPUT_SAMPLES = 250_000
EPOCH_TOLERANCE_DAYS = 1e-8


def _error(message: str) -> Result[SimulationOutput]:
    return Result(Status.ERROR, SOURCE, message)


def _canonical_name(name: str) -> str | None:
    if not isinstance(name, str):
        return None
    return MASS_NAMES.get(name.strip().casefold())


def _read_state(state: StateVector):
    """Validate and normalize a state vector's numerical components."""
    if not isinstance(state, StateVector):
        raise ValueError("An input is not a StateVector.")

    if not state.designation or not state.designation.strip():
        raise ValueError("A state vector has no designation.")

    epoch = float(state.epoch_jd_tdb)
    position = tuple(float(v) for v in state.position_au)
    velocity = tuple(float(v) for v in state.velocity_au_per_day)

    if len(position) != 3 or len(velocity) != 3:
        raise ValueError(
            f"{state.designation}: position and velocity must have 3 components."
        )

    values = (epoch, *position, *velocity)

    if not all(math.isfinite(v) for v in values):
        raise ValueError(
            f"{state.designation}: non-finite state-vector component."
        )

    if state.frame != FRAME:
        raise ValueError(
            f"{state.designation}: expected frame {FRAME!r}, "
            f"received {state.frame!r}."
        )

    return epoch, position, velocity


def run_simulation(
    perturbers: list[StateVector],
    bodies: list[StateVector],
    config: SimulationConfig,
) -> Result[SimulationOutput]:
    if not bodies:
        return Result.empty(SOURCE, "No target bodies supplied.")

    if not perturbers:
        return _error("No gravitational perturbers supplied. The Sun is required.")

    # IAS15 is the first implemented integration method.
    if config.integrator != "ias15":
        return _error(
            f"Integrator {config.integrator!r} is not implemented yet. "
            "Use 'ias15' for the current simulation engine."
        )

    horizon = float(config.horizon_days)
    output_step = float(config.output_step_days)

    if (
        not math.isfinite(horizon)
        or not math.isfinite(output_step)
        or horizon <= 0
        or output_step <= 0
    ):
        return _error(
            "Simulation duration and output step must be positive finite numbers."
        )

    # Validate the configured list of massive bodies.
    configured_names = []

    for name in config.perturbers:
        canonical = _canonical_name(name)

        if canonical is None:
            return _error(f"Unknown configured perturber: {name!r}.")

        configured_names.append(canonical)

    if len(set(configured_names)) != len(configured_names):
        return _error("Duplicate bodies in the configured perturber list.")

    if "Sun" not in configured_names:
        return _error("The Sun must be included as a gravitational perturber.")

    # Validate supplied perturber state vectors.
    state_by_name = {}

    for state in perturbers:
        canonical = _canonical_name(state.designation)

        if canonical is None:
            return _error(
                f"No gravitational parameter is configured for "
                f"{state.designation!r}."
            )

        if canonical in state_by_name:
            return _error(f"Duplicate perturber supplied: {canonical}.")

        try:
            state_epoch, position, velocity = _read_state(state)
        except (TypeError, ValueError) as exc:
            return _error(str(exc))

        state_by_name[canonical] = (
            state_epoch,
            position,
            velocity,
        )

    missing = set(configured_names) - set(state_by_name)
    unexpected = set(state_by_name) - set(configured_names)

    if missing or unexpected:
        return _error(
            f"Perturber mismatch. Missing: {sorted(missing)}; "
            f"unexpected: {sorted(unexpected)}."
        )

    # Put the Sun first, followed by the other configured perturbers.
    ordered_names = ["Sun"] + [
        name for name in configured_names if name != "Sun"
    ]

    epoch = state_by_name["Sun"][0]

    for name in ordered_names:
        state_epoch = state_by_name[name][0]

        if abs(state_epoch - epoch) > EPOCH_TOLERANCE_DAYS:
            return _error(
                f"Epoch mismatch for {name}. "
                "All massive bodies must share the same epoch."
            )

    # Validate target bodies.
    target_data = []
    target_names = set()

    for body in bodies:
        try:
            body_epoch, position, velocity = _read_state(body)
        except (TypeError, ValueError) as exc:
            return _error(str(exc))

        designation = body.designation.strip()

        if designation.casefold() in target_names:
            return _error(f"Duplicate target body: {designation}.")

        target_names.add(designation.casefold())

        if abs(body_epoch - epoch) > EPOCH_TOLERANCE_DAYS:
            return _error(
                f"Epoch mismatch for target {designation}. "
                "Targets and perturbers must share the same epoch."
            )

        target_data.append((designation, position, velocity))

    # Construct output times. Include the starting epoch and exact final time.
    full_steps = int(math.floor(horizon / output_step + 1e-12))

    offsets = [
        i * output_step
        for i in range(full_steps + 1)
    ]

    if not math.isclose(offsets[-1], horizon, rel_tol=0.0, abs_tol=1e-12):
        offsets.append(horizon)
    else:
        offsets[-1] = horizon

    if len(offsets) > MAX_OUTPUT_SAMPLES:
        return _error(
            f"Requested {len(offsets)} output samples. "
            f"The current limit is {MAX_OUTPUT_SAMPLES}."
        )

    try:
        # Initialize REBOUND with the specified physical units.
        sim = rebound.Simulation()
        sim.units = UNITS

        # Use the JPL DE440 solar gravitational parameter.
        sim.G = GM_SUN_AU3_DAY2

        sim.integrator = "ias15"
        sim.integrator.epsilon = config.ias15_epsilon

        # Add the massive Solar System bodies.
        for name in ordered_names:
            _, position, velocity = state_by_name[name]
            mass = REBOUND_MASSES_MSUN[name]

            sim.add(
                m=mass,
                x=position[0],
                y=position[1],
                z=position[2],
                vx=velocity[0],
                vy=velocity[1],
                vz=velocity[2],
            )

        number_of_perturbers = len(ordered_names)

        # Add asteroids and comets as massless test particles.
        for designation, position, velocity in target_data:
            sim.add(
                m=0.0,
                x=position[0],
                y=position[1],
                z=position[2],
                vx=velocity[0],
                vy=velocity[1],
                vz=velocity[2],
            )

        # Test particles feel the massive bodies but do not perturb them
        # or interact gravitationally with one another.
        sim.N_active = number_of_perturbers

        # Keep REBOUNDx alive throughout the integration.
        relativity_extras = None
        if config.physics_model == "gr_full":
            try:
                import reboundx
                relativity_extras = reboundx.Extras(sim)
                gr_force = relativity_extras.load_force("gr_full")
                gr_force.params["c"] = SPEED_OF_LIGHT_AU_PER_DAY
                relativity_extras.add_force(gr_force)
            except Exception as exc:
                return _error(
                    "Could not initialize REBOUNDx gr_full: "
                    f"{type(exc).__name__}: {exc}. "
                    "Check REBOUNDx installation and library path."
                )

        # Preserve the Solar System barycentric coordinate origin.
        # Massive perturbers occupy indices 0 to N-1.
        perturber_indices = {
            name: index
            for index, name in enumerate(ordered_names)
        }

        # Massless targets are added after all massive perturbers.
        target_indices = {
            designation: number_of_perturbers + index
            for index, (designation, _, _) in enumerate(target_data)
        }

        # Record positions and velocities for every massive perturber.
        recorded_perturber_positions = {
            name: [] for name in ordered_names
        }
        recorded_perturber_velocities = {
            name: [] for name in ordered_names
        }

        # Record positions and velocities for every target.
        recorded_target_positions = {
            designation: [] for designation, _, _ in target_data
        }
        recorded_target_velocities = {
            designation: [] for designation, _, _ in target_data
        }

        def record_state():
            # Record massive Solar System bodies.
            for name, particle_index in perturber_indices.items():
                particle = sim.particles[particle_index]

                recorded_perturber_positions[name].append(
                    (particle.x, particle.y, particle.z)
                )
                recorded_perturber_velocities[name].append(
                    (particle.vx, particle.vy, particle.vz)
                )

            # Record massless asteroids and comets.
            for designation, particle_index in target_indices.items():
                particle = sim.particles[particle_index]

                recorded_target_positions[designation].append(
                    (particle.x, particle.y, particle.z)
                )
                recorded_target_velocities[designation].append(
                    (particle.vx, particle.vy, particle.vz)
                )

        # Record the initial state.
        record_state()

        # Integrate and record the state at each requested output time.
        for offset in offsets[1:]:
            sim.integrate(float(offset), exact_finish_time=1)
            record_state()

        # Convert results into the existing Trajectory data model.
        output_times = epoch + np.asarray(offsets, dtype=float)

        perturber_trajectories = []

        for name in ordered_names:
            perturber_trajectories.append(
                Trajectory(
                    designation=name,
                    times_jd_tdb=output_times.copy(),
                    positions_au=np.asarray(
                        recorded_perturber_positions[name],
                        dtype=float,
                    ),
                    velocities_au_per_day=np.asarray(
                        recorded_perturber_velocities[name],
                        dtype=float,
                    ),
                    frame=FRAME,
                )
            )

        target_trajectories = []

        for designation, _, _ in target_data:
            target_trajectories.append(
                Trajectory(
                    designation=designation,
                    times_jd_tdb=output_times.copy(),
                    positions_au=np.asarray(
                        recorded_target_positions[designation],
                        dtype=float,
                    ),
                    velocities_au_per_day=np.asarray(
                        recorded_target_velocities[designation],
                        dtype=float,
                    ),
                    frame=FRAME,
                )
            )

        output = SimulationOutput(
            target_trajectories=target_trajectories,
            perturber_trajectories=perturber_trajectories,
        )

        return Result(
            Status.OK,
            SOURCE,
            (
                f"Integrated {len(perturber_trajectories)} massive perturbers "
                f"and {len(target_trajectories)} massless target bodies "
                f"for {horizon:g} days using IAS15. "
                f"Recorded {len(offsets)} output epochs."
            ),
            data=output,
        )

    except Exception as exc:
        return _error(
            f"REBOUND integration failed: {type(exc).__name__}: {exc}"
        )
