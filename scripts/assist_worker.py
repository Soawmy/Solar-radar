"""Isolated Python 3.12 worker for the ASSIST prediction engine.

Input and output are JSON over stdin/stdout. Diagnostics go to stderr.
"""

from __future__ import annotations

import json
import math
import os
import sys
import traceback
from pathlib import Path

import assist
import numpy as np
import rebound

from solar_radar.coordinates import (
    ecliptic_to_equatorial,
    equatorial_to_ecliptic,
)


def build_offsets(horizon: float, step: float) -> list[float]:
    if not math.isfinite(horizon) or not math.isfinite(step):
        raise ValueError("Prediction horizon and output step must be finite.")
    if horizon <= 0 or step <= 0:
        raise ValueError("Prediction horizon and output step must be positive.")

    full_steps = int(math.floor(horizon / step + 1e-12))
    offsets = [i * step for i in range(full_steps + 1)]

    if not math.isclose(offsets[-1], horizon, rel_tol=0.0, abs_tol=1e-12):
        offsets.append(horizon)
    else:
        offsets[-1] = horizon

    if len(offsets) > 250_000:
        raise ValueError("Requested prediction contains too many output samples.")

    return offsets


def particle_state(particle):
    return {
        "position": equatorial_to_ecliptic(
            (particle.x, particle.y, particle.z)
        ),
        "velocity": equatorial_to_ecliptic(
            (particle.vx, particle.vy, particle.vz)
        ),
    }


def run(request: dict) -> dict:
    base = Path.home() / ".cache" / "solar-radar-assist"
    ephem_dir = Path(
        request.get("ephemeris_directory")
        or os.environ.get("SOLAR_RADAR_ASSIST_EPHEMERIS_DIR")
        or base / "ephemeris"
    ).expanduser()

    # Environment overrides let the nominal and covariance workers use
    # the same JPL planetary and small-body ephemeris files.
    planet_file = Path(
        os.environ.get(
            "SOLAR_RADAR_ASSIST_PLANET_FILE",
            str(ephem_dir / "linux_p1550p2650.440"),
        )
    ).expanduser()

    asteroid_file = Path(
        os.environ.get(
            "SOLAR_RADAR_ASSIST_ASTEROID_FILE",
            str(ephem_dir / "sb441-n16.bsp"),
        )
    ).expanduser()

    for file in (planet_file, asteroid_file):
        if not file.is_file():
            raise FileNotFoundError(f"Missing ASSIST ephemeris: {file}")

    ephem = assist.Ephem(str(planet_file), str(asteroid_file))

    bodies = request["bodies"]
    if not bodies:
        raise ValueError("At least one target asteroid is required.")

    initial_epoch = float(bodies[0]["epoch_jd_tdb"])

    for body in bodies:
        epoch = float(body["epoch_jd_tdb"])
        if abs(epoch - initial_epoch) > 1e-8:
            raise ValueError("All target bodies must share the same epoch.")

    t0 = initial_epoch - ephem.jd_ref

    sim = rebound.Simulation()
    sim.t = t0

    # Ordinary Solar Radar predictions supply barycentric ecliptic states.
    # Historical MPC orbital elements are heliocentric ecliptic states.
    # Convert those by rotating to equatorial coordinates and adding the
    # Sun's barycentric state from the same JPL ephemeris and epoch.
    state_origin = str(
        request.get("state_origin", "barycentric")
    ).strip().lower()

    if state_origin not in {"barycentric", "heliocentric"}:
        raise ValueError(
            "state_origin must be 'barycentric' or 'heliocentric'."
        )

    sun_position = None
    sun_velocity = None

    if state_origin == "heliocentric":
        sun = ephem.get_particle("Sun", t0)
        sun_position = np.array([sun.x, sun.y, sun.z], dtype=float)
        sun_velocity = np.array([sun.vx, sun.vy, sun.vz], dtype=float)

    for body in bodies:
        position = np.asarray(
            ecliptic_to_equatorial(body["position_au"]),
            dtype=float,
        )
        velocity = np.asarray(
            ecliptic_to_equatorial(body["velocity_au_per_day"]),
            dtype=float,
        )

        if state_origin == "heliocentric":
            position += sun_position
            velocity += sun_velocity

        sim.add(
            x=position[0],
            y=position[1],
            z=position[2],
            vx=velocity[0],
            vy=velocity[1],
            vz=velocity[2],
            m=0.0,
        )

    sim.ri_ias15.min_dt = 0.001
    sim.ri_ias15.epsilon = float(request["ias15_epsilon"])

    extras = assist.Extras(sim, ephem)

    extras.gr_eih_sources = 11

    parameters = np.asarray(
        request["non_gravitational_parameters"],
        dtype=float,
    )

    # ASSIST expects three Marsden parameters per test particle.
    extras.particle_params = np.tile(parameters, len(bodies))

    # Newtonian mode removes only the relativistic EIH contribution.
    # GR mode retains it. ASSIST still supplies its ephemeris-based
    # planets, asteroids and harmonic terms in either mode.
    forces = list(extras.forces)
    if request["physics_model"] == "newtonian" and "GR_EIH" in forces:
        forces.remove("GR_EIH")
        extras.forces = forces

    offsets = build_offsets(
        float(request["horizon_days"]),
        float(request["output_step_days"]),
    )

    times = [initial_epoch + offset for offset in offsets]
    relative_times = [t0 + offset for offset in offsets]

    target_positions = [[] for _ in bodies]
    target_velocities = [[] for _ in bodies]

    requested_perturbers = request["perturbers"]
    perturber_positions = {name: [] for name in requested_perturbers}
    perturber_velocities = {name: [] for name in requested_perturbers}

    # ASSIST's interpolation API is designed for sorted output epochs.
    # The internal IAS15 integration step is not forced to each output time.
    for relative_time in relative_times:
        extras.integrate_or_interpolate(float(relative_time))

        for index in range(len(bodies)):
            state = particle_state(sim.particles[index])
            target_positions[index].append(state["position"])
            target_velocities[index].append(state["velocity"])

        for name in requested_perturbers:
            particle = ephem.get_particle(name, float(relative_time))
            state = particle_state(particle)
            perturber_positions[name].append(state["position"])
            perturber_velocities[name].append(state["velocity"])

    extras.detach(sim)

    targets = []
    for index, body in enumerate(bodies):
        targets.append({
            "designation": body["designation"],
            "times_jd_tdb": times,
            "positions_au": target_positions[index],
            "velocities_au_per_day": target_velocities[index],
            "frame": body["frame"],
        })

    perturbers = []
    for name in requested_perturbers:
        perturbers.append({
            "designation": name,
            "times_jd_tdb": times,
            "positions_au": perturber_positions[name],
            "velocities_au_per_day": perturber_velocities[name],
            "frame": bodies[0]["frame"],
        })

    return {
        "target_trajectories": targets,
        "perturber_trajectories": perturbers,
        "active_forces": list(extras.forces),
        "sample_count": len(times),
    }


def main():
    request = json.load(sys.stdin)
    result = run(request)
    json.dump(result, sys.stdout, allow_nan=False)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ASSIST worker error: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
