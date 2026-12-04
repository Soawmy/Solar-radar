import json
import sys
import traceback

import assist
import numpy as np
import rebound

from solar_radar.coordinates import (
    ecliptic_to_equatorial,
    equatorial_to_ecliptic,
)


def main():
    request = json.load(sys.stdin)

    ephem = assist.Ephem(
        request["planet_file"],
        request["asteroid_file"],
    )

    initial_epoch = float(request["initial_epoch_jd_tdb"])
    target_epoch = float(request["target_epoch_jd_tdb"])

    t0 = initial_epoch - ephem.jd_ref
    tf = target_epoch - ephem.jd_ref

    if tf >= t0:
        raise ValueError("Backward-validation target must precede initial epoch.")

    initial_state = np.asarray(
        request["initial_heliocentric_ecliptic_state"],
        dtype=float,
    )
    two_body_state = np.asarray(
        request["two_body_heliocentric_ecliptic_state"],
        dtype=float,
    )

    if initial_state.shape != (6,) or two_body_state.shape != (6,):
        raise ValueError("Expected two six-dimensional Cartesian states.")

    # Convert the initial heliocentric ecliptic state using the
    # Sun's barycentric state at the ORIGINAL element epoch.
    sun_initial = ephem.get_particle("sun", t0)

    sun_initial_position = np.array([
        sun_initial.x, sun_initial.y, sun_initial.z
    ])
    sun_initial_velocity = np.array([
        sun_initial.vx, sun_initial.vy, sun_initial.vz
    ])

    initial_position = (
        np.asarray(ecliptic_to_equatorial(initial_state[:3]))
        + sun_initial_position
    )
    initial_velocity = (
        np.asarray(ecliptic_to_equatorial(initial_state[3:]))
        + sun_initial_velocity
    )

    sim = rebound.Simulation()
    sim.t = t0

    sim.add(
        x=initial_position[0],
        y=initial_position[1],
        z=initial_position[2],
        vx=initial_velocity[0],
        vy=initial_velocity[1],
        vz=initial_velocity[2],
        m=0.0,
    )

    sim.ri_ias15.min_dt = 0.001
    sim.ri_ias15.epsilon = 1e-10

    extras = assist.Extras(sim, ephem)
    extras.gr_eih_sources = 11
    extras.particle_params = np.zeros(3)

    if request["physics_model"] == "newtonian":
        forces = list(extras.forces)
        if "GR_EIH" in forces:
            forces.remove("GR_EIH")
            extras.forces = forces

    active_forces = list(extras.forces)

    # Integrate the same ASSIST simulation backward from the
    # orbital-element epoch to the MPEC publication epoch.
    sim.integrate(tf)

    particle = sim.particles[0]

    backward_barycentric_equatorial_position = np.array([
        particle.x, particle.y, particle.z
    ])
    backward_barycentric_equatorial_velocity = np.array([
        particle.vx, particle.vy, particle.vz
    ])

    # Convert the ASSIST output to the application's barycentric
    # ecliptic J2000 convention.
    backward_barycentric_ecliptic_position = np.asarray(
        equatorial_to_ecliptic(
            backward_barycentric_equatorial_position
        )
    )
    backward_barycentric_ecliptic_velocity = np.asarray(
        equatorial_to_ecliptic(
            backward_barycentric_equatorial_velocity
        )
    )

    # Reconstruct the two-body state using the Sun's position
    # and velocity at the target epoch for a fair comparison.
    sun_target = ephem.get_particle("sun", tf)

    sun_target_position = np.asarray(
        equatorial_to_ecliptic(
            (sun_target.x, sun_target.y, sun_target.z)
        )
    )
    sun_target_velocity = np.asarray(
        equatorial_to_ecliptic(
            (sun_target.vx, sun_target.vy, sun_target.vz)
        )
    )

    two_body_barycentric_position = (
        two_body_state[:3] + sun_target_position
    )
    two_body_barycentric_velocity = (
        two_body_state[3:] + sun_target_velocity
    )

    output = {
        "target_epoch_jd_tdb": target_epoch,
        "initial_epoch_jd_tdb": initial_epoch,
        "backward_barycentric_ecliptic_position_au":
            backward_barycentric_ecliptic_position.tolist(),
        "backward_barycentric_ecliptic_velocity_au_day":
            backward_barycentric_ecliptic_velocity.tolist(),
        "two_body_barycentric_ecliptic_position_au":
            two_body_barycentric_position.tolist(),
        "two_body_barycentric_ecliptic_velocity_au_day":
            two_body_barycentric_velocity.tolist(),
        "active_forces": active_forces,
        "actual_final_simulation_time": float(sim.t),
    }

    print(json.dumps(output))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
