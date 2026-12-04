"""Propagate Apophis's 8-parameter covariance using ASSIST variations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import assist
import numpy as np
import rebound

from solar_radar.coordinates import (
    ecliptic_to_equatorial,
    equatorial_to_ecliptic,
)
from solar_radar.uncertainty import (
    finite_difference_state_jacobian,
    map_parameter_covariance,
    position_uncertainty_ellipsoid,
    orbital_elements_to_cartesian,
)


def rotation6():
    basis = np.eye(3)
    columns = [
        ecliptic_to_equatorial(basis[:, i])
        for i in range(3)
    ]
    rotation = np.column_stack(columns)

    output = np.zeros((6, 6))
    output[:3, :3] = rotation
    output[3:, 3:] = rotation
    return output


def particle_state(particle):
    return np.array([
        particle.x, particle.y, particle.z,
        particle.vx, particle.vy, particle.vz,
    ], dtype=float)


def run(request):
    if tuple(request["labels"]) != (
        "e", "q", "tp", "node", "peri", "i", "A1", "A2"
    ):
        raise ValueError(
            "This first covariance worker supports exactly "
            "e, q, tp, node, peri, i, A1, A2."
        )

    planet_file = Path(request["planet_file"])
    asteroid_file = Path(request["asteroid_file"])

    ephem = assist.Ephem(str(planet_file), str(asteroid_file))

    covariance_epoch = float(request["covariance_epoch_jd_tdb"])
    elements = {
        name: float(value)
        for name, value in request["elements"].items()
    }

    parameter_covariance = np.asarray(
        request["covariance_matrix"],
        dtype=float,
    )

    if parameter_covariance.shape != (8, 8):
        raise ValueError("Expected an 8x8 Apophis covariance matrix.")

    a1 = float(request["A1"])
    a2 = float(request["A2"])
    a3 = float(request.get("A3", 0.0))

    physics_model = str(request.get("physics_model", "gr_full")).lower()
    if physics_model not in {"newtonian", "gr_full"}:
        raise ValueError(
            "physics_model must be 'newtonian' or 'gr_full'."
        )

    # Convert SBDB's heliocentric ecliptic elements to Cartesian state.
    state_ecliptic = orbital_elements_to_cartesian(
        elements,
        covariance_epoch,
    )

    # The Jacobian at the covariance epoch maps orbital elements
    # to the six Cartesian initial conditions.
    initial_element_jacobian = finite_difference_state_jacobian(
        elements,
        covariance_epoch,
    )

    transform = rotation6()
    initial_element_jacobian_equatorial = (
        transform @ initial_element_jacobian
    )

    t0 = covariance_epoch - ephem.jd_ref
    sun = ephem.get_particle("sun", t0)

    state_equatorial = transform @ state_ecliptic

    sim = rebound.Simulation()
    sim.t = t0
    sim.add(
        x=sun.x + state_equatorial[0],
        y=sun.y + state_equatorial[1],
        z=sun.z + state_equatorial[2],
        vx=sun.vx + state_equatorial[3],
        vy=sun.vy + state_equatorial[4],
        vz=sun.vz + state_equatorial[5],
        m=0.0,
    )

    sim.ri_ias15.min_dt = 0.001
    sim.ri_ias15.epsilon = float(request.get("ias15_epsilon", 1e-10))

    # First six variations: unit perturbations in x,y,z,vx,vy,vz.
    # Last two variations: unit perturbations in A1 and A2.
    variation_configs = []

    axes = ("x", "y", "z", "vx", "vy", "vz")

    for column in range(8):
        variation = sim.add_variation(testparticle=0)

        if column < 6:
            setattr(variation.particles[0], axes[column], 1.0)

        variation_configs.append(variation)

    extras = assist.Extras(sim, ephem)
    extras.gr_eih_sources = 11

    # Keep the force selection consistent with the nominal ASSIST worker.
    forces = list(extras.forces)
    if physics_model == "newtonian" and "GR_EIH" in forces:
        forces.remove("GR_EIH")
        extras.forces = forces

    # ASSIST particle_params order:
    # [real particle parameters, variation 0 parameters, ..., variation 7]
    #
    # Each entry is [A1, A2, A3].
    # The final two variations differentiate with respect to A1 and A2.
    particle_params = np.zeros(3 * (1 + len(variation_configs)))
    particle_params[:3] = [a1, a2, a3]

    # N_real = 1, variation index 6 -> offset 3*(1+6).
    particle_params[3 * (1 + 6)] = 1.0

    # Variation index 7 -> A2 derivative at offset 3*(1+7)+1.
    particle_params[3 * (1 + 7) + 1] = 1.0

    extras.particle_params = particle_params

    output = []

    for target_epoch in request["target_epochs_jd_tdb"]:
        target_epoch = float(target_epoch)
        target_time = target_epoch - ephem.jd_ref

        extras.integrate_or_interpolate(target_time)

        mean_particle = sim.particles[0]
        mean_state_equatorial = particle_state(mean_particle)

        # Each variational configuration is one column of the
        # six-dimensional state sensitivity matrix.
        variational_matrix = np.column_stack([
            particle_state(variation.particles[0])
            for variation in variation_configs
        ])

        # Columns 0..5: d(final state)/d(initial Cartesian state)
        # multiplied by d(initial Cartesian state)/d(orbital elements).
        sensitivity = np.zeros((6, 8))
        sensitivity[:, :6] = (
            variational_matrix[:, :6]
            @ initial_element_jacobian_equatorial
        )

        # Columns 6..7: direct ASSIST sensitivities to A1 and A2.
        sensitivity[:, 6:] = variational_matrix[:, 6:]

        # Convert final state sensitivities from equatorial to ecliptic.
        sensitivity_ecliptic = transform.T @ sensitivity

        state_covariance = map_parameter_covariance(
            sensitivity_ecliptic,
            parameter_covariance,
        )

        position_ellipsoid = position_uncertainty_ellipsoid(
            state_covariance
        )

        mean_state_ecliptic = np.concatenate((
            equatorial_to_ecliptic(mean_state_equatorial[:3]),
            equatorial_to_ecliptic(mean_state_equatorial[3:]),
        ))

        output.append({
            "epoch_jd_tdb": target_epoch,
            "days_since_covariance_epoch": target_epoch - covariance_epoch,
            "mean_position_au": mean_state_ecliptic[:3].tolist(),
            "mean_velocity_au_day": mean_state_ecliptic[3:].tolist(),
            "position_covariance_au2": (
                state_covariance[:3, :3].tolist()
            ),
            "state_covariance": state_covariance.tolist(),
            "uncertainty": position_ellipsoid,
        })

    extras.detach(sim)

    return {
        "engine": "ASSIST",
        "physics_model": physics_model,
        "target": "99942",
        "covariance_epoch_jd_tdb": covariance_epoch,
        "planetary_ephemeris": str(planet_file),
        "asteroid_ephemeris": str(asteroid_file),
        "active_forces": list(extras.forces),
        "variational_parameters": [
            "e", "q", "tp", "node", "peri", "i", "A1", "A2"
        ],
        "results": output,
    }


if __name__ == "__main__":
    try:
        request = json.load(sys.stdin)
        json.dump(run(request), sys.stdout, allow_nan=False)
    except Exception as exc:
        print(
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise
