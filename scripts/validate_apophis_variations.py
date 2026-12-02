import json
from pathlib import Path

import assist
import numpy as np
import rebound

from solar_radar.coordinates import (
    ecliptic_to_equatorial,
    equatorial_to_ecliptic,
)
from solar_radar.uncertainty import (
    ELEMENT_NAMES,
    FINITE_DIFFERENCE_STEPS,
    finite_difference_state_jacobian,
    orbital_elements_to_cartesian,
)

BASE = Path.home() / ".cache/solar-radar-assist"
DATA = json.loads(
    (BASE / "sbdb" / "99942_covariance.json").read_text()
)

EPHEM_DIR = BASE / "ephemeris"
planet = EPHEM_DIR / "linux_m13000p17000.441"
asteroids = EPHEM_DIR / "sb441-n16.bsp"

ephem = assist.Ephem(str(planet), str(asteroids))

elements = {
    item["name"]: float(item["value"])
    for item in DATA["elements"]
}

parameters = {
    item["name"]: item["value"]
    for item in DATA["model_parameters"]
}

A1 = float(parameters["A1"])
A2 = float(parameters["A2"])
COV_EPOCH = float(DATA["covariance_epoch_jd_tdb"])

# Test sensitivity 30 days after the covariance epoch.
TARGET = COV_EPOCH + 30.0
T0 = COV_EPOCH - ephem.jd_ref
TF = TARGET - ephem.jd_ref

axes = ("x", "y", "z", "vx", "vy", "vz")


def convert_state(state):
    return np.concatenate((
        ecliptic_to_equatorial(state[:3]),
        ecliptic_to_equatorial(state[3:]),
    ))


def convert_output(state):
    return np.concatenate((
        equatorial_to_ecliptic(state[:3]),
        equatorial_to_ecliptic(state[3:]),
    ))


def rotation6():
    columns = [
        convert_state(np.eye(6)[:, i])
        for i in range(6)
    ]
    return np.column_stack(columns)


R6 = rotation6()


def make_initial_particle(orbit):
    state = orbital_elements_to_cartesian(orbit, COV_EPOCH)
    state = convert_state(state)
    sun = ephem.get_particle("sun", T0)

    return rebound.Particle(
        x=sun.x + state[0],
        y=sun.y + state[1],
        z=sun.z + state[2],
        vx=sun.vx + state[3],
        vy=sun.vy + state[4],
        vz=sun.vz + state[5],
        m=0.0,
    )


def integrate_shadow(orbit, a1, a2):
    sim = rebound.Simulation()
    sim.add(make_initial_particle(orbit))
    sim.t = T0
    sim.ri_ias15.min_dt = 0.001
    sim.ri_ias15.epsilon = 1e-10

    extras = assist.Extras(sim, ephem)
    extras.gr_eih_sources = 11
    extras.particle_params = np.array([a1, a2, 0.0])

    extras.integrate_or_interpolate(TF)

    state = convert_output(np.array([
        sim.particles[0].x,
        sim.particles[0].y,
        sim.particles[0].z,
        sim.particles[0].vx,
        sim.particles[0].vy,
        sim.particles[0].vz,
    ]))

    extras.detach(sim)
    return state


def integrate_with_variations():
    sim = rebound.Simulation()
    sim.add(make_initial_particle(elements))
    sim.t = T0
    sim.ri_ias15.min_dt = 0.001
    sim.ri_ias15.epsilon = 1e-10

    variations = []

    for index in range(8):
        variation = sim.add_variation(testparticle=0)

        if index < 6:
            setattr(variation.particles[0], axes[index], 1.0)

        variations.append(variation)

    extras = assist.Extras(sim, ephem)
    extras.gr_eih_sources = 11

    # One physical target plus eight variational configurations.
    # ASSIST indexes non-gravitational derivatives as
    # 3 * (N_real + variation_index) + parameter_index.
    particle_params = np.zeros(3 * 9)
    particle_params[:3] = [A1, A2, 0.0]
    particle_params[3 * (1 + 6)] = 1.0
    particle_params[3 * (1 + 7) + 1] = 1.0

    extras.particle_params = particle_params
    extras.integrate_or_interpolate(TF)

    variation_matrix = np.column_stack([
        np.array([
            v.particles[0].x,
            v.particles[0].y,
            v.particles[0].z,
            v.particles[0].vx,
            v.particles[0].vy,
            v.particles[0].vz,
        ])
        for v in variations
    ])

    # Transform the six initial Cartesian sensitivities into
    # sensitivities with respect to the six orbital elements.
    element_jacobian = finite_difference_state_jacobian(
        elements,
        COV_EPOCH,
    )

    sensitivity = np.zeros((6, 8))
    sensitivity[:, :6] = (
        variation_matrix[:, :6] @ R6 @ element_jacobian
    )
    sensitivity[:, 6:] = variation_matrix[:, 6:]

    # Convert final state derivatives back to ecliptic coordinates.
    sensitivity = R6.T @ sensitivity

    nominal = convert_output(np.array([
        sim.particles[0].x,
        sim.particles[0].y,
        sim.particles[0].z,
        sim.particles[0].vx,
        sim.particles[0].vy,
        sim.particles[0].vz,
    ]))

    extras.detach(sim)

    return nominal, sensitivity


def relative_error(analytic, numerical):
    position_error = np.linalg.norm(
        analytic[:3] - numerical[:3]
    ) / max(np.linalg.norm(numerical[:3]), 1e-30)

    velocity_error = np.linalg.norm(
        analytic[3:] - numerical[3:]
    ) / max(np.linalg.norm(numerical[3:]), 1e-30)

    return float(position_error), float(velocity_error)


def main():
    print("ASSIST:", assist.__version__)
    print("REBOUND:", rebound.__version__)
    print("Covariance epoch:", COV_EPOCH)
    print("Test epoch:", TARGET)
    print("Integration duration: 30 days")

    nominal, analytic = integrate_with_variations()

    print("\nNominal state (ecliptic):")
    print(nominal)

    steps = dict(FINITE_DIFFERENCE_STEPS)
    steps.update({"A1": 3e-13, "A2": 3e-15})

    reports = []

    for column, name in enumerate((*ELEMENT_NAMES, "A1", "A2")):
        step = steps[name]

        plus_elements = dict(elements)
        minus_elements = dict(elements)
        plus_a1, minus_a1 = A1, A1
        plus_a2, minus_a2 = A2, A2

        if name in ELEMENT_NAMES:
            plus_elements[name] += step
            minus_elements[name] -= step
        elif name == "A1":
            plus_a1 += step
            minus_a1 -= step
        else:
            plus_a2 += step
            minus_a2 -= step

        plus = integrate_shadow(plus_elements, plus_a1, plus_a2)
        minus = integrate_shadow(minus_elements, minus_a1, minus_a2)

        numerical = (plus - minus) / (2.0 * step)
        analytic_column = analytic[:, column]

        pos_error, vel_error = relative_error(
            analytic_column,
            numerical,
        )

        report = {
            "parameter": name,
            "finite_difference_step": step,
            "position_relative_error": pos_error,
            "velocity_relative_error": vel_error,
            "analytic_derivative": analytic_column.tolist(),
            "finite_difference_derivative": numerical.tolist(),
        }
        reports.append(report)

        print(f"\n{name}")
        print(f"  Position derivative relative error: {pos_error:.6e}")
        print(f"  Velocity derivative relative error: {vel_error:.6e}")

    covariance = np.asarray(DATA["covariance_matrix"], dtype=float)
    propagated = analytic @ covariance @ analytic.T
    propagated = 0.5 * (propagated + propagated.T)

    minimum_eigenvalue = float(
        np.min(np.linalg.eigvalsh(propagated))
    )

    print("\nPropagated covariance minimum eigenvalue:", minimum_eigenvalue)
    print("Covariance finite:", bool(np.all(np.isfinite(propagated))))
    print("Covariance symmetric:", bool(np.allclose(propagated, propagated.T)))

    report = {
        "target": "99942",
        "integration_days": 30,
        "covariance_epoch_jd_tdb": COV_EPOCH,
        "target_epoch_jd_tdb": TARGET,
        "variational_checks": reports,
        "propagated_covariance_minimum_eigenvalue": minimum_eigenvalue,
        "propagated_covariance": propagated.tolist(),
    }

    output = BASE / "apophis_variational_finite_difference_validation.json"
    output.write_text(json.dumps(report, indent=2))

    print("\nSaved:", output)

    worst = max(
        max(item["position_relative_error"], item["velocity_relative_error"])
        for item in reports
    )

    print("\nWorst derivative relative error:", worst)

    acceptance_threshold = 2e-4

    report["acceptance_threshold_relative"] = acceptance_threshold
    report["worst_derivative_relative_error"] = worst
    report["passed"] = worst < acceptance_threshold

    output.write_text(json.dumps(report, indent=2))

    if worst >= acceptance_threshold:
        raise SystemExit(
            "VARIATIONAL VALIDATION FAILED: "
            f"{worst:.6e} exceeds {acceptance_threshold:.6e}."
        )

    print("VARIATIONAL VALIDATION: PASSED")
    print("All eight derivatives meet the numerical acceptance threshold.")
    print("\nVALIDATION FINISHED.")


if __name__ == "__main__":
    main()
