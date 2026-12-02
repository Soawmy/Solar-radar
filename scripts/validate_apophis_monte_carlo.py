"""Compare ASSIST variational covariance against independent Monte Carlo runs."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import assist
import numpy as np
import rebound

from solar_radar.coordinates import (
    ecliptic_to_equatorial,
    equatorial_to_ecliptic,
)
from solar_radar.monte_carlo import correlated_normal_samples
from solar_radar.uncertainty import orbital_elements_to_cartesian

BASE = Path.home() / ".cache" / "solar-radar-assist"
SBDB_PATH = BASE / "sbdb" / "99942_covariance.json"
LINEAR_PATH = BASE / "apophis_uncertainty_90d.json"

AU_KM = 149597870.700

PARAMETERS = ("e", "q", "tp", "node", "peri", "i", "A1", "A2")
CHECKPOINT_DAYS = (0, 30, 60, 90)
SAMPLE_COUNT = int(os.environ.get("SOLAR_RADAR_MC_SAMPLES", "512"))
SEED = 20261203


def covariance_diagnostics(empirical, predicted):
    empirical = 0.5 * (empirical + empirical.T)
    predicted = 0.5 * (predicted + predicted.T)

    empirical_eigenvalues = np.linalg.eigvalsh(empirical)[::-1]
    predicted_eigenvalues = np.linalg.eigvalsh(predicted)[::-1]

    empirical_eigenvalues = np.clip(empirical_eigenvalues, 0.0, None)
    predicted_eigenvalues = np.clip(predicted_eigenvalues, 0.0, None)

    # Covariance matrices are in AU^2. Convert standard deviations to km.
    empirical_axes_km = np.sqrt(empirical_eigenvalues) * AU_KM
    predicted_axes_km = np.sqrt(predicted_eigenvalues) * AU_KM

    ratios = np.divide(
        empirical_axes_km,
        predicted_axes_km,
        out=np.full_like(empirical_axes_km, np.nan),
        where=predicted_axes_km > 0,
    )

    relative_frobenius = float(
        np.linalg.norm(empirical - predicted)
        / max(np.linalg.norm(predicted), 1e-30)
    )

    return {
        "empirical_principal_axes_1sigma_km": empirical_axes_km.tolist(),
        "predicted_principal_axes_1sigma_km": predicted_axes_km.tolist(),
        "empirical_to_predicted_axis_ratios": ratios.tolist(),
        "relative_frobenius_difference": relative_frobenius,
    }


def main():
    if not SBDB_PATH.is_file():
        raise FileNotFoundError(SBDB_PATH)

    if not LINEAR_PATH.is_file():
        raise FileNotFoundError(LINEAR_PATH)

    sbdb = json.loads(SBDB_PATH.read_text())
    linear = json.loads(LINEAR_PATH.read_text())

    if tuple(sbdb["labels"]) != PARAMETERS:
        raise ValueError("Unexpected Apophis covariance parameter labels.")

    covariance_epoch = float(sbdb["covariance_epoch_jd_tdb"])
    elements_epoch = float(sbdb["elements_epoch_jd_tdb"])

    if abs(covariance_epoch - elements_epoch) > 1e-9:
        raise ValueError("Elements and covariance epochs do not match.")

    elements = {
        item["name"]: float(item["value"])
        for item in sbdb["elements"]
    }

    model_parameters = {
        item["name"]: item
        for item in sbdb["model_parameters"]
    }

    mean = np.array([
        elements[name] if name in elements
        else float(model_parameters[name]["value"])
        for name in PARAMETERS
    ])

    covariance = np.asarray(sbdb["covariance_matrix"], dtype=float)

    samples = correlated_normal_samples(
        mean,
        covariance,
        SAMPLE_COUNT,
        seed=SEED,
    )

    for sample in samples:
        if not (0.0 <= sample[0] < 1.0) or sample[1] <= 0.0:
            raise ValueError("A Monte Carlo sample produced invalid orbital elements.")

    print("ASSIST:", assist.__version__)
    print("REBOUND:", rebound.__version__)
    print("Target: Apophis (99942)")
    print("Covariance epoch:", covariance_epoch)
    print("Number of independent samples:", SAMPLE_COUNT)
    print("Sampling: independent multivariate Gaussian")
    print("Random seed:", SEED)

    ephem_dir = BASE / "ephemeris"
    planet_file = Path(
        os.environ.get(
            "SOLAR_RADAR_ASSIST_PLANET_FILE",
            ephem_dir / "linux_m13000p17000.441",
        )
    ).expanduser()
    asteroid_file = ephem_dir / "sb441-n16.bsp"

    if not planet_file.is_file():
        raise FileNotFoundError(planet_file)

    if not asteroid_file.is_file():
        raise FileNotFoundError(asteroid_file)

    ephem = assist.Ephem(str(planet_file), str(asteroid_file))

    linear_results = linear["results"]
    first_epoch = float(linear_results[0]["epoch_jd_tdb"])

    chosen = []

    for day in CHECKPOINT_DAYS:
        target = first_epoch + day
        nearest = min(
            linear_results,
            key=lambda item: abs(float(item["epoch_jd_tdb"]) - target),
        )

        actual_day = float(nearest["epoch_jd_tdb"]) - first_epoch

        if abs(actual_day - day) > 1e-7:
            raise ValueError(f"No linear covariance checkpoint at day {day}.")

        chosen.append(nearest)

    target_epochs = [float(item["epoch_jd_tdb"]) for item in chosen]
    relative_times = [epoch - ephem.jd_ref for epoch in target_epochs]

    positions = [
        np.empty((SAMPLE_COUNT, 3), dtype=float)
        for _ in CHECKPOINT_DAYS
    ]

    t0 = covariance_epoch - ephem.jd_ref
    start = time.monotonic()

    print("\nStarting independent ASSIST ensemble integrations...")

    for sample_index, sample in enumerate(samples):
        sample_elements = dict(zip(PARAMETERS[:6], sample[:6]))
        a1, a2 = float(sample[6]), float(sample[7])

        initial_helio = orbital_elements_to_cartesian(
            sample_elements,
            covariance_epoch,
        )

        initial_equatorial = np.concatenate((
            ecliptic_to_equatorial(initial_helio[:3]),
            ecliptic_to_equatorial(initial_helio[3:]),
        ))

        sun = ephem.get_particle("sun", t0)

        sim = rebound.Simulation()
        sim.t = t0
        sim.add(
            x=sun.x + initial_equatorial[0],
            y=sun.y + initial_equatorial[1],
            z=sun.z + initial_equatorial[2],
            vx=sun.vx + initial_equatorial[3],
            vy=sun.vy + initial_equatorial[4],
            vz=sun.vz + initial_equatorial[5],
            m=0.0,
        )

        sim.ri_ias15.min_dt = 0.001
        sim.ri_ias15.epsilon = 1e-10

        extras = assist.Extras(sim, ephem)
        extras.gr_eih_sources = 11
        extras.particle_params = np.array([a1, a2, 0.0])

        for checkpoint_index, relative_time in enumerate(relative_times):
            extras.integrate_or_interpolate(relative_time)

            p = sim.particles[0]

            position_ecliptic = equatorial_to_ecliptic(
                (p.x, p.y, p.z)
            )

            positions[checkpoint_index][sample_index] = position_ecliptic

        extras.detach(sim)

        if not all(np.all(np.isfinite(values)) for values in positions):
            raise RuntimeError(f"Non-finite Monte Carlo output at sample {sample_index}.")

        if (sample_index + 1) % 32 == 0 or sample_index + 1 == SAMPLE_COUNT:
            elapsed = time.monotonic() - start
            print(
                f"Completed {sample_index + 1}/{SAMPLE_COUNT} "
                f"({elapsed:.1f} seconds)",
                flush=True,
            )

    reports = []

    print("\n========== MONTE CARLO VS VARIATIONAL COVARIANCE ==========")

    for index, day in enumerate(CHECKPOINT_DAYS):
        empirical = np.cov(
            positions[index],
            rowvar=False,
            ddof=1,
        )

        predicted_state_covariance = np.asarray(
            chosen[index]["state_covariance"],
            dtype=float,
        )

        if predicted_state_covariance.shape != (6, 6):
            raise ValueError("Linear state covariance must be 6x6.")

        predicted_position_covariance = predicted_state_covariance[:3, :3]

        diagnostics = covariance_diagnostics(
            empirical,
            predicted_position_covariance,
        )

        report = {
            "day": day,
            "sample_count": SAMPLE_COUNT,
            "empirical_position_covariance_au2": empirical.tolist(),
            "predicted_position_covariance_au2": (
                predicted_position_covariance.tolist()
            ),
            **diagnostics,
        }

        reports.append(report)

        ratios = diagnostics["empirical_to_predicted_axis_ratios"]

        print(f"\nDay {day}")
        print(
            "Empirical 1-sigma axes (km):",
            np.round(diagnostics["empirical_principal_axes_1sigma_km"], 6),
        )
        print(
            "Variational 1-sigma axes (km):",
            np.round(diagnostics["predicted_principal_axes_1sigma_km"], 6),
        )
        print("Axis ratios:", np.round(ratios, 4))
        print(
            "Relative covariance difference:",
            f"{diagnostics['relative_frobenius_difference']:.4%}",
        )

    worst_ratio = max(
        abs(ratio - 1.0)
        for report in reports
        for ratio in report["empirical_to_predicted_axis_ratios"]
    )

    worst_frobenius = max(
        report["relative_frobenius_difference"]
        for report in reports
    )

    screening_passed = (
        worst_ratio <= 0.30
        and worst_frobenius <= 0.40
    )

    report = {
        "target": "99942",
        "seed": SEED,
        "sample_count": SAMPLE_COUNT,
        "sampling_method": "independent_multivariate_gaussian",
        "covariance_epoch_jd_tdb": covariance_epoch,
        "planetary_ephemeris": str(planet_file),
        "small_body_ephemeris": str(asteroid_file),
        "checkpoints": reports,
        "worst_principal_axis_ratio_deviation": worst_ratio,
        "worst_relative_covariance_difference": worst_frobenius,
        "screening_thresholds": {
            "principal_axis_ratio_deviation": 0.30,
            "relative_covariance_difference": 0.40,
        },
        "screening_passed": screening_passed,
    }

    output = BASE / f"apophis_monte_carlo_validation_{SAMPLE_COUNT}_independent.json"
    output.write_text(json.dumps(report, indent=2))
    (BASE / "apophis_monte_carlo_validation.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\nWorst principal-axis ratio deviation:", f"{worst_ratio:.2%}")
    print("Worst covariance difference:", f"{worst_frobenius:.2%}")
    print("Preliminary screening:", "PASSED" if screening_passed else "REVIEW")
    print("Saved:", output)
    print("\nMONTE CARLO VALIDATION FINISHED.")


if __name__ == "__main__":
    main()
