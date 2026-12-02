"""Reproducible Apophis benchmarks using ASSIST's interpolation API."""

import json
import math
from pathlib import Path

import assist
import numpy as np
import rebound

from solar_radar.coordinates import (
    ecliptic_to_equatorial,
    equatorial_to_ecliptic,
)

BASE = Path.home() / ".cache" / "solar-radar-assist"
EPHEM_DIR = BASE / "ephemeris"
AU_KM = 149597870.700
SECONDS_PER_DAY = 86400.0

A1 = 5.0e-13
A2 = -2.901766637153165e-14
A3 = 0.0


def load_ephemeris():
    planets = EPHEM_DIR / "linux_p1550p2650.440"
    asteroids = EPHEM_DIR / "sb441-n16.bsp"

    for path in (planets, asteroids):
        if not path.is_file():
            raise FileNotFoundError(f"Missing ephemeris: {path}")

    return assist.Ephem(str(planets), str(asteroids))


def attach_assist(sim, ephem, parameters):
    extras = assist.Extras(sim, ephem)
    extras.gr_eih_sources = 11
    extras.particle_params = np.asarray(parameters, dtype=float)
    return extras


def run_official_apophis_example(ephem):
    """Reproduce the official ASSIST Apophis example."""
    jd_initial = 2462138.5359989386
    jd_final = 2462503.0372426095

    t_initial = jd_initial - ephem.jd_ref
    t_final = jd_final - ephem.jd_ref

    initial_helio = rebound.Particle(
        x=-5.5946538550488512e-01,
        y=8.5647564757574512e-01,
        z=3.0415066217102493e-01,
        vx=-1.3818324735921638e-02,
        vy=-6.0088275597939191e-03,
        vz=-2.5805044631309632e-03,
    )

    final_helio_jpl = rebound.Particle(
        x=1.7028330901729331e-02,
        y=1.2193934090901304e+00,
        z=4.7823589236374386e-01,
        vx=-1.3536187639388663e-02,
        vy=5.3200999989786943e-04,
        vz=-1.6648346717629861e-05,
    )

    initial_bary = initial_helio + ephem.get_particle("sun", t_initial)
    final_bary_jpl = final_helio_jpl + ephem.get_particle("sun", t_final)

    sim = rebound.Simulation()
    sim.add(initial_bary)
    sim.t = t_initial
    sim.ri_ias15.min_dt = 0.001

    extras = attach_assist(
        sim,
        ephem,
        [4.999999873689e-13, -2.901085508711e-14, 0.0],
    )

    times = np.linspace(t_initial, t_final, 10000, endpoint=True)
    sampled_positions = []

    for target in times:
        # This is the documented API used by ASSIST's Apophis example.
        extras.integrate_or_interpolate(float(target))
        p = sim.particles[0]
        sampled_positions.append([p.x, p.y, p.z])

    final_position = np.asarray(sampled_positions[-1])
    expected_position = np.array([
        final_bary_jpl.x,
        final_bary_jpl.y,
        final_bary_jpl.z,
    ])

    error_m = float(
        np.linalg.norm(final_position - expected_position) * AU_KM * 1000
    )

    if not math.isfinite(error_m):
        raise RuntimeError("Official Apophis benchmark returned a non-finite error.")

    # The documentation states that the discrepancy is below 250 metres.
    if error_m >= 250.0:
        raise AssertionError(
            f"Official Apophis benchmark exceeded 250 m: {error_m:.6f} m"
        )

    extras.detach(sim)

    return {
        "duration_days": jd_final - jd_initial,
        "samples": len(times),
        "sampling_method": "extras.integrate_or_interpolate",
        "position_error_m": error_m,
        "documented_acceptance_limit_m": 250.0,
        "passed": True,
    }


def run_solar_radar_apophis_90d(ephem):
    """Compare the ASSIST trajectory with the saved Horizons checkpoints."""
    reference_path = BASE / "apophis_90d_reference.json"

    if not reference_path.is_file():
        raise FileNotFoundError(f"Missing JPL reference: {reference_path}")

    reference = json.loads(reference_path.read_text())
    initial = reference["initial"]

    position_eq = ecliptic_to_equatorial(initial["position"])
    velocity_eq = ecliptic_to_equatorial(initial["velocity"])

    t_initial = float(initial["epoch"]) - ephem.jd_ref

    sim = rebound.Simulation()
    sim.add(
        x=position_eq[0],
        y=position_eq[1],
        z=position_eq[2],
        vx=velocity_eq[0],
        vy=velocity_eq[1],
        vz=velocity_eq[2],
    )
    sim.t = t_initial
    sim.ri_ias15.min_dt = 0.001

    extras = attach_assist(sim, ephem, [A1, A2, A3])
    results = []

    for checkpoint in reference["checkpoints"]:
        target = float(checkpoint["epoch"]) - ephem.jd_ref

        extras.integrate_or_interpolate(target)
        p = sim.particles[0]

        predicted_position = equatorial_to_ecliptic((p.x, p.y, p.z))
        predicted_velocity = equatorial_to_ecliptic((p.vx, p.vy, p.vz))

        position_error = (
            np.linalg.norm(
                np.asarray(predicted_position) -
                np.asarray(checkpoint["position"])
            ) * AU_KM
        )

        velocity_error = (
            np.linalg.norm(
                np.asarray(predicted_velocity) -
                np.asarray(checkpoint["velocity"])
            ) * AU_KM / SECONDS_PER_DAY
        )

        if not np.isfinite(position_error) or not np.isfinite(velocity_error):
            raise RuntimeError(f"Non-finite result at day {checkpoint['day']}.")

        results.append({
            "day": checkpoint["day"],
            "position_error_km": float(position_error),
            "velocity_error_km_s": float(velocity_error),
        })

    extras.detach(sim)

    errors = [item["position_error_km"] for item in results]

    return {
        "target": "99942",
        "duration_days": 90,
        "sampling_method": "extras.integrate_or_interpolate",
        "forces": [
            "SUN", "PLANETS", "ASTEROIDS", "NON_GRAVITATIONAL",
            "EARTH_HARMONICS", "SUN_HARMONICS", "GR_EIH",
        ],
        "a1_au_day2": A1,
        "a2_au_day2": A2,
        "checkpoints": results,
        "max_position_error_km": max(errors),
        "mean_position_error_km": float(np.mean(errors)),
    }


def main():
    print("=" * 65)
    print("SOLAR RADAR / ASSIST BENCHMARK")
    print("=" * 65)
    print("ASSIST:", assist.__version__)
    print("REBOUND:", rebound.__version__)

    ephem = load_ephemeris()

    print("\nTEST 1: Official one-year Apophis example")
    official = run_official_apophis_example(ephem)
    print(f"Position discrepancy: {official['position_error_m']:.6f} m")
    print("Documented acceptance limit: < 250 m")
    print("Result: PASSED")

    print("\nTEST 2: Solar Radar 90-day Apophis benchmark")
    current = run_solar_radar_apophis_90d(ephem)

    for item in current["checkpoints"]:
        print(
            f"Day {item['day']:3}: "
            f"{item['position_error_km'] * 1000:12.6f} m | "
            f"{item['velocity_error_km_s']:.6e} km/s"
        )

    print(
        "\nMaximum discrepancy:",
        f"{current['max_position_error_km'] * 1000:.6f} m",
    )
    print(
        "Mean discrepancy:",
        f"{current['mean_position_error_km'] * 1000:.6f} m",
    )

    output = BASE / "apophis_validated_benchmark.json"
    output.write_text(json.dumps({
        "assist_version": assist.__version__,
        "rebound_version": rebound.__version__,
        "official_reference": official,
        "solar_radar_90d": current,
    }, indent=2))

    print("\nSaved:", output)
    print("ALL BENCHMARK CHECKS PASSED.")


if __name__ == "__main__":
    main()
