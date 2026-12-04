from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.time import Time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solar_radar import horizons
from solar_radar.config import AU_KM, FRAME, SECONDS_PER_DAY

BASE = Path.home() / ".cache" / "solar-radar-assist"
DATA = BASE / "historical-backtests"
EPHEM = BASE / "ephemeris"

INPUT = DATA / "apophis_historical_mpec_benchmark_v3.json"
OUTPUT = DATA / "apophis_historical_common_dates_v4.json"
CSV_OUTPUT = DATA / "apophis_historical_common_dates_v4.csv"

PLANET = Path(os.environ.get(
    "SOLAR_RADAR_ASSIST_PLANET_FILE",
    str(EPHEM / "linux_m13000p17000.441"),
)).expanduser()

ASTEROID = Path(os.environ.get(
    "SOLAR_RADAR_ASSIST_ASTEROID_FILE",
    str(EPHEM / "sb441-n16.bsp"),
)).expanduser()

PYTHON = Path(os.environ.get(
    "SOLAR_RADAR_ASSIST_PYTHON",
    str(Path.home() / ".venvs/solar-radar-assist/bin/python"),
)).expanduser()

WORKER = ROOT / "scripts" / "assist_worker.py"

OFFSETS = (0, 7, 30, 90, 180, 365)
OUTPUT_STEP = 0.25


def interpolate(times, positions, velocities, epoch):
    """Cubic Hermite interpolation of an ASSIST trajectory."""
    times = np.asarray(times, dtype=float)
    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)

    if not (
        times.ndim == 1
        and positions.shape == (len(times), 3)
        and velocities.shape == (len(times), 3)
        and len(times) >= 2
        and np.all(np.diff(times) > 0)
    ):
        raise ValueError("Invalid trajectory arrays.")

    if epoch < times[0] - 1e-8 or epoch > times[-1] + 1e-8:
        raise ValueError("Requested epoch is outside the trajectory.")

    nearest = int(np.argmin(np.abs(times - epoch)))
    if abs(times[nearest] - epoch) <= 1e-8:
        return positions[nearest].copy(), velocities[nearest].copy()

    right = int(np.searchsorted(times, epoch))
    left = right - 1

    h = times[right] - times[left]
    u = (epoch - times[left]) / h

    p0, p1 = positions[left], positions[right]
    m0 = h * velocities[left]
    m1 = h * velocities[right]

    c0 = p0
    c1 = m0
    c2 = -3*p0 - 2*m0 + 3*p1 - m1
    c3 = 2*p0 + m0 - 2*p1 + m1

    position = ((c3*u + c2)*u + c1)*u + c0
    velocity = ((3*c3*u + 2*c2)*u + c1) / h

    return position, velocity


def setup_environment():
    for path in (INPUT, PLANET, ASTEROID, PYTHON, WORKER):
        if not path.is_file():
            raise FileNotFoundError(path)

    site = subprocess.check_output(
        [
            str(PYTHON),
            "-c",
            "import sysconfig; print(sysconfig.get_paths()['purelib'])",
        ],
        text=True,
    ).strip()

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        site + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    env["PYTHONPATH"] = (
        str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    )
    env["SOLAR_RADAR_ASSIST_PLANET_FILE"] = str(PLANET)
    env["SOLAR_RADAR_ASSIST_ASTEROID_FILE"] = str(ASTEROID)
    return env


def run_prediction(solution, target_epochs, env, physics):
    start = float(solution["issue_epoch_jd_tdb"])
    final = float(target_epochs[-1])
    horizon = final - start

    if horizon <= 0:
        raise ValueError("Common-date horizon must be positive.")

    state = solution["initial_barycentric_ecliptic_state"]

    payload = {
        "bodies": [{
            "designation": "99942",
            "epoch_jd_tdb": start,
            "position_au": state[:3],
            "velocity_au_per_day": state[3:],
            "frame": FRAME,
        }],
        "state_origin": "barycentric",
        "perturbers": [],
        "horizon_days": horizon,
        "output_step_days": OUTPUT_STEP,
        "ias15_epsilon": 1e-10,
        "physics_model": physics,
        "non_gravitational_parameters": [0.0, 0.0, 0.0],
        "ephemeris_directory": str(EPHEM),
    }

    print(
        f"Propagating {solution['mpec_code']} for "
        f"{horizon:.3f} days..."
    )

    completed = subprocess.run(
        [str(PYTHON), str(WORKER)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        cwd=ROOT,
        env=env,
        timeout=1800,
        check=False,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            (completed.stderr or completed.stdout)[-5000:]
        )

    response = json.loads(completed.stdout)
    trajectory = response["target_trajectories"][0]

    if trajectory["frame"] != FRAME:
        raise ValueError("Trajectory coordinate frame mismatch.")

    return (
        np.asarray(trajectory["times_jd_tdb"], dtype=float),
        np.asarray(trajectory["positions_au"], dtype=float),
        np.asarray(trajectory["velocities_au_per_day"], dtype=float),
    )


def main():
    report = json.loads(INPUT.read_text())
    solutions = report["solutions"]

    if len(solutions) != 3:
        raise ValueError("Expected exactly three historical orbit solutions.")

    env = setup_environment()
    physics = report["physics_model"]

    # Start comparisons on the publication date of the latest MPEC,
    # then compare all historical solutions at these exact epochs.
    common_start = max(
        float(item["issue_epoch_jd_tdb"])
        for item in solutions
    )

    target_epochs = [
        common_start + float(day)
        for day in OFFSETS
    ]

    references = {}
    for epoch in target_epochs:
        result = horizons.get_state_vector("99942", epoch)

        if not result.ok:
            raise RuntimeError(
                f"Horizons failed at {epoch}: {result.message}"
            )

        if result.data.frame != FRAME:
            raise ValueError("Horizons frame mismatch.")

        references[epoch] = {
            "position": np.asarray(
                result.data.position_au,
                dtype=float,
            ),
            "velocity": np.asarray(
                result.data.velocity_au_per_day,
                dtype=float,
            ),
        }

    output = {
        "schema_version": 1,
        "experiment": "historical_mpec_common_calendar_comparison",
        "target": "99942",
        "engine": "ASSIST",
        "physics_model": physics,
        "reference_source": "JPL Horizons modern reconstructed orbit",
        "common_calendar_start_jd_tdb": common_start,
        "common_calendar_start_utc": Time(
            common_start, format="jd", scale="tdb"
        ).utc.isot,
        "checkpoint_offsets_days": list(OFFSETS),
        "methodology": (
            "All three historical MPEC solutions are propagated from "
            "their V3 ASSIST-backward-reconstructed barycentric states. "
            "Errors are compared against Horizons at identical absolute "
            "epochs, not identical days-after-publication."
        ),
        "limitations": [
            "Retrospective comparison against modern Horizons, not an "
            "independent blind astrometric validation.",
            "The historical solutions have different publication dates "
            "and therefore different prediction ages at each common epoch.",
            "Historical non-gravitational parameters are set to zero.",
        ],
        "solutions": [],
    }

    rows = []

    for solution in solutions:
        times, positions, velocities = run_prediction(
            solution, target_epochs, env, physics
        )

        comparisons = []

        for offset, epoch in zip(OFFSETS, target_epochs):
            predicted_position, predicted_velocity = interpolate(
                times, positions, velocities, epoch
            )

            reference = references[epoch]

            position_error = float(
                np.linalg.norm(
                    predicted_position - reference["position"]
                ) * AU_KM
            )

            velocity_error = float(
                np.linalg.norm(
                    predicted_velocity - reference["velocity"]
                ) * AU_KM / SECONDS_PER_DAY
            )

            age = epoch - float(solution["issue_epoch_jd_tdb"])

            item = {
                "common_epoch_jd_tdb": epoch,
                "common_epoch_utc": Time(
                    epoch, format="jd", scale="tdb"
                ).utc.isot,
                "offset_from_common_start_days": float(offset),
                "forecast_age_since_mpec_publication_days": age,
                "position_error_km": position_error,
                "velocity_error_km_s": velocity_error,
            }
            comparisons.append(item)

            rows.append({
                "mpec_code": solution["mpec_code"],
                "publication_utc": solution["issue_datetime_utc"],
                **item,
            })

        output["solutions"].append({
            "mpec_code": solution["mpec_code"],
            "publication_utc": solution["issue_datetime_utc"],
            "forecast_age_at_common_start_days": (
                common_start - float(solution["issue_epoch_jd_tdb"])
            ),
            "comparisons": comparisons,
        })

    OUTPUT.write_text(json.dumps(output, indent=2), encoding="utf-8")

    with CSV_OUTPUT.open("w", newline="", encoding="utf-8") as file:
        fields = list(rows[0].keys())
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("\n========== COMMON-CALENDAR RESULTS ==========")
    print(
        f"{'MPEC':<10} {'Date offset':>12} "
        f"{'Forecast age':>14} {'Position error [km]':>22}"
    )

    for solution in output["solutions"]:
        for item in solution["comparisons"]:
            print(
                f"{solution['mpec_code']:<10} "
                f"{item['offset_from_common_start_days']:>12.0f} "
                f"{item['forecast_age_since_mpec_publication_days']:>14.2f} "
                f"{item['position_error_km']:>22,.3f}"
            )

    print("\nJSON:", OUTPUT)
    print("CSV:", CSV_OUTPUT)
    print("COMMON-CALENDAR COMPARISON COMPLETE.")


if __name__ == "__main__":
    main()
