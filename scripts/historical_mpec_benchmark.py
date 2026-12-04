"""Historical MPEC forecast benchmark against modern JPL Horizons states.

Each prediction starts at the MPEC publication time, not the later
Keplerian element-reference epoch. The historical orbit is evaluated
backward from its published element epoch to publication time.
"""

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

from solar_radar import horizons  # noqa: E402
from solar_radar.config import AU_KM, FRAME, SECONDS_PER_DAY  # noqa: E402
from solar_radar.historical_orbits import parse_mpec_orbit_file  # noqa: E402

BASE = Path.home() / ".cache" / "solar-radar-assist"
HISTORICAL_DIR = BASE / "historical-backtests"
EPHEM_DIR = Path(
    os.environ.get(
        "SOLAR_RADAR_ASSIST_EPHEMERIS_DIR",
        str(BASE / "ephemeris"),
    )
).expanduser()

PLANET_FILE = Path(
    os.environ.get(
        "SOLAR_RADAR_ASSIST_PLANET_FILE",
        str(EPHEM_DIR / "linux_m13000p17000.441"),
    )
).expanduser()

ASTEROID_FILE = Path(
    os.environ.get(
        "SOLAR_RADAR_ASSIST_ASTEROID_FILE",
        str(EPHEM_DIR / "sb441-n16.bsp"),
    )
).expanduser()

ASSIST_PYTHON = Path(
    os.environ.get(
        "SOLAR_RADAR_ASSIST_PYTHON",
        str(Path.home() / ".venvs" / "solar-radar-assist" / "bin" / "python"),
    )
).expanduser()

WORKER = ROOT / "scripts" / "assist_worker.py"

REPORT_JSON = HISTORICAL_DIR / "apophis_historical_mpec_benchmark.json"
REPORT_CSV = HISTORICAL_DIR / "apophis_historical_mpec_benchmark.csv"

MPEC_FILES = ("K04Y25.txt", "K04Y60.txt", "K04Y70.txt")
CHECKPOINT_DAYS = (0, 7, 30, 90, 180, 365)
HORIZON_DAYS = 365.0
OUTPUT_STEP_DAYS = 1.0
PHYSICS_MODEL = os.environ.get(
    "SOLAR_RADAR_ASSIST_PHYSICS_MODEL",
    "gr_full",
).strip().lower()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


def build_worker_environment() -> dict:
    require_file(ASSIST_PYTHON)
    require_file(WORKER)
    require_file(PLANET_FILE)
    require_file(ASTEROID_FILE)

    site_packages = subprocess.check_output(
        [
            str(ASSIST_PYTHON),
            "-c",
            "import sysconfig; print(sysconfig.get_paths()['purelib'])",
        ],
        text=True,
    ).strip()

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        site_packages
        + os.pathsep
        + env.get("LD_LIBRARY_PATH", "")
    )
    env["PYTHONPATH"] = (
        str(ROOT)
        + os.pathsep
        + env.get("PYTHONPATH", "")
    )
    env["SOLAR_RADAR_ASSIST_PLANET_FILE"] = str(PLANET_FILE)
    env["SOLAR_RADAR_ASSIST_ASTEROID_FILE"] = str(ASTEROID_FILE)
    return env


def run_one_historical_forecast(orbit, env: dict) -> dict:
    # The elements were published before their stated reference epoch.
    # Evaluate their Keplerian orbit at the exact MPEC publication time.
    start_epoch = orbit.issue_epoch_tdb_jd
    initial_state = orbit.heliocentric_state_ecliptic(start_epoch)

    request = {
        "bodies": [
            {
                "designation": "99942",
                "epoch_jd_tdb": start_epoch,
                "position_au": initial_state[:3].tolist(),
                "velocity_au_per_day": initial_state[3:].tolist(),
                "frame": FRAME,
            }
        ],
        "state_origin": "heliocentric",
        "perturbers": [],
        "horizon_days": HORIZON_DAYS,
        "output_step_days": OUTPUT_STEP_DAYS,
        "ias15_epsilon": 1e-10,
        "physics_model": PHYSICS_MODEL,
        "non_gravitational_parameters": [0.0, 0.0, 0.0],
        "ephemeris_directory": str(EPHEM_DIR),
    }

    print(
        f"\nRunning {orbit.mpec_code}: "
        f"publication {orbit.issue_datetime_utc.isoformat()}"
    )
    print(f"  Element epoch TT: {orbit.epoch_tt_jd}")
    print(f"  Forecast start JD TDB: {start_epoch:.9f}")
    print(
        "  Days from publication to element epoch:",
        f"{orbit.epoch_tdb_jd - start_epoch:.6f}",
    )

    completed = subprocess.run(
        [str(ASSIST_PYTHON), str(WORKER)],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        cwd=ROOT,
        env=env,
        timeout=1800,
        check=False,
    )

    if completed.returncode != 0:
        details = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"{orbit.mpec_code} ASSIST worker failed: {details[-5000:]}"
        )

    try:
        response = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"{orbit.mpec_code} worker returned invalid JSON."
        ) from exc

    targets = response.get("target_trajectories")
    if not isinstance(targets, list) or len(targets) != 1:
        raise ValueError(
            f"{orbit.mpec_code}: expected exactly one trajectory."
        )

    trajectory = targets[0]
    times = np.asarray(trajectory["times_jd_tdb"], dtype=float)
    positions = np.asarray(trajectory["positions_au"], dtype=float)
    velocities = np.asarray(
        trajectory["velocities_au_per_day"],
        dtype=float,
    )

    if positions.shape != (len(times), 3):
        raise ValueError("Historical trajectory position shape is invalid.")
    if velocities.shape != (len(times), 3):
        raise ValueError("Historical trajectory velocity shape is invalid.")
    if (
        not np.isfinite(times).all()
        or not np.isfinite(positions).all()
        or not np.isfinite(velocities).all()
    ):
        raise ValueError("Historical trajectory contains non-finite values.")
    if trajectory.get("frame") != FRAME:
        raise ValueError("Historical trajectory has the wrong frame.")

    comparisons = []

    for day in CHECKPOINT_DAYS:
        target_epoch = start_epoch + float(day)
        nearest = int(np.argmin(np.abs(times - target_epoch)))

        if abs(float(times[nearest]) - target_epoch) > 1e-7:
            raise ValueError(
                f"Missing exact trajectory sample at +{day} days."
            )

        print(f"  Retrieving Horizons reference at +{day} days...")
        reference_result = horizons.get_state_vector(
            "99942",
            target_epoch,
        )

        if not reference_result.ok:
            raise RuntimeError(
                f"Horizons failed at +{day} days for {orbit.mpec_code}: "
                f"{reference_result.message}"
            )

        reference = reference_result.data
        if reference.frame != FRAME:
            raise ValueError("Horizons and ASSIST coordinate frames differ.")

        reference_position = np.asarray(
            reference.position_au,
            dtype=float,
        )
        reference_velocity = np.asarray(
            reference.velocity_au_per_day,
            dtype=float,
        )

        position_error_km = float(
            np.linalg.norm(
                positions[nearest] - reference_position
            ) * AU_KM
        )

        velocity_error_km_s = float(
            np.linalg.norm(
                velocities[nearest] - reference_velocity
            ) * AU_KM / SECONDS_PER_DAY
        )

        comparisons.append({
            "days_after_publication": float(day),
            "epoch_jd_tdb": float(target_epoch),
            "position_error_km": position_error_km,
            "velocity_error_km_s": velocity_error_km_s,
            "predicted_position_au": positions[nearest].tolist(),
            "reference_position_au": reference_position.tolist(),
        })

    return {
        "mpec_code": orbit.mpec_code,
        "designation": orbit.designation,
        "issue_datetime_utc": orbit.issue_datetime_utc.isoformat(),
        "issue_epoch_jd_tdb": start_epoch,
        "element_epoch_tt_jd": orbit.epoch_tt_jd,
        "element_epoch_tdb_jd": orbit.epoch_tdb_jd,
        "days_from_publication_to_element_epoch": (
            orbit.epoch_tdb_jd - start_epoch
        ),
        "mean_anomaly_deg": orbit.mean_anomaly_deg,
        "published_mean_motion_deg_day": orbit.mean_motion_deg_day,
        "kepler_mean_motion_deg_day": orbit.kepler_mean_motion_deg_day,
        "mean_motion_difference_deg_day": (
            orbit.mean_motion_difference_deg_day
        ),
        "semimajor_axis_au": orbit.semimajor_axis_au,
        "eccentricity": orbit.eccentricity,
        "argument_perihelion_deg": orbit.argument_perihelion_deg,
        "ascending_node_deg": orbit.ascending_node_deg,
        "inclination_deg": orbit.inclination_deg,
        "initial_heliocentric_ecliptic_state": initial_state.tolist(),
        "non_gravitational_parameters": [0.0, 0.0, 0.0],
        "comparisons": comparisons,
    }


def main() -> None:
    if PHYSICS_MODEL not in {"newtonian", "gr_full"}:
        raise ValueError("Physics model must be newtonian or gr_full.")

    HISTORICAL_DIR.mkdir(parents=True, exist_ok=True)

    print("Historical Apophis MPEC forecast benchmark")
    print("Engine: ASSIST")
    print("Physics:", PHYSICS_MODEL)
    print("Planetary ephemeris:", PLANET_FILE)
    print("Small-body ephemeris:", ASTEROID_FILE)
    print("Checkpoints after publication:", CHECKPOINT_DAYS)

    env = build_worker_environment()
    report = {
        "schema_version": 2,
        "experiment": "historical_mpec_forecast_from_publication_time",
        "target": "99942",
        "engine": "ASSIST",
        "physics_model": PHYSICS_MODEL,
        "planetary_ephemeris": str(PLANET_FILE),
        "small_body_ephemeris": str(ASTEROID_FILE),
        "integrator": "IAS15",
        "ias15_epsilon": 1e-10,
        "reference_source": "JPL Horizons current reconstructed orbit",
        "checkpoint_days_after_publication": list(CHECKPOINT_DAYS),
        "horizon_days": HORIZON_DAYS,
        "methodology": (
            "For each MPEC, the historical heliocentric ecliptic orbital "
            "elements are evaluated at the publication timestamp. The "
            "resulting state is converted to barycentric equatorial input "
            "using the Sun's barycentric state from the chosen ASSIST "
            "ephemeris, then propagated forward independently. Prediction "
            "states are compared at matching epochs with modern JPL "
            "Horizons states."
        ),
        "limitations": [
            "Retrospective historical orbit-solution comparison, not a "
            "strict blind fit to raw astrometric observations.",
            "Horizons references represent modern orbital knowledge.",
            "The historical MPC element solutions do not provide full "
            "covariance matrices in these circulars.",
            "The state before the MPEC element epoch is reconstructed "
            "with two-body Keplerian propagation using the published "
            "elements and the project's solar GM.",
            "Modern DE441 planetary and asteroid ephemerides are used "
            "for all historical forecasts.",
            "Marsden A1/A2/A3 parameters are zero because they were not "
            "available in the extracted historical MPEC solutions.",
        ],
        "solutions": [],
    }

    for filename in MPEC_FILES:
        path = HISTORICAL_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Archived MPEC text is missing: {path}"
            )

        orbit = parse_mpec_orbit_file(path)
        result = run_one_historical_forecast(orbit, env)
        report["solutions"].append(result)

    REPORT_JSON.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    with REPORT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        fields = [
            "mpec_code",
            "issue_datetime_utc",
            "days_after_publication",
            "position_error_km",
            "velocity_error_km_s",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for solution in report["solutions"]:
            for comparison in solution["comparisons"]:
                writer.writerow({
                    "mpec_code": solution["mpec_code"],
                    "issue_datetime_utc": solution["issue_datetime_utc"],
                    **{
                        key: comparison[key]
                        for key in fields[2:]
                    },
                })

    print("\n========== HISTORICAL FORECAST RESULTS ==========")
    print(
        f"{'MPEC':<10} {'Day':>5} "
        f"{'Position error [km]':>22} "
        f"{'Velocity error [km/s]':>23}"
    )

    for solution in report["solutions"]:
        for item in solution["comparisons"]:
            print(
                f"{solution['mpec_code']:<10} "
                f"{item['days_after_publication']:>5.0f} "
                f"{item['position_error_km']:>22.6f} "
                f"{item['velocity_error_km_s']:>23.9f}"
            )

    print("\nSaved JSON:", REPORT_JSON)
    print("Saved CSV:", REPORT_CSV)
    print("HISTORICAL FORECAST BENCHMARK COMPLETE.")


if __name__ == "__main__":
    main()
