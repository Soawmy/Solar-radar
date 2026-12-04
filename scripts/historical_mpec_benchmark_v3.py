"""Historical MPEC benchmark using full-force ASSIST backward initialization."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solar_radar import horizons
from solar_radar.config import AU_KM, FRAME, SECONDS_PER_DAY
from solar_radar.historical_orbits import parse_mpec_orbit_file

BASE = Path.home() / ".cache" / "solar-radar-assist"
DATA = BASE / "historical-backtests"
EPHEM = BASE / "ephemeris"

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

BACKWARD_WORKER = ROOT / "scripts" / "historical_backward_worker.py"
FORWARD_WORKER = ROOT / "scripts" / "assist_worker.py"

MPEC_FILES = ("K04Y25.txt", "K04Y60.txt", "K04Y70.txt")
CHECKPOINTS = (0, 7, 30, 90, 180, 365)
HORIZON = 365.0
STEP = 1.0

PHYSICS = os.environ.get(
    "SOLAR_RADAR_ASSIST_PHYSICS_MODEL",
    "gr_full",
).strip().lower()

REPORT_JSON = DATA / "apophis_historical_mpec_benchmark_v3.json"
REPORT_CSV = DATA / "apophis_historical_mpec_benchmark_v3.csv"
V2_REPORT = DATA / "apophis_historical_mpec_benchmark.json"


def require_files() -> None:
    for path in (
        PLANET,
        ASTEROID,
        PYTHON,
        BACKWARD_WORKER,
        FORWARD_WORKER,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required file missing: {path}")

    if PHYSICS not in {"newtonian", "gr_full"}:
        raise ValueError("Physics must be 'newtonian' or 'gr_full'.")


def worker_environment() -> dict:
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


def run_worker(worker: Path, payload: dict, env: dict) -> dict:
    completed = subprocess.run(
        [str(PYTHON), str(worker)],
        input=json.dumps(payload),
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
            f"{worker.name} failed with code {completed.returncode}: "
            f"{details[-5000:]}"
        )

    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"{worker.name} returned invalid JSON."
        ) from exc


def backward_state(orbit, env: dict) -> tuple[np.ndarray, dict]:
    """Start at MPC element epoch; integrate backward with ASSIST."""
    element_state = orbit.heliocentric_state_ecliptic(
        orbit.epoch_tdb_jd
    )

    # Retain this two-body state for a direct diagnostic comparison.
    two_body_state = orbit.heliocentric_state_ecliptic(
        orbit.issue_epoch_tdb_jd
    )

    payload = {
        "initial_epoch_jd_tdb": orbit.epoch_tdb_jd,
        "target_epoch_jd_tdb": orbit.issue_epoch_tdb_jd,
        "initial_heliocentric_ecliptic_state": element_state.tolist(),
        "two_body_heliocentric_ecliptic_state": two_body_state.tolist(),
        "planet_file": str(PLANET),
        "asteroid_file": str(ASTEROID),
        "physics_model": PHYSICS,
    }

    print(
        f"  Backward ASSIST: JD {orbit.epoch_tdb_jd:.9f} "
        f"-> {orbit.issue_epoch_tdb_jd:.9f}"
    )

    result = run_worker(BACKWARD_WORKER, payload, env)

    position = np.asarray(
        result["backward_barycentric_ecliptic_position_au"],
        dtype=float,
    )
    velocity = np.asarray(
        result["backward_barycentric_ecliptic_velocity_au_day"],
        dtype=float,
    )
    state = np.concatenate((position, velocity))

    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("Backward ASSIST returned an invalid state.")

    return state, result


def horizons_state(epoch: float) -> dict:
    result = horizons.get_state_vector("99942", epoch)

    if not result.ok:
        raise RuntimeError(
            f"Horizons failed at JD {epoch:.9f}: {result.message}"
        )

    state = result.data

    if state.frame != FRAME:
        raise ValueError(
            f"Horizons frame mismatch: {state.frame!r}"
        )

    return {
        "position": np.asarray(state.position_au, dtype=float),
        "velocity": np.asarray(state.velocity_au_per_day, dtype=float),
        "epoch": float(state.epoch_jd_tdb),
    }


def compare_forward(orbit, state: np.ndarray, env: dict) -> list[dict]:
    """Propagate the backward-reconstructed barycentric state forward."""
    start = orbit.issue_epoch_tdb_jd

    payload = {
        "bodies": [{
            "designation": "99942",
            "epoch_jd_tdb": start,
            "position_au": state[:3].tolist(),
            "velocity_au_per_day": state[3:].tolist(),
            "frame": FRAME,
        }],
        "state_origin": "barycentric",
        "perturbers": [],
        "horizon_days": HORIZON,
        "output_step_days": STEP,
        "ias15_epsilon": 1e-10,
        "physics_model": PHYSICS,
        "non_gravitational_parameters": [0.0, 0.0, 0.0],
        "ephemeris_directory": str(EPHEM),
    }

    print("  Forward ASSIST: 365 days")
    result = run_worker(FORWARD_WORKER, payload, env)

    targets = result.get("target_trajectories")
    if not isinstance(targets, list) or len(targets) != 1:
        raise ValueError("Forward ASSIST returned an invalid target list.")

    trajectory = targets[0]
    times = np.asarray(trajectory["times_jd_tdb"], dtype=float)
    positions = np.asarray(trajectory["positions_au"], dtype=float)
    velocities = np.asarray(
        trajectory["velocities_au_per_day"],
        dtype=float,
    )

    if positions.shape != (len(times), 3):
        raise ValueError("Forward trajectory position shape is invalid.")
    if velocities.shape != (len(times), 3):
        raise ValueError("Forward trajectory velocity shape is invalid.")
    if trajectory.get("frame") != FRAME:
        raise ValueError("Forward trajectory frame mismatch.")
    if not (
        np.isfinite(times).all()
        and np.isfinite(positions).all()
        and np.isfinite(velocities).all()
    ):
        raise ValueError("Forward trajectory contains non-finite values.")

    comparisons = []

    for day in CHECKPOINTS:
        epoch = start + float(day)
        nearest = int(np.argmin(np.abs(times - epoch)))

        if abs(float(times[nearest]) - epoch) > 1e-7:
            raise ValueError(f"No exact ASSIST output at day {day}.")

        reference = horizons_state(epoch)

        position_error = float(
            np.linalg.norm(positions[nearest] - reference["position"])
            * AU_KM
        )
        velocity_error = float(
            np.linalg.norm(velocities[nearest] - reference["velocity"])
            * AU_KM / SECONDS_PER_DAY
        )

        comparisons.append({
            "days_after_publication": float(day),
            "epoch_jd_tdb": float(epoch),
            "position_error_km": position_error,
            "velocity_error_km_s": velocity_error,
        })

    return comparisons


def load_v2_errors() -> dict:
    """Load V2 results solely for same-epoch diagnostic comparisons."""
    if not V2_REPORT.is_file():
        print("V2 report not found; no V2 comparison will be added.")
        return {}

    data = json.loads(V2_REPORT.read_text(encoding="utf-8"))
    mapping = {}

    for solution in data.get("solutions", []):
        code = solution.get("mpec_code")
        mapping[code] = {
            float(item["days_after_publication"]):
                float(item["position_error_km"])
            for item in solution.get("comparisons", [])
        }

    return mapping


def main() -> None:
    require_files()
    DATA.mkdir(parents=True, exist_ok=True)
    env = worker_environment()
    v2_errors = load_v2_errors()

    report = {
        "schema_version": 3,
        "experiment": "historical_mpec_forecast_assist_backward_initialization",
        "target": "99942",
        "engine": "ASSIST",
        "physics_model": PHYSICS,
        "planetary_ephemeris": str(PLANET),
        "small_body_ephemeris": str(ASTEROID),
        "integrator": "IAS15",
        "ias15_epsilon": 1e-10,
        "checkpoint_days_after_publication": list(CHECKPOINTS),
        "horizon_days": HORIZON,
        "reference_source": "JPL Horizons modern reconstructed orbit",
        "methodology": (
            "For each MPEC, convert its published heliocentric ecliptic "
            "elements at the published MPC element epoch into a Cartesian "
            "state. Add the Sun's barycentric state using the selected "
            "ASSIST ephemeris, then integrate backward with ASSIST to the "
            "MPEC publication timestamp. Propagate that barycentric state "
            "forward with ASSIST and compare against modern Horizons at "
            "the same epochs."
        ),
        "limitations": [
            "This is a retrospective historical orbit-solution comparison, "
            "not a strict blind fit to raw astrometric observations.",
            "Horizons uses modern orbital knowledge.",
            "The historical MPEC solutions do not provide full covariance "
            "matrices in the extracted circulars.",
            "The MPC orbital elements are osculating two-body elements. "
            "Their conversion into a Cartesian state retains the published "
            "element values but uses the project's solar gravitational "
            "parameter.",
            "Non-gravitational parameters are zero because fitted historical "
            "A1/A2 values were not supplied in the extracted MPEC records.",
        ],
        "v2_comparison": (
            "Where available, V2 errors are included for diagnostic "
            "comparison at matching publication-relative checkpoints."
        ),
        "solutions": [],
    }

    for filename in MPEC_FILES:
        orbit = parse_mpec_orbit_file(DATA / filename)

        print("\n" + "=" * 68)
        print(
            orbit.mpec_code,
            "| publication:",
            orbit.issue_datetime_utc.isoformat(),
        )

        state, backward = backward_state(orbit, env)
        comparisons = compare_forward(orbit, state, env)

        v2_for_solution = v2_errors.get(orbit.mpec_code, {})

        for item in comparisons:
            old_error = v2_for_solution.get(
                item["days_after_publication"]
            )
            item["v2_two_body_position_error_km"] = old_error

            if old_error is not None:
                item["position_error_change_vs_v2_km"] = (
                    item["position_error_km"] - old_error
                )

        solution = {
            "mpec_code": orbit.mpec_code,
            "designation": orbit.designation,
            "issue_datetime_utc": orbit.issue_datetime_utc.isoformat(),
            "issue_epoch_jd_tdb": orbit.issue_epoch_tdb_jd,
            "element_epoch_tt_jd": orbit.epoch_tt_jd,
            "element_epoch_tdb_jd": orbit.epoch_tdb_jd,
            "backward_initialization_method":
                "ASSIST full-force backward propagation",
            "backward_active_forces": backward.get("active_forces", []),
            "initial_barycentric_ecliptic_state": state.tolist(),
            "mean_anomaly_deg": orbit.mean_anomaly_deg,
            "semimajor_axis_au": orbit.semimajor_axis_au,
            "eccentricity": orbit.eccentricity,
            "argument_perihelion_deg": orbit.argument_perihelion_deg,
            "ascending_node_deg": orbit.ascending_node_deg,
            "inclination_deg": orbit.inclination_deg,
            "non_gravitational_parameters": [0.0, 0.0, 0.0],
            "comparisons": comparisons,
        }

        report["solutions"].append(solution)

        for item in comparisons:
            print(
                f"Day {item['days_after_publication']:>5.0f}: "
                f"{item['position_error_km']:>14,.3f} km"
            )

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
            "v2_two_body_position_error_km",
            "position_error_change_vs_v2_km",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for solution in report["solutions"]:
            for item in solution["comparisons"]:
                writer.writerow({
                    "mpec_code": solution["mpec_code"],
                    "issue_datetime_utc": solution["issue_datetime_utc"],
                    **{
                        field: item.get(field)
                        for field in fields[2:]
                    },
                })

    print("\nSaved JSON:", REPORT_JSON)
    print("Saved CSV:", REPORT_CSV)
    print("V3 HISTORICAL BENCHMARK COMPLETE.")


if __name__ == "__main__":
    main()
