import json
import math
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

ASSIST_PYTHON = Path(os.environ.get(
    "SOLAR_RADAR_ASSIST_PYTHON",
    str(Path.home() / ".venvs/solar-radar-assist/bin/python"),
)).expanduser()

WORKER = ROOT / "scripts" / "historical_backward_worker.py"

PHYSICS = os.environ.get(
    "SOLAR_RADAR_ASSIST_PHYSICS_MODEL",
    "gr_full",
).strip().lower()

REPORT = DATA / "apophis_backward_validation.json"


def vector_error(first, second, factor):
    return float(np.linalg.norm(
        np.asarray(first, dtype=float)
        - np.asarray(second, dtype=float)
    ) * factor)


def main():
    for path in (PLANET, ASTEROID, ASSIST_PYTHON, WORKER):
        if not path.is_file():
            raise FileNotFoundError(path)

    if PHYSICS not in {"newtonian", "gr_full"}:
        raise ValueError("Invalid physics model.")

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
        site_packages + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["SOLAR_RADAR_ASSIST_PLANET_FILE"] = str(PLANET)
    env["SOLAR_RADAR_ASSIST_ASTEROID_FILE"] = str(ASTEROID)

    report = {
        "experiment": "historical_backward_propagation_validation",
        "target": "99942",
        "engine": "ASSIST",
        "physics_model": PHYSICS,
        "planetary_ephemeris": str(PLANET),
        "small_body_ephemeris": str(ASTEROID),
        "solutions": [],
        "methodology": (
            "Compare a two-body Keplerian backward reconstruction with "
            "direct backward ASSIST integration from the MPEC element "
            "epoch to its publication epoch. Both states are compared "
            "with modern Horizons at the publication epoch."
        ),
    }

    for filename in ("K04Y25.txt", "K04Y60.txt", "K04Y70.txt"):
        orbit = parse_mpec_orbit_file(DATA / filename)

        initial_state = orbit.heliocentric_state_ecliptic(
            orbit.epoch_tdb_jd
        )
        two_body_state = orbit.heliocentric_state_ecliptic(
            orbit.issue_epoch_tdb_jd
        )

        print("\n" + "=" * 65)
        print(orbit.mpec_code, orbit.issue_datetime_utc.isoformat())
        print("Element epoch:", orbit.epoch_tdb_jd)
        print("Publication epoch:", orbit.issue_epoch_tdb_jd)

        request = {
            "initial_epoch_jd_tdb": orbit.epoch_tdb_jd,
            "target_epoch_jd_tdb": orbit.issue_epoch_tdb_jd,
            "initial_heliocentric_ecliptic_state": initial_state.tolist(),
            "two_body_heliocentric_ecliptic_state": two_body_state.tolist(),
            "planet_file": str(PLANET),
            "asteroid_file": str(ASTEROID),
            "physics_model": PHYSICS,
        }

        completed = subprocess.run(
            [str(ASSIST_PYTHON), str(WORKER)],
            input=json.dumps(request),
            text=True,
            capture_output=True,
            cwd=ROOT,
            env=env,
            timeout=900,
            check=False,
        )

        if completed.returncode != 0:
            raise RuntimeError(
                f"ASSIST backward integration failed for {orbit.mpec_code}:\n"
                + (completed.stderr or completed.stdout)[-5000:]
            )

        try:
            result = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Invalid worker response for {orbit.mpec_code}."
            ) from exc

        reference_result = horizons.get_state_vector(
            "99942",
            orbit.issue_epoch_tdb_jd,
        )

        if not reference_result.ok:
            raise RuntimeError(
                f"Horizons failed for {orbit.mpec_code}: "
                f"{reference_result.message}"
            )

        reference = reference_result.data

        if reference.frame != FRAME:
            raise ValueError("Horizons returned an unexpected coordinate frame.")

        if abs(
            reference.epoch_jd_tdb - orbit.issue_epoch_tdb_jd
        ) > 1e-8:
            raise ValueError("Horizons returned a different comparison epoch.")

        reference_position = reference.position_au
        reference_velocity = reference.velocity_au_per_day

        backward_position = result[
            "backward_barycentric_ecliptic_position_au"
        ]
        backward_velocity = result[
            "backward_barycentric_ecliptic_velocity_au_day"
        ]

        two_body_position = result[
            "two_body_barycentric_ecliptic_position_au"
        ]
        two_body_velocity = result[
            "two_body_barycentric_ecliptic_velocity_au_day"
        ]

        comparison = {
            "mpec_code": orbit.mpec_code,
            "publication_datetime_utc": orbit.issue_datetime_utc.isoformat(),
            "initial_epoch_jd_tdb": orbit.epoch_tdb_jd,
            "publication_epoch_jd_tdb": orbit.issue_epoch_tdb_jd,
            "two_body_position_error_km": vector_error(
                two_body_position, reference_position, AU_KM
            ),
            "assist_backward_position_error_km": vector_error(
                backward_position, reference_position, AU_KM
            ),
            "two_body_velocity_error_km_s": vector_error(
                two_body_velocity,
                reference_velocity,
                AU_KM / SECONDS_PER_DAY,
            ),
            "assist_backward_velocity_error_km_s": vector_error(
                backward_velocity,
                reference_velocity,
                AU_KM / SECONDS_PER_DAY,
            ),
            "difference_between_backward_methods_km": vector_error(
                backward_position, two_body_position, AU_KM
            ),
            "difference_between_backward_methods_km_s": vector_error(
                backward_velocity,
                two_body_velocity,
                AU_KM / SECONDS_PER_DAY,
            ),
            "active_forces": result["active_forces"],
        }

        report["solutions"].append(comparison)

        print(
            "Two-body position error:",
            f"{comparison['two_body_position_error_km']:.3f} km",
        )
        print(
            "ASSIST backward position error:",
            f"{comparison['assist_backward_position_error_km']:.3f} km",
        )
        print(
            "Difference between methods:",
            f"{comparison['difference_between_backward_methods_km']:.3f} km",
        )
        print(
            "ASSIST backward velocity error:",
            f"{comparison['assist_backward_velocity_error_km_s']:.9f} km/s",
        )

    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nSaved:", REPORT)
    print("BACKWARD VALIDATION COMPLETE.")


if __name__ == "__main__":
    main()
