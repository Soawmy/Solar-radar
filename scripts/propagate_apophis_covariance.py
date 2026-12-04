"""Run Apophis SBDB covariance propagation and compare means with Horizons."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
from astropy.time import Time

from solar_radar import horizons
from solar_radar.uncertainty import orbital_elements_to_cartesian

BASE = Path.home() / ".cache" / "solar-radar-assist"
SBDB_FILE = BASE / "sbdb" / "99942_covariance.json"
EPHEM_DIR = Path(
    os.environ.get("SOLAR_RADAR_ASSIST_EPHEMERIS_DIR", BASE / "ephemeris")
).expanduser()
WORKER = Path("scripts/assist_covariance_worker.py").resolve()


def resolve_ephemeris_files(data):
    """Resolve local ephemeris files from the JPL SBDB solution metadata."""
    planetary_files = {
        "DE440": "linux_p1550p2650.440",
        "DE441": "linux_m13000p17000.441",
    }
    small_body_files = {
        "SB441-N16": "sb441-n16.bsp",
    }

    planetary = str(data.get("planetary_ephemeris") or "").upper()
    small_body = str(data.get("small_body_ephemeris") or "").upper()

    if planetary not in planetary_files:
        raise ValueError(
            f"Unsupported or missing SBDB planetary ephemeris: {planetary!r}"
        )
    if small_body not in small_body_files:
        raise ValueError(
            f"Unsupported or missing SBDB small-body ephemeris: {small_body!r}"
        )

    planet_file = Path(
        os.environ.get(
            "SOLAR_RADAR_ASSIST_PLANET_FILE",
            str(EPHEM_DIR / planetary_files[planetary]),
        )
    ).expanduser()

    asteroid_file = Path(
        os.environ.get(
            "SOLAR_RADAR_ASSIST_ASTEROID_FILE",
            str(EPHEM_DIR / small_body_files[small_body]),
        )
    ).expanduser()

    for file in (planet_file, asteroid_file):
        if not file.is_file():
            raise FileNotFoundError(f"Missing ASSIST ephemeris: {file}")

    return planet_file, asteroid_file


def fetch_horizons_state(epoch):
    result = horizons.get_state_vector("99942", float(epoch))
    if not result.ok:
        print(f"WARNING: Horizons unavailable at JD {epoch}: {result.message}")
        return None

    state = result.data

    return {
        "position": list(state.position_au),
        "velocity": list(state.velocity_au_per_day),
    }


def main():
    if not SBDB_FILE.is_file():
        raise FileNotFoundError(f"Missing covariance file: {SBDB_FILE}")

    data = json.loads(SBDB_FILE.read_text())
    planet_file, asteroid_file = resolve_ephemeris_files(data)

    physics_model = os.environ.get(
        "SOLAR_RADAR_ASSIST_PHYSICS_MODEL", "gr_full"
    ).strip().lower()
    if physics_model not in {"newtonian", "gr_full"}:
        raise ValueError(
            "SOLAR_RADAR_ASSIST_PHYSICS_MODEL must be "
            "'newtonian' or 'gr_full'."
        )

    labels = tuple(data["labels"])
    expected = ("e", "q", "tp", "node", "peri", "i", "A1", "A2")

    if labels != expected:
        raise ValueError(
            f"Unsupported Apophis covariance labels: {labels}"
        )

    if not data.get("elements"):
        raise ValueError(
            "SBDB did not provide elements at its covariance epoch."
        )

    elements = {
        {"om": "node", "w": "peri"}.get(item["name"], item["name"]):
        float(item["value"])
        for item in data["elements"]
    }

    elements_epoch = data.get("elements_epoch_jd_tdb")
    covariance_epoch = float(data["covariance_epoch_jd_tdb"])

    if elements_epoch is None or abs(
        float(elements_epoch) - covariance_epoch
    ) > 1e-9:
        raise ValueError(
            "Orbital elements are not confirmed to be at the covariance "
            "solution epoch. Refusing to propagate mismatched state and covariance."
        )

    required_elements = {"e", "q", "tp", "node", "peri", "i"}
    if not required_elements.issubset(elements):
        raise ValueError(
            f"Missing required covariance-epoch elements: "
            f"{sorted(required_elements - set(elements))}"
        )

    model_parameters = {
        item["name"]: item
        for item in data["model_parameters"]
    }

    if "A1" not in model_parameters or "A2" not in model_parameters:
        raise ValueError("SBDB model parameters do not contain A1 and A2.")

    a1 = float(model_parameters["A1"]["value"])
    a2 = float(model_parameters["A2"]["value"])

    covariance_epoch = float(data["covariance_epoch_jd_tdb"])

    # Use the actual current UTC time, converted to TDB.
    target_start = float(Time.now().tdb.jd)
    offsets = (0, 15, 30, 45, 60, 75, 90)
    target_epochs = [target_start + days for days in offsets]

    request = {
        "target": "99942",
        "labels": list(labels),
        "covariance_epoch_jd_tdb": covariance_epoch,
        "elements": elements,
        "covariance_matrix": data["covariance_matrix"],
        "A1": a1,
        "A2": a2,
        "A3": 0.0,
        "physics_model": physics_model,
        "planet_file": str(planet_file),
        "asteroid_file": str(asteroid_file),
        "target_epochs_jd_tdb": target_epochs,
        "ias15_epsilon": 1e-10,
    }

    assist_python = Path.home() / ".venvs" / "solar-radar-assist" / "bin" / "python"

    if not assist_python.is_file():
        raise FileNotFoundError(f"ASSIST interpreter not found: {assist_python}")

    site_packages = subprocess.check_output(
        [
            str(assist_python),
            "-c",
            "import sysconfig; print(sysconfig.get_paths()['purelib'])",
        ],
        text=True,
    ).strip()

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        site_packages + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    env["PYTHONPATH"] = str(Path.cwd())

    print("Target: Apophis (99942)")
    print("Covariance epoch:", covariance_epoch)
    print("Prediction start JD TDB:", target_start)
    print("Prediction horizon: 90 days")
    print("A1:", a1)
    print("A2:", a2)
    print("A3: 0.0")
    print("Physics model:", physics_model)
    print("Planetary ephemeris:", planet_file)
    print("Small-body ephemeris:", asteroid_file)
    print("SBDB planetary ephemeris:", data["planetary_ephemeris"])

    if (
        data.get("planetary_ephemeris") == "DE441"
        and planet_file.name.lower().endswith(".441")
    ):
        print("Ephemeris pairing: DE441 matches the SBDB solution metadata.")
    else:
        print(
            "WARNING: planetary ephemeris file does not match the "
            "SBDB solution metadata."
        )

    print("\nRunning 8-dimensional ASSIST variational integration...")

    completed = subprocess.run(
        [str(assist_python), str(WORKER)],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        env=env,
        cwd=Path.cwd(),
        timeout=1800,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "ASSIST covariance worker failed:\n"
            + completed.stderr[-6000:]
        )

    result = json.loads(completed.stdout)

    print("Worker physics model:", result["physics_model"])
    print("Active forces:", result["active_forces"])
    print("\n========== PROPAGATED UNCERTAINTY ==========")

    for item in result["results"]:
        day = item["epoch_jd_tdb"] - target_start
        uncertainty = item["uncertainty"]
        axes = uncertainty["principal_axes_1sigma_km"]

        print(f"\nDay {day:5.1f}")
        print(
            "1-sigma principal axes (km): "
            f"{axes[0]:.6f}, {axes[1]:.6f}, {axes[2]:.6f}"
        )
        print(
            "Coordinate sigmas (km): "
            f"{uncertainty['sigma_x_au'] * 149597870.7:.6f}, "
            f"{uncertainty['sigma_y_au'] * 149597870.7:.6f}, "
            f"{uncertainty['sigma_z_au'] * 149597870.7:.6f}"
        )

    # Compare propagated mean positions against independent Horizons states.
    print("\n========== MEAN TRAJECTORY CHECK AGAINST HORIZONS ==========")

    comparisons = []

    for item in result["results"]:
        day = round(item["epoch_jd_tdb"] - target_start)

        if day not in (0, 30, 60, 90):
            continue

        reference = fetch_horizons_state(item["epoch_jd_tdb"])
        if reference is None:
            continue

        position_error_km = float(
            np.linalg.norm(
                np.asarray(item["mean_position_au"])
                - np.asarray(reference["position"])
            ) * 149597870.700
        )

        velocity_error_km_s = float(
            np.linalg.norm(
                np.asarray(item["mean_velocity_au_day"])
                - np.asarray(reference["velocity"])
            ) * 149597870.700 / 86400.0
        )

        comparisons.append({
            "day": day,
            "position_error_km": position_error_km,
            "velocity_error_km_s": velocity_error_km_s,
        })

        print(
            f"Day {day:3}: position difference "
            f"{position_error_km:.6f} km; "
            f"velocity difference {velocity_error_km_s:.9e} km/s"
        )

    result["mean_horizons_comparisons"] = comparisons

    output = BASE / "apophis_uncertainty_90d.json"
    output.write_text(json.dumps(result, indent=2))

    print("\nSaved:", output)
    print("COVARIANCE PROPAGATION COMPLETE.")


if __name__ == "__main__":
    main()
