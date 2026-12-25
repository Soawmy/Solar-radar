"""Application adapter for the isolated ASSIST Python environment."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from solar_radar.config import FRAME
from solar_radar.models import (
    Result,
    SimulationConfig,
    SimulationOutput,
    StateVector,
    Status,
    Trajectory,
)

SOURCE = "ASSIST ephemeris integrator"


def _trajectory_from_payload(item: dict) -> Trajectory:
    times = np.asarray(item["times_jd_tdb"], dtype=float)
    positions = np.asarray(item["positions_au"], dtype=float)
    velocities = np.asarray(item["velocities_au_per_day"], dtype=float)

    if times.ndim != 1 or positions.shape != (len(times), 3):
        raise ValueError("ASSIST returned an invalid trajectory position array.")

    if velocities.shape != (len(times), 3):
        raise ValueError("ASSIST returned an invalid trajectory velocity array.")

    if not (
        np.all(np.isfinite(times))
        and np.all(np.isfinite(positions))
        and np.all(np.isfinite(velocities))
    ):
        raise ValueError("ASSIST returned non-finite trajectory values.")

    if item["frame"] != FRAME:
        raise ValueError(
            f"ASSIST returned frame {item['frame']!r}; expected {FRAME!r}."
        )

    return Trajectory(
        designation=str(item["designation"]),
        times_jd_tdb=times,
        positions_au=positions,
        velocities_au_per_day=velocities,
        frame=item["frame"],
    )


def run_assist_simulation(
    perturbers: list[StateVector],
    bodies: list[StateVector],
    config: SimulationConfig,
) -> Result[SimulationOutput]:
    """Run ASSIST without changing the main REBOUND installation.

    The ASSIST worker runs in its separate Python 3.12 environment.
    Its output is converted into Solar Radar's existing SimulationOutput.
    """
    if not bodies:
        return Result.empty(SOURCE, "No target bodies supplied.")

    provenance = config.non_gravitational_provenance
    if any(value != 0.0 for value in config.non_gravitational_parameters):
        if provenance is None:
            return Result(
                Status.ERROR,
                SOURCE,
                "Non-gravitational parameters lack validated JPL SBDB provenance.",
            )
        targets = {body.designation.strip().casefold() for body in bodies}
        if targets != {provenance.designation.casefold()}:
            return Result(
                Status.ERROR,
                SOURCE,
                "Object-specific non-gravitational parameters cannot be applied to a different target.",
            )

    for body in bodies:
        if body.frame != FRAME:
            return Result(
                Status.ERROR,
                SOURCE,
                f"{body.designation}: expected frame {FRAME!r}, "
                f"received {body.frame!r}.",
            )

    epoch = float(bodies[0].epoch_jd_tdb)

    for body in bodies:
        if abs(float(body.epoch_jd_tdb) - epoch) > 1e-8:
            return Result(
                Status.ERROR,
                SOURCE,
                "All target bodies must share the same epoch.",
            )

    for state in perturbers:
        if abs(float(state.epoch_jd_tdb) - epoch) > 1e-8:
            return Result(
                Status.ERROR,
                SOURCE,
                f"Perturber {state.designation} has an epoch mismatch.",
            )

    root = Path(__file__).resolve().parents[1]
    worker = root / "scripts" / "assist_worker.py"

    if not worker.is_file():
        return Result(Status.ERROR, SOURCE, f"ASSIST worker not found: {worker}")

    python = Path(
        os.environ.get(
            "SOLAR_RADAR_ASSIST_PYTHON",
            str(Path.home() / ".venvs" / "solar-radar-assist" / "bin" / "python"),
        )
    ).expanduser()

    if not python.is_file():
        return Result(
            Status.ERROR,
            SOURCE,
            "ASSIST Python environment not found. Expected "
            f"{python}. Set SOLAR_RADAR_ASSIST_PYTHON to its interpreter.",
        )

    site_override = os.environ.get("SOLAR_RADAR_ASSIST_SITE_PACKAGES")
    if site_override:
        site_packages = Path(site_override).expanduser()
    else:
        candidates = sorted(
            (python.parent.parent).glob("lib/python*/site-packages")
        )
        if not candidates:
            return Result(
                Status.ERROR,
                SOURCE,
                "Could not locate ASSIST environment site-packages.",
            )
        site_packages = candidates[0]

    if not site_packages.is_dir():
        return Result(Status.ERROR, SOURCE, "ASSIST site-packages directory is missing.")

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(site_packages)
        + os.pathsep
        + env.get("LD_LIBRARY_PATH", "")
    )
    env["PYTHONPATH"] = (
        str(root)
        + os.pathsep
        + env.get("PYTHONPATH", "")
    )

    payload = {
        "bodies": [
            {
                "designation": body.designation,
                "epoch_jd_tdb": float(body.epoch_jd_tdb),
                "position_au": list(body.position_au),
                "velocity_au_per_day": list(body.velocity_au_per_day),
                "frame": body.frame,
            }
            for body in bodies
        ],
        "perturbers": list(config.perturbers),
        "horizon_days": float(config.horizon_days),
        "output_step_days": float(config.output_step_days),
        "ias15_epsilon": float(config.ias15_epsilon),
        "physics_model": config.physics_model,
        "non_gravitational_parameters": list(
            config.non_gravitational_parameters
        ),
        "ephemeris_directory": os.environ.get(
            "SOLAR_RADAR_ASSIST_EPHEMERIS_DIR",
            str(Path.home() / ".cache" / "solar-radar-assist" / "ephemeris"),
        ),
    }

    try:
        completed = subprocess.run(
            [str(python), str(worker)],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            cwd=root,
            env=env,
            timeout=900,
            check=False,
        )

        if completed.returncode != 0:
            details = completed.stderr.strip() or completed.stdout.strip()
            return Result(
                Status.ERROR,
                SOURCE,
                f"ASSIST worker exited with code {completed.returncode}: {details[-3000:]}",
            )

        response = json.loads(completed.stdout)

        target_trajectories = [
            _trajectory_from_payload(item)
            for item in response["target_trajectories"]
        ]
        perturber_trajectories = [
            _trajectory_from_payload(item)
            for item in response["perturber_trajectories"]
        ]

        if len(target_trajectories) != len(bodies):
            raise ValueError("ASSIST returned the wrong number of target trajectories.")

        output = SimulationOutput(
            target_trajectories=target_trajectories,
            perturber_trajectories=perturber_trajectories,
        )

        return Result(
            Status.OK,
            SOURCE,
            (
                f"ASSIST integrated {len(bodies)} target body/bodies for "
                f"{config.horizon_days} days using {config.physics_model} physics. "
                "The configured body list controls returned ephemeris tracks, not ASSIST's "
                "built-in gravitational force sources."
            ),
            data=output,
        )

    except subprocess.TimeoutExpired:
        return Result(Status.ERROR, SOURCE, "ASSIST prediction exceeded 900 seconds.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return Result(
            Status.ERROR,
            SOURCE,
            f"ASSIST prediction failed: {type(exc).__name__}: {exc}",
        )
