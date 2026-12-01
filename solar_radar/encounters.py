"""Close-encounter analysis on simulated trajectories."""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from solar_radar.config import AU_KM, SECONDS_PER_DAY
from solar_radar.models import Encounter, Result, Status, Trajectory

SOURCE = "Encounter analysis"


def _error(message: str) -> Result[list[Encounter]]:
    return Result(Status.ERROR, SOURCE, message)


def _read_trajectory(trajectory: Trajectory, role: str):
    """Validate and normalize a trajectory."""
    if not isinstance(trajectory, Trajectory):
        raise ValueError(f"{role} is not a Trajectory.")

    times = np.asarray(trajectory.times_jd_tdb, dtype=float)
    positions = np.asarray(trajectory.positions_au, dtype=float)
    velocities = np.asarray(
        trajectory.velocities_au_per_day,
        dtype=float,
    )

    if times.ndim != 1 or len(times) < 3:
        raise ValueError(
            f"{role} must contain at least three time samples."
        )

    if positions.shape != (len(times), 3):
        raise ValueError(
            f"{role} positions must have shape (number of samples, 3)."
        )

    if velocities.shape != (len(times), 3):
        raise ValueError(
            f"{role} velocities must have shape (number of samples, 3)."
        )

    if not (
        np.isfinite(times).all()
        and np.isfinite(positions).all()
        and np.isfinite(velocities).all()
    ):
        raise ValueError(f"{role} contains non-finite values.")

    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{role} times must be strictly increasing.")

    if not isinstance(trajectory.designation, str):
        raise ValueError(f"{role} has an invalid designation.")

    if not trajectory.designation.strip():
        raise ValueError(f"{role} has an empty designation.")

    return times, positions, velocities


def find_close_approaches(
    target: Trajectory,
    others: list[Trajectory],
    threshold_au: float = 0.05,
) -> Result[list[Encounter]]:
    """Find interior local distance minima between a target and other bodies."""

    try:
        threshold = float(threshold_au)
    except (TypeError, ValueError):
        return _error("Distance threshold must be a number.")

    if not math.isfinite(threshold) or threshold <= 0:
        return _error("Distance threshold must be positive and finite.")

    if others is None:
        return _error("Comparison trajectories were not supplied.")

    try:
        times, target_positions, target_velocities = (
            _read_trajectory(target, "Target trajectory")
        )
    except (TypeError, ValueError) as exc:
        return _error(str(exc))

    if not others:
        return Result.empty(
            SOURCE,
            "No comparison trajectories were supplied.",
        )

    # Shift Julian dates to offsets to improve interpolation precision.
    offsets = times - times[0]

    encounters = []
    compared_bodies = set()

    for other in others:
        try:
            other_times, other_positions, other_velocities = (
                _read_trajectory(other, "Comparison trajectory")
            )
        except (TypeError, ValueError) as exc:
            return _error(str(exc))

        if other.designation.casefold() == target.designation.casefold():
            continue

        body_key = other.designation.casefold()

        if body_key in compared_bodies:
            return _error(
                f"Duplicate comparison trajectory: {other.designation}."
            )

        compared_bodies.add(body_key)

        if other.frame != target.frame:
            return _error(
                f"Frame mismatch between {target.designation} "
                f"and {other.designation}."
            )

        if len(other_times) != len(times) or not np.allclose(
            other_times,
            times,
            rtol=0.0,
            atol=1e-9,
        ):
            return _error(
                f"Time samples do not match for {other.designation}."
            )

        # Relative position and velocity in the same coordinate frame.
        relative_positions = target_positions - other_positions
        relative_velocities = target_velocities - other_velocities

        sampled_distances = np.linalg.norm(
            relative_positions,
            axis=1,
        )

        try:
            position_spline = CubicSpline(
                offsets,
                relative_positions,
                axis=0,
            )

            velocity_spline = CubicSpline(
                offsets,
                relative_velocities,
                axis=0,
            )
        except (ValueError, FloatingPointError) as exc:
            return _error(
                f"Interpolation failed for {other.designation}: {exc}"
            )

        # A sampled local minimum is used to locate candidate intervals.
        # The actual minimum is then refined using the interpolated trajectory.
        candidate_indices = [
            i
            for i in range(1, len(times) - 1)
            if (
                sampled_distances[i] <= sampled_distances[i - 1]
                and sampled_distances[i] <= sampled_distances[i + 1]
            )
        ]

        body_encounters = []

        for index in candidate_indices:
            left = float(offsets[index - 1])
            right = float(offsets[index + 1])

            def squared_distance(time_offset):
                position = position_spline(time_offset)
                return float(np.dot(position, position))

            try:
                minimum = minimize_scalar(
                    squared_distance,
                    bounds=(left, right),
                    method="bounded",
                    options={
                        "xatol": max(1e-12, (right - left) * 1e-10)
                    },
                )
            except (ValueError, FloatingPointError) as exc:
                return _error(
                    f"Minimum-distance search failed for "
                    f"{other.designation}: {exc}"
                )

            if not minimum.success or not math.isfinite(minimum.x):
                return _error(
                    f"Could not refine a close approach with "
                    f"{other.designation}."
                )

            minimum_offset = float(minimum.x)

            relative_position = position_spline(minimum_offset)
            distance = float(np.linalg.norm(relative_position))

            if distance > threshold:
                continue

            relative_velocity = velocity_spline(minimum_offset)

            # Convert AU/day into km/s.
            relative_speed = (
                float(np.linalg.norm(relative_velocity))
                * AU_KM
                / SECONDS_PER_DAY
            )

            encounter = Encounter(
                designation=target.designation,
                body=other.designation,
                time_jd_tdb=float(times[0] + minimum_offset),
                distance_au=distance,
                relative_speed_km_s=relative_speed,
            )

            body_encounters.append(encounter)

        # Remove duplicate detections of the same minimum.
        body_encounters.sort(key=lambda item: item.time_jd_tdb)

        duplicate_tolerance = max(
            1e-10,
            float(np.min(np.diff(times))) * 1e-6,
        )

        for encounter in body_encounters:
            if (
                encounters
                and encounters[-1].body == encounter.body
                and abs(
                    encounters[-1].time_jd_tdb
                    - encounter.time_jd_tdb
                ) <= duplicate_tolerance
            ):
                if encounter.distance_au < encounters[-1].distance_au:
                    encounters[-1] = encounter
            else:
                encounters.append(encounter)

    encounters.sort(key=lambda item: item.time_jd_tdb)

    if not encounters:
        return Result.empty(
            SOURCE,
            f"No interior close approaches within {threshold:g} AU were found.",
        )

    return Result(
        Status.OK,
        SOURCE,
        (
            f"Found {len(encounters)} close-approach minima "
            f"within {threshold:g} AU."
        ),
        data=encounters,
    )