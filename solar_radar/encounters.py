"""Close-encounter analysis on simulated trajectories."""

from __future__ import annotations

import math

import numpy as np

from solar_radar.config import AU_KM, SECONDS_PER_DAY
from solar_radar.models import Encounter, Result, Status, Trajectory

SOURCE = "Encounter analysis"


def _error(message: str) -> Result[list[Encounter]]:
    return Result(Status.ERROR, SOURCE, message)


def _read_trajectory(trajectory: Trajectory, role: str):
    """Validate and normalize a trajectory."""
    if not isinstance(trajectory, Trajectory):
        raise ValueError(f"{role} is not a Trajectory.")

    try:
        times = np.asarray(trajectory.times_jd_tdb, dtype=float)
        positions = np.asarray(trajectory.positions_au, dtype=float)
        velocities = np.asarray(
            trajectory.velocities_au_per_day,
            dtype=float,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{role} contains invalid numerical data.") from exc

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

    if not isinstance(trajectory.frame, str) or not trajectory.frame.strip():
        raise ValueError(f"{role} has an invalid reference frame.")

    return times, positions, velocities


def _hermite_coefficients(
    position_start: np.ndarray,
    position_end: np.ndarray,
    velocity_start: np.ndarray,
    velocity_end: np.ndarray,
    step_days: float,
) -> np.ndarray:
    """Return cubic Hermite position coefficients in normalized time."""

    m0 = step_days * velocity_start
    m1 = step_days * velocity_end

    return np.stack(
        [
            position_start,
            m0,
            -3.0 * position_start - 2.0 * m0
            + 3.0 * position_end - m1,
            2.0 * position_start + m0
            - 2.0 * position_end + m1,
        ]
    )


def _position_at(coefficients: np.ndarray, u: float) -> np.ndarray:
    """Evaluate a cubic vector polynomial."""
    return (
        (coefficients[3] * u + coefficients[2]) * u
        + coefficients[1]
    ) * u + coefficients[0]


def _velocity_at(
    coefficients: np.ndarray,
    u: float,
    step_days: float,
) -> np.ndarray:
    """Evaluate the derivative of the position polynomial in AU/day."""
    derivative = (
        (3.0 * coefficients[3] * u + 2.0 * coefficients[2]) * u
        + coefficients[1]
    )

    return derivative / step_days


def _radial_rate_coefficients(coefficients: np.ndarray) -> np.ndarray:
    """Build the polynomial r(u) dot r'(u).

    Its roots are the stationary points of squared separation.
    """
    derivative = (
        coefficients[1:]
        * np.array([1.0, 2.0, 3.0])[:, None]
    )

    radial_rate = np.zeros(6, dtype=float)

    for axis in range(3):
        product = np.polynomial.polynomial.polymul(
            coefficients[:, axis],
            derivative[:, axis],
        )
        radial_rate[:len(product)] += product

    # Remove negligible high-order terms before calculating roots.
    scale = float(np.max(np.abs(radial_rate)))

    if scale == 0.0:
        return radial_rate[:1]

    last = len(radial_rate) - 1

    while last > 0 and abs(radial_rate[last]) <= scale * 1e-14:
        last -= 1

    return radial_rate[:last + 1]


def _interior_minimum_roots(
    coefficients: np.ndarray,
) -> list[float]:
    """Find all interior distance minima in one Hermite segment."""

    radial_rate = _radial_rate_coefficients(coefficients)

    if len(radial_rate) <= 1:
        return []

    roots = np.polynomial.polynomial.polyroots(radial_rate)

    real_roots = sorted(
        float(root.real)
        for root in roots
        if (
            abs(float(root.imag)) <= 1e-8
            and 0.0 < float(root.real) < 1.0
        )
    )

    minima = []

    for index, root in enumerate(real_roots):
        # Stay between neighboring roots when testing the sign change.
        distances = [root, 1.0 - root]

        if index > 0:
            distances.append(root - real_roots[index - 1])

        if index + 1 < len(real_roots):
            distances.append(real_roots[index + 1] - root)

        delta = min(1e-5, min(distances) * 0.25)

        if delta <= 0.0:
            continue

        left_value = float(
            np.polynomial.polynomial.polyval(
                root - delta,
                radial_rate,
            )
        )
        right_value = float(
            np.polynomial.polynomial.polyval(
                root + delta,
                radial_rate,
            )
        )

        # A minimum changes radial motion from approaching to receding.
        if left_value < 0.0 and right_value > 0.0:
            minima.append(root)

    return minima


def _is_boundary_minimum(
    coefficients: np.ndarray,
    at_start: bool,
) -> bool:
    """Check whether a simulation endpoint is a minimum in its interval."""

    if at_start:
        position = coefficients[0]
        derivative = coefficients[1]
    else:
        position = _position_at(coefficients, 1.0)
        derivative = (
            coefficients[1]
            + 2.0 * coefficients[2]
            + 3.0 * coefficients[3]
        )

    radial_rate = float(np.dot(position, derivative))

    tolerance = 1e-12 * max(
        1.0,
        float(np.linalg.norm(position) * np.linalg.norm(derivative)),
    )

    if at_start and radial_rate > tolerance:
        return True

    if not at_start and radial_rate < -tolerance:
        return True

    if abs(radial_rate) > tolerance:
        return False

    # When the endpoint radial rate is approximately zero, inspect
    # a nearby point to distinguish a minimum from a maximum.
    epsilon = 1e-4

    nearby_position = _position_at(
        coefficients,
        epsilon if at_start else 1.0 - epsilon,
    )

    endpoint_distance_squared = float(np.dot(position, position))
    nearby_distance_squared = float(
        np.dot(nearby_position, nearby_position)
    )

    comparison_tolerance = (
        1e-14 * max(1.0, endpoint_distance_squared)
    )

    return (
        nearby_distance_squared
        > endpoint_distance_squared + comparison_tolerance
    )


def find_close_approaches(
    target: Trajectory,
    others: list[Trajectory],
    threshold_au: float = 0.05,
) -> Result[list[Encounter]]:
    """Find close-approach minima over the simulated time interval."""

    try:
        threshold = float(threshold_au)
    except (TypeError, ValueError, OverflowError):
        return _error("Distance threshold must be a number.")

    if not math.isfinite(threshold) or threshold <= 0:
        return _error("Distance threshold must be positive and finite.")

    if others is None:
        return _error("Comparison trajectories were not supplied.")

    try:
        others = list(others)
    except TypeError:
        return _error("Comparison trajectories must be iterable.")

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

    offsets = times - times[0]
    time_steps = np.diff(offsets)

    encounters = []
    compared_bodies = set()
    boundary_count = 0

    duplicate_tolerance = max(
        1e-10,
        float(np.min(time_steps)) * 1e-6,
    )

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

        relative_positions = target_positions - other_positions
        relative_velocities = target_velocities - other_velocities

        sampled_distances = np.linalg.norm(
            relative_positions,
            axis=1,
        )

        segment_coefficients = []

        for i, step in enumerate(time_steps):
            coefficients = _hermite_coefficients(
                relative_positions[i],
                relative_positions[i + 1],
                relative_velocities[i],
                relative_velocities[i + 1],
                float(step),
            )
            segment_coefficients.append(coefficients)

        # Each candidate is (time offset, is simulation boundary).
        candidates: list[tuple[float, bool]] = []

        # Check the beginning and end of the simulated interval.
        if _is_boundary_minimum(segment_coefficients[0], at_start=True):
            candidates.append((float(offsets[0]), True))

        if _is_boundary_minimum(segment_coefficients[-1], at_start=False):
            candidates.append((float(offsets[-1]), True))

        # Find every interior minimum of every interpolated segment.
        for i, coefficients in enumerate(segment_coefficients):
            step = float(time_steps[i])

            try:
                roots = _interior_minimum_roots(coefficients)
            except (ValueError, np.linalg.LinAlgError) as exc:
                return _error(
                    f"Minimum-distance search failed for "
                    f"{other.designation}: {exc}"
                )

            for root in roots:
                candidates.append(
                    (float(offsets[i] + root * step), False)
                )

        # Retain exact sample-point minima too. This covers a minimum
        # that occurs exactly at an interior sample boundary.
        # Retain minima occurring exactly at an interior sample.
        # The radial velocity must also be approximately zero.
        for i in range(1, len(times) - 1):
            if not (
                sampled_distances[i] <= sampled_distances[i - 1]
                and sampled_distances[i] <= sampled_distances[i + 1]
            ):
                continue

            radial_rate = float(
                np.dot(
                    relative_positions[i],
                    relative_velocities[i],
                )
            )

            rate_scale = max(
                1.0,
                float(
                    np.linalg.norm(relative_positions[i])
                    * np.linalg.norm(relative_velocities[i])
                ),
            )

            if abs(radial_rate) <= 1e-8 * rate_scale:
                candidates.append((float(offsets[i]), False))

        candidates.sort(key=lambda item: item[0])

        # Remove duplicate candidate times.
        unique_candidates = []

        for candidate_offset, is_boundary in candidates:
            if (
                unique_candidates
                and abs(
                    candidate_offset - unique_candidates[-1][0]
                ) <= duplicate_tolerance
            ):
                previous_offset, previous_boundary = unique_candidates[-1]
                unique_candidates[-1] = (
                    previous_offset,
                    previous_boundary or is_boundary,
                )
            else:
                unique_candidates.append((candidate_offset, is_boundary))

        body_encounters = []

        for candidate_offset, is_boundary in unique_candidates:
            segment_index = int(
                np.searchsorted(offsets, candidate_offset, side="right") - 1
            )
            segment_index = min(
                max(segment_index, 0),
                len(segment_coefficients) - 1,
            )

            step = float(time_steps[segment_index])
            u = (candidate_offset - offsets[segment_index]) / step
            u = min(1.0, max(0.0, float(u)))

            coefficients = segment_coefficients[segment_index]

            relative_position = _position_at(coefficients, u)
            distance = float(np.linalg.norm(relative_position))

            if not math.isfinite(distance):
                return _error(
                    f"Invalid distance calculated for {other.designation}."
                )

            if distance > threshold:
                continue

            relative_velocity = _velocity_at(
                coefficients,
                u,
                step,
            )

            relative_speed = (
                float(np.linalg.norm(relative_velocity))
                * AU_KM
                / SECONDS_PER_DAY
            )

            if not math.isfinite(relative_speed):
                return _error(
                    f"Invalid relative speed calculated for "
                    f"{other.designation}."
                )

            encounter = Encounter(
                designation=target.designation,
                body=other.designation,
                time_jd_tdb=float(times[0] + candidate_offset),
                distance_au=distance,
                relative_speed_km_s=relative_speed,
            )

            body_encounters.append((encounter, is_boundary))

        # Deduplicate once more after calculating the actual distances.
        body_encounters.sort(
            key=lambda item: item[0].time_jd_tdb
        )

        unique_encounters = []

        for encounter, is_boundary in body_encounters:
            if (
                unique_encounters
                and abs(
                    encounter.time_jd_tdb
                    - unique_encounters[-1][0].time_jd_tdb
                ) <= duplicate_tolerance
            ):
                previous, previous_boundary = unique_encounters[-1]

                if encounter.distance_au < previous.distance_au:
                    previous = encounter

                unique_encounters[-1] = (
                    previous,
                    previous_boundary or is_boundary,
                )
            else:
                unique_encounters.append((encounter, is_boundary))

        for encounter, is_boundary in unique_encounters:
            encounters.append(encounter)

            if is_boundary:
                boundary_count += 1

    encounters.sort(key=lambda item: item.time_jd_tdb)

    if not encounters:
        return Result.empty(
            SOURCE,
            (
                f"No close approaches within {threshold:g} AU "
                "were found during the simulated interval."
            ),
        )

    message = (
        f"Found {len(encounters)} close-approach minima "
        f"within {threshold:g} AU."
    )

    if boundary_count:
        message += (
            f" {boundary_count} of these occur at a simulation boundary, "
            "so the actual minimum may lie outside the simulated interval."
        )

    return Result(
        Status.OK,
        SOURCE,
        message,
        data=encounters,
    )