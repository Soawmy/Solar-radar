import numpy as np

from solar_radar.config import AU_KM, FRAME, SECONDS_PER_DAY
from solar_radar.encounters import find_close_approaches
from solar_radar.models import Trajectory, Status


def make_trajectory(name, times, positions, velocities):
    return Trajectory(
        designation=name,
        times_jd_tdb=np.asarray(times, dtype=float),
        positions_au=np.asarray(positions, dtype=float),
        velocities_au_per_day=np.asarray(velocities, dtype=float),
        frame=FRAME,
    )


def test_detects_close_approach_between_samples():
    epoch = 2451545.0
    offsets = np.array([-2, -1, 0, 1, 2], dtype=float)
    times = epoch + offsets

    # Target passes the stationary body at a minimum distance of 0.01 AU.
    target = make_trajectory(
        "Test asteroid",
        times,
        [(t - 0.25, 0.01, 0.0) for t in offsets],
        [(1.0, 0.0, 0.0)] * len(times),
    )

    stationary_body = make_trajectory(
        "Earth",
        times,
        [(0.0, 0.0, 0.0)] * len(times),
        [(0.0, 0.0, 0.0)] * len(times),
    )

    result = find_close_approaches(
        target,
        [stationary_body],
        threshold_au=0.05,
    )

    assert result.status is Status.OK
    assert len(result.data) == 1

    encounter = result.data[0]

    assert encounter.designation == "Test asteroid"
    assert encounter.body == "Earth"
    assert abs(encounter.time_jd_tdb - (epoch + 0.25)) < 1e-6
    assert abs(encounter.distance_au - 0.01) < 1e-6

    expected_speed = AU_KM / SECONDS_PER_DAY
    assert abs(encounter.relative_speed_km_s - expected_speed) < 1e-6


def test_filters_approaches_outside_threshold():
    epoch = 2451545.0
    offsets = np.array([-2, -1, 0, 1, 2], dtype=float)
    times = epoch + offsets

    target = make_trajectory(
        "Test asteroid",
        times,
        [(t - 0.25, 0.01, 0.0) for t in offsets],
        [(1.0, 0.0, 0.0)] * len(times),
    )

    earth = make_trajectory(
        "Earth",
        times,
        [(0.0, 0.0, 0.0)] * len(times),
        [(0.0, 0.0, 0.0)] * len(times),
    )

    result = find_close_approaches(
        target,
        [earth],
        threshold_au=0.005,
    )

    assert not result.ok


def test_rejects_mismatched_time_samples():
    epoch = 2451545.0

    target = make_trajectory(
        "Test asteroid",
        epoch + np.array([-2, -1, 0, 1, 2]),
        [(i, 0.0, 0.0) for i in range(5)],
        [(1.0, 0.0, 0.0)] * 5,
    )

    earth = make_trajectory(
        "Earth",
        epoch + np.array([-2, -1, 0, 1, 3]),
        [(0.0, 0.0, 0.0)] * 5,
        [(0.0, 0.0, 0.0)] * 5,
    )

    result = find_close_approaches(target, [earth])

    assert result.status is Status.ERROR