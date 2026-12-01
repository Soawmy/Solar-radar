
"""Tests for the REBOUND N-body simulation engine."""

import math

import numpy as np

from solar_radar.config import FRAME, GM_SUN_AU3_DAY2
from solar_radar.models import SimulationConfig, StateVector, Status
from solar_radar.simulation import run_simulation


def test_simulation_records_positions_and_velocities():
    epoch = 2451545.0

    sun = StateVector(
        designation="Sun",
        epoch_jd_tdb=epoch,
        position_au=(0.0, 0.0, 0.0),
        velocity_au_per_day=(0.0, 0.0, 0.0),
        frame=FRAME,
        source="test fixture",
    )

    initial_position = (1.0, 0.0, 0.0)
    initial_velocity = (
        0.0,
        math.sqrt(GM_SUN_AU3_DAY2),
        0.0,
    )

    asteroid = StateVector(
        designation="Test asteroid",
        epoch_jd_tdb=epoch,
        position_au=initial_position,
        velocity_au_per_day=initial_velocity,
        frame=FRAME,
        source="test fixture",
    )

    config = SimulationConfig(
        integrator="ias15",
        horizon_days=2.0,
        output_step_days=1.0,
        perturbers=("Sun",),
    )

    result = run_simulation([sun], [asteroid], config)

    assert result.status is Status.OK, result.message

    trajectory = result.data.target_trajectories[0]
    assert len(result.data.target_trajectories) == 1
    assert len(result.data.perturber_trajectories) == 1

    sun_trajectory = result.data.perturber_trajectories[0]

    assert sun_trajectory.designation == "Sun"
    assert sun_trajectory.positions_au.shape == (3, 3)
    assert sun_trajectory.velocities_au_per_day.shape == (3, 3)
    assert np.isfinite(sun_trajectory.positions_au).all()
    assert np.isfinite(sun_trajectory.velocities_au_per_day).all()

    assert trajectory.designation == "Test asteroid"
    assert trajectory.times_jd_tdb.shape == (3,)
    assert trajectory.positions_au.shape == (3, 3)
    assert trajectory.velocities_au_per_day.shape == (3, 3)

    # Initial state must match the supplied state vector.
    np.testing.assert_allclose(
        trajectory.positions_au[0],
        initial_position,
        atol=1e-14,
    )

    np.testing.assert_allclose(
        trajectory.velocities_au_per_day[0],
        initial_velocity,
        atol=1e-14,
    )

    # Every recorded position and velocity must be finite.
    assert np.isfinite(trajectory.positions_au).all()
    assert np.isfinite(trajectory.velocities_au_per_day).all()

    # The asteroid must actually move during integration.
    assert not np.allclose(
        trajectory.positions_au[-1],
        initial_position,
    )

    assert np.all(np.diff(trajectory.times_jd_tdb) > 0)
