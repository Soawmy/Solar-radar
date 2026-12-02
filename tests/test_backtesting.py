import numpy as np

from unittest.mock import patch

from solar_radar.backtesting import run_backtest
from solar_radar.models import (
    Result,
    SimulationConfig,
    SimulationOutput,
    StateVector,
    Status,
    Trajectory,
)

FRAME = "test-frame"


def make_trajectory():
    return Trajectory(
        designation="99942",
        times_jd_tdb=np.array([100.0, 100.5, 101.0]),
        positions_au=np.array([
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]),
        velocities_au_per_day=np.array([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]),
        frame=FRAME,
    )


def make_prediction_result():
    output = SimulationOutput(
        target_trajectories=[make_trajectory()],
        perturber_trajectories=[],
    )

    return Result(
        Status.OK,
        "Prediction pipeline",
        "Simulation completed.",
        data=output,
    )


def make_reference(epoch, position):
    return Result(
        Status.OK,
        "JPL Horizons",
        "Reference retrieved.",
        data=StateVector(
            designation="99942",
            epoch_jd_tdb=epoch,
            position_au=position,
            velocity_au_per_day=(1.0, 0.0, 0.0),
            frame=FRAME,
            source="JPL Horizons",
        ),
    )


def test_backtest_interpolates_and_compares_reference_states():
    config = SimulationConfig(
        integrator="ias15",
        horizon_days=1.0,
        output_step_days=0.5,
    )

    prediction_result = make_prediction_result()

    def fake_reference(designation, epoch):
        return make_reference(
            epoch,
            (epoch - 100.0, 0.0, 0.0),
        )

    with (
        patch(
            "solar_radar.backtesting.prediction.predict",
            return_value=prediction_result,
        ),
        patch(
            "solar_radar.backtesting.horizons.get_state_vector",
            side_effect=fake_reference,
        ),
    ):
        result = run_backtest(
            "99942",
            100.0,
            config,
            [0.25, 0.75],
        )

    assert result.ok
    assert len(result.data.points) == 2

    for point in result.data.points:
        assert point.position_error_km < 1e-6
        assert point.velocity_error_km_s < 1e-12

    assert result.data.maximum_position_error_km < 1e-6
    assert result.data.average_position_error_km < 1e-6


def test_backtest_rejects_checkpoint_outside_horizon():
    config = SimulationConfig(
        integrator="ias15",
        horizon_days=1.0,
        output_step_days=0.5,
    )

    result = run_backtest(
        "99942",
        100.0,
        config,
        [2.0],
    )

    assert result.status is Status.ERROR
    assert "outside" in result.message.lower()


def test_backtest_rejects_duplicate_checkpoints():
    config = SimulationConfig(
        integrator="ias15",
        horizon_days=1.0,
        output_step_days=0.5,
    )

    result = run_backtest(
        "99942",
        100.0,
        config,
        [0.5, 0.5],
    )

    assert result.status is Status.ERROR
    assert "duplicate" in result.message.lower()


def test_backtest_reports_jpl_reference_failure():
    config = SimulationConfig(
        integrator="ias15",
        horizon_days=1.0,
        output_step_days=0.5,
    )

    prediction_result = make_prediction_result()

    failed_reference = Result(
        Status.ERROR,
        "JPL Horizons",
        "Simulated API failure.",
    )

    with (
        patch(
            "solar_radar.backtesting.prediction.predict",
            return_value=prediction_result,
        ),
        patch(
            "solar_radar.backtesting.horizons.get_state_vector",
            return_value=failed_reference,
        ),
    ):
        result = run_backtest(
            "99942",
            100.0,
            config,
            [0.5],
        )

    assert result.status is Status.ERROR
    assert "simulated api failure" in result.message.lower()
