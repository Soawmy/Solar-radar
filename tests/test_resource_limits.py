"""Regression tests for bounded simulation and backtest requests."""
from solar_radar import backtesting, simulation
from solar_radar.config import FRAME
from solar_radar.limits import (
    MAX_BACKTEST_CHECKPOINTS,
    MAX_OUTPUT_SAMPLES,
    build_backtest_checkpoint_days,
    build_output_offsets,
    output_sample_count,
)
from solar_radar.models import SimulationConfig, StateVector, Status


def _state(name: str) -> StateVector:
    return StateVector(
        designation=name,
        epoch_jd_tdb=2451545.0,
        position_au=(0.0, 0.0, 0.0) if name == "Sun" else (1.0, 0.0, 0.0),
        velocity_au_per_day=(0.0, 0.0, 0.0) if name == "Sun" else (0.0, 0.017, 0.0),
        frame=FRAME,
        source="test fixture",
    )


def test_output_offsets_include_exact_final_epoch():
    offsets = build_output_offsets(1.0, 0.3)
    assert offsets == [0.0, 0.3, 0.6, 0.8999999999999999, 1.0]


def test_oversized_output_is_rejected_before_any_allocation():
    try:
        output_sample_count(36525.0, 0.01)
    except ValueError as exc:
        assert "output samples" in str(exc)
    else:
        raise AssertionError("oversized output request was not rejected")


def test_rebound_rejects_oversized_request_before_creating_simulation(monkeypatch):
    def forbidden_simulation_factory():
        raise AssertionError("REBOUND simulation must not be constructed")

    monkeypatch.setattr(simulation.rebound, "Simulation", forbidden_simulation_factory)
    config = SimulationConfig(
        horizon_days=36525.0,
        output_step_days=0.01,
        perturbers=("Sun",),
    )
    result = simulation.run_simulation([_state("Sun")], [_state("Test target")], config)
    assert result.status is Status.ERROR
    assert "output samples" in result.message


def test_backtest_checkpoint_builder_rejects_before_building_list():
    try:
        build_backtest_checkpoint_days(36525.0, 0.25)
    except ValueError as exc:
        assert str(MAX_BACKTEST_CHECKPOINTS) in str(exc)
    else:
        raise AssertionError("oversized checkpoint request was not rejected")


def test_backtest_caps_generator_before_prediction_or_network(monkeypatch):
    def forbidden_prediction(*args, **kwargs):
        raise AssertionError("prediction must not start for oversized checkpoint input")

    monkeypatch.setattr(backtesting.prediction, "predict", forbidden_prediction)
    config = SimulationConfig(horizon_days=100.0, output_step_days=1.0)
    result = backtesting.run_backtest(
        "99942", 2451545.0, config,
        (float(index) for index in range(MAX_BACKTEST_CHECKPOINTS + 1)),
    )
    assert result.status is Status.ERROR
    assert str(MAX_BACKTEST_CHECKPOINTS) in result.message
