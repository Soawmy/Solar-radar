
"""Tests for multi-epoch planetary ephemeris validation."""

from unittest.mock import patch

import numpy as np

from solar_radar.backtesting import (
    BacktestPoint,
    BacktestReport,
    PerturberBacktestPoint,
    run_backtest,
)
from solar_radar.backtest_exports import export_csv, export_json
from solar_radar.horizons import get_perturber_states_at_epochs
from solar_radar.models import (
    Result,
    SimulationConfig,
    SimulationOutput,
    StateVector,
    Status,
    Trajectory,
)

FRAME = "test-frame"


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def make_vector_row(epoch, x):
    return (
        f"{epoch:.9f}, A.D. 2000-Jan-01 12:00:00.0000, "
        f"{x}, 0.0, 0.0, 0.0, 0.01, 0.0,"
    )


def test_multi_epoch_horizons_retrieval_uses_one_request_per_body(monkeypatch):
    epochs = (2451545.0, 2451546.0)
    calls = []

    def fake_get(url, **kwargs):
        calls.append(kwargs)
        rows = "\n".join(
            [
                make_vector_row(epochs[0], 1.0),
                make_vector_row(epochs[1], 2.0),
            ]
        )

        return FakeResponse({
            "signature": {"version": "1.2"},
            "result": f"$$SOE\n{rows}\n$$EOE",
        })

    monkeypatch.setattr(
        "solar_radar.horizons.requests.get",
        fake_get,
    )

    result = get_perturber_states_at_epochs(("Sun",), epochs)

    assert result.ok
    assert len(calls) == 1
    assert "2451545.000000000" in calls[0]["params"]["TLIST"]
    assert "2451546.000000000" in calls[0]["params"]["TLIST"]

    states = result.data["Sun"]

    assert len(states) == 2
    assert states[0].position_au == (1.0, 0.0, 0.0)
    assert states[1].position_au == (2.0, 0.0, 0.0)
    assert all(state.frame for state in states)


def test_multi_epoch_horizons_rejects_duplicate_epochs_without_request(
    monkeypatch,
):
    def fail_request(*args, **kwargs):
        raise AssertionError("Unexpected network request")

    monkeypatch.setattr(
        "solar_radar.horizons.requests.get",
        fail_request,
    )

    result = get_perturber_states_at_epochs(
        ("Sun",),
        (2451545.0, 2451545.0),
    )

    assert result.status is Status.ERROR
    assert "duplicate" in result.message.lower()


def make_trajectory(designation):
    return Trajectory(
        designation=designation,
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


def make_reference(designation, epoch):
    return StateVector(
        designation=designation,
        epoch_jd_tdb=epoch,
        position_au=(epoch - 100.0, 0.0, 0.0),
        velocity_au_per_day=(1.0, 0.0, 0.0),
        frame=FRAME,
        source="JPL Horizons test fixture",
    )


def test_backtest_compares_planetary_trajectories_with_jpl():
    prediction_result = Result(
        Status.OK,
        "Prediction pipeline",
        "Simulation completed.",
        data=SimulationOutput(
            target_trajectories=[make_trajectory("99942")],
            perturber_trajectories=[make_trajectory("Sun")],
        ),
    )

    def fake_perturber_references(names, epochs):
        return Result(
            Status.OK,
            "JPL Horizons",
            "Planetary references retrieved.",
            data={
                "Sun": [
                    make_reference("Sun", epoch)
                    for epoch in epochs
                ],
            },
        )

    config = SimulationConfig(
        horizon_days=1.0,
        output_step_days=0.5,
        perturbers=("Sun",),
    )

    with (
        patch(
            "solar_radar.backtesting.prediction.predict",
            return_value=prediction_result,
        ),
        patch(
            "solar_radar.backtesting.horizons.get_state_vector",
            side_effect=lambda designation, epoch: Result(
                Status.OK,
                "JPL Horizons",
                "Target reference retrieved.",
                data=make_reference(designation, epoch),
            ),
        ),
        patch(
            "solar_radar.backtesting.horizons.get_perturber_states_at_epochs",
            side_effect=fake_perturber_references,
        ),
    ):
        result = run_backtest(
            "99942",
            100.0,
            config,
            [0.25, 0.75],
        )

    assert result.ok, result.message
    assert len(result.data.points) == 2
    assert len(result.data.perturber_points) == 2

    for point in result.data.perturber_points:
        assert point.designation == "Sun"
        assert point.position_error_km < 1e-6
        assert point.velocity_error_km_s < 1e-12


def test_planetary_comparisons_are_in_json_and_csv_exports(tmp_path):
    target_point = BacktestPoint(
        day_after_start=5.0,
        epoch_jd_tdb=2450005.0,
        predicted_position_au=(1.0, 2.0, 3.0),
        reference_position_au=(1.00001, 2.0, 3.0),
        position_difference_km=(1.5, 0.0, 0.0),
        position_error_km=1.5,
        predicted_velocity_au_per_day=(0.01, 0.02, 0.03),
        reference_velocity_au_per_day=(0.01, 0.02, 0.03),
        velocity_difference_km_s=(0.0, 0.0, 0.0),
        velocity_error_km_s=0.0,
    )

    planet_point = PerturberBacktestPoint(
        designation="Earth",
        day_after_start=5.0,
        epoch_jd_tdb=2450005.0,
        predicted_position_au=(1.0, 2.0, 3.0),
        reference_position_au=(1.00002, 2.0, 3.0),
        position_difference_km=(3.0, 0.0, 0.0),
        position_error_km=3.0,
        predicted_velocity_au_per_day=(0.01, 0.02, 0.03),
        reference_velocity_au_per_day=(0.01, 0.02, 0.03),
        velocity_difference_km_s=(0.0, 0.0, 0.0),
        velocity_error_km_s=0.0,
    )

    report = BacktestReport(
        designation="99942",
        start_epoch_jd_tdb=2450000.0,
        horizon_days=30.0,
        output_step_days=0.25,
        integrator="ias15",
        perturbers=("Sun", "Earth"),
        points=(target_point,),
        ias15_epsilon=1e-9,
        perturber_points=(planet_point,),
    )

    json_path = tmp_path / "planetary.json"
    csv_path = tmp_path / "planetary.csv"

    json_result = export_json(report, json_path)
    csv_result = export_csv(report, csv_path)

    assert json_result.ok
    assert csv_result.ok

    import csv
    import json

    payload = json.loads(json_path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == 2
    assert payload["summary"]["perturber_comparison_count"] == 1
    assert payload["perturber_comparisons"][0]["designation"] == "Earth"

    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert {row["comparison_type"] for row in rows} == {
        "target",
        "perturber",
    }
    assert any(
        row["compared_body"] == "Earth"
        for row in rows
    )
