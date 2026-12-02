import csv
import json

from solar_radar.backtesting import BacktestPoint, BacktestReport
from solar_radar.backtest_exports import export_csv, export_json
from solar_radar.models import Status


def make_report():
    point = BacktestPoint(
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

    return BacktestReport(
        designation="99942",
        start_epoch_jd_tdb=2450000.0,
        horizon_days=30.0,
        output_step_days=0.25,
        integrator="ias15",
        perturbers=("Sun", "Earth"),
        points=(point,),
    )


def test_json_export_creates_valid_report(tmp_path):
    report = make_report()
    destination = tmp_path / "apophis.json"

    result = export_json(report, destination)

    assert result.ok
    assert destination.exists()

    data = json.loads(destination.read_text(encoding="utf-8"))

    assert data["schema_version"] == 3
    assert data["experiment"]["designation"] == "99942"
    assert data["experiment"]["physics_model"] == "newtonian"
    assert data["summary"]["comparison_count"] == 1
    assert data["summary"]["maximum_position_error_km"] == 1.5
    assert len(data["comparisons"]) == 1


def test_csv_export_creates_valid_rows(tmp_path):
    report = make_report()
    destination = tmp_path / "apophis.csv"

    result = export_csv(report, destination)

    assert result.ok
    assert destination.exists()

    with destination.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert rows[0]["designation"] == "99942"
    assert rows[0]["physics_model"] == "newtonian"
    assert float(rows[0]["position_error_km"]) == 1.5
    assert float(rows[0]["day_after_start"]) == 5.0


def test_json_export_rejects_invalid_report(tmp_path):
    result = export_json(None, tmp_path / "invalid.json")

    assert result.status is Status.ERROR


def test_export_rejects_empty_report(tmp_path):
    report = make_report()
    empty_report = BacktestReport(
        designation=report.designation,
        start_epoch_jd_tdb=report.start_epoch_jd_tdb,
        horizon_days=report.horizon_days,
        output_step_days=report.output_step_days,
        integrator=report.integrator,
        perturbers=report.perturbers,
        points=(),
    )

    result = export_json(empty_report, tmp_path / "empty.json")

    assert result.status is Status.ERROR
