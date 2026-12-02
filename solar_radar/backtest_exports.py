"""CSV and JSON exports for historical backtesting reports."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict
from pathlib import Path

from solar_radar.backtesting import BacktestReport
from solar_radar.models import Result, Status

SOURCE = "Backtest export"


def _validate_report(report: BacktestReport) -> str | None:
    if not isinstance(report, BacktestReport):
        return "A valid BacktestReport is required."

    if not report.points:
        return "The backtest report contains no comparison points."

    metadata = [
        report.start_epoch_jd_tdb,
        report.horizon_days,
        report.output_step_days,
        report.average_position_error_km,
        report.maximum_position_error_km,
        report.average_velocity_error_km_s,
        report.maximum_velocity_error_km_s,
        report.ias15_epsilon,
        report.average_perturber_position_error_km,
        report.maximum_perturber_position_error_km,
        report.average_perturber_velocity_error_km_s,
        report.maximum_perturber_velocity_error_km_s,
    ]

    for value in metadata:
        if not math.isfinite(float(value)):
            return "The report contains non-finite metadata."

    for point in (*report.points, *report.perturber_points):
        for value in asdict(point).values():
            if isinstance(value, str):
                continue

            values = value if isinstance(value, tuple) else (value,)

            for item in values:
                if not math.isfinite(float(item)):
                    return "The report contains non-finite comparison data."

    return None


def _prepare_path(destination: str | Path):
    try:
        path = Path(destination).expanduser()

        if not path.name:
            return None, "A filename is required."

        path.parent.mkdir(parents=True, exist_ok=True)

        if path.exists() and path.is_dir():
            return None, "The destination must be a file, not a directory."

        return path, None

    except (TypeError, ValueError, OSError) as exc:
        return None, f"Could not prepare export destination: {exc}"


def export_json(
    report: BacktestReport,
    destination: str | Path,
) -> Result[Path]:
    """Export a complete backtest report as structured JSON."""

    validation_error = _validate_report(report)

    if validation_error:
        return Result(Status.ERROR, SOURCE, validation_error)

    path, path_error = _prepare_path(destination)

    if path_error:
        return Result(Status.ERROR, SOURCE, path_error)

    payload = {
        "schema_version": 3,
        "experiment": {
            "designation": report.designation,
            "start_epoch_jd_tdb": report.start_epoch_jd_tdb,
            "horizon_days": report.horizon_days,
            "output_step_days": report.output_step_days,
            "integrator": report.integrator,
            "ias15_epsilon": report.ias15_epsilon,
            "physics_model": report.physics_model,
            "perturbers": list(report.perturbers),
        },
        "summary": {
            "comparison_count": len(report.points),
            "average_position_error_km": (
                report.average_position_error_km
            ),
            "maximum_position_error_km": (
                report.maximum_position_error_km
            ),
            "average_velocity_error_km_s": (
                report.average_velocity_error_km_s
            ),
            "maximum_velocity_error_km_s": (
                report.maximum_velocity_error_km_s
            ),
            "perturber_comparison_count": len(report.perturber_points),
            "average_perturber_position_error_km": (
                report.average_perturber_position_error_km
            ),
            "maximum_perturber_position_error_km": (
                report.maximum_perturber_position_error_km
            ),
            "average_perturber_velocity_error_km_s": (
                report.average_perturber_velocity_error_km_s
            ),
            "maximum_perturber_velocity_error_km_s": (
                report.maximum_perturber_velocity_error_km_s
            ),
        },
        "comparisons": [
            asdict(point) for point in report.points
        ],
        "perturber_comparisons": [
            asdict(point) for point in report.perturber_points
        ],
    }

    try:
        with path.open("w", encoding="utf-8") as file:
            json.dump(
                payload,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")

    except (OSError, TypeError, ValueError) as exc:
        return Result(
            Status.ERROR,
            SOURCE,
            f"JSON export failed: {exc}",
        )

    return Result(
        Status.OK,
        SOURCE,
        f"JSON report exported to {path}.",
        data=path,
    )



def export_csv(
    report: BacktestReport,
    destination: str | Path,
) -> Result[Path]:
    """Export target and planetary comparisons in one CSV file."""

    validation_error = _validate_report(report)

    if validation_error:
        return Result(Status.ERROR, SOURCE, validation_error)

    path, path_error = _prepare_path(destination)

    if path_error:
        return Result(Status.ERROR, SOURCE, path_error)

    axes = ("x", "y", "z")
    rows = []

    comparison_items = [
        ("target", report.designation, point)
        for point in report.points
    ]

    comparison_items.extend(
        ("perturber", point.designation, point)
        for point in report.perturber_points
    )

    for comparison_type, compared_body, point in comparison_items:
        row = {
            "designation": report.designation,
            "comparison_type": comparison_type,
            "compared_body": compared_body,
            "start_epoch_jd_tdb": report.start_epoch_jd_tdb,
            "horizon_days": report.horizon_days,
            "output_step_days": report.output_step_days,
            "integrator": report.integrator,
            "ias15_epsilon": report.ias15_epsilon,
            "physics_model": report.physics_model,
            "perturbers": ";".join(report.perturbers),
            "day_after_start": point.day_after_start,
            "epoch_jd_tdb": point.epoch_jd_tdb,
        }

        for axis, value in zip(axes, point.predicted_position_au):
            row[f"predicted_position_{axis}_au"] = value

        for axis, value in zip(axes, point.reference_position_au):
            row[f"reference_position_{axis}_au"] = value

        for axis, value in zip(axes, point.position_difference_km):
            row[f"position_difference_{axis}_km"] = value

        row["position_error_km"] = point.position_error_km

        for axis, value in zip(
            axes, point.predicted_velocity_au_per_day
        ):
            row[f"predicted_velocity_{axis}_au_per_day"] = value

        for axis, value in zip(
            axes, point.reference_velocity_au_per_day
        ):
            row[f"reference_velocity_{axis}_au_per_day"] = value

        for axis, value in zip(
            axes, point.velocity_difference_km_s
        ):
            row[f"velocity_difference_{axis}_km_s"] = value

        row["velocity_error_km_s"] = point.velocity_error_km_s
        row["average_position_error_km"] = (
            report.average_position_error_km
        )
        row["maximum_position_error_km"] = (
            report.maximum_position_error_km
        )
        row["average_perturber_position_error_km"] = (
            report.average_perturber_position_error_km
        )
        row["maximum_perturber_position_error_km"] = (
            report.maximum_perturber_position_error_km
        )

        rows.append(row)

    try:
        with path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys()),
                lineterminator=chr(10),
            )
            writer.writeheader()
            writer.writerows(rows)

    except (OSError, TypeError, ValueError) as exc:
        return Result(
            Status.ERROR,
            SOURCE,
            f"CSV export failed: {exc}",
        )

    return Result(
        Status.OK,
        SOURCE,
        f"Combined target and planetary CSV exported to {path}.",
        data=path,
    )
