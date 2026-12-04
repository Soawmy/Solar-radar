"""Historical numerical backtesting against JPL Horizons."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from solar_radar import horizons, prediction
from solar_radar.config import AU_KM, SECONDS_PER_DAY
from solar_radar.models import (
    Result,
    SimulationConfig,
    Status,
    Trajectory,
)
from solar_radar.limits import MAX_BACKTEST_CHECKPOINTS

SOURCE = "Historical backtesting"


@dataclass(frozen=True)
class BacktestPoint:
    """Comparison between a predicted state and a JPL reference state."""

    day_after_start: float
    epoch_jd_tdb: float

    predicted_position_au: tuple[float, float, float]
    reference_position_au: tuple[float, float, float]
    position_difference_km: tuple[float, float, float]
    position_error_km: float

    predicted_velocity_au_per_day: tuple[float, float, float]
    reference_velocity_au_per_day: tuple[float, float, float]
    velocity_difference_km_s: tuple[float, float, float]
    velocity_error_km_s: float



@dataclass(frozen=True)
class PerturberBacktestPoint:
    """Comparison between a simulated massive body and JPL Horizons."""

    designation: str
    day_after_start: float
    epoch_jd_tdb: float

    predicted_position_au: tuple[float, float, float]
    reference_position_au: tuple[float, float, float]
    position_difference_km: tuple[float, float, float]
    position_error_km: float

    predicted_velocity_au_per_day: tuple[float, float, float]
    reference_velocity_au_per_day: tuple[float, float, float]
    velocity_difference_km_s: tuple[float, float, float]
    velocity_error_km_s: float


@dataclass(frozen=True)
class BacktestReport:
    """Reproducible summary of one backtesting experiment."""

    designation: str
    start_epoch_jd_tdb: float
    horizon_days: float
    output_step_days: float
    integrator: str
    perturbers: tuple[str, ...]
    points: tuple[BacktestPoint, ...]
    ias15_epsilon: float = 1e-9
    perturber_points: tuple[PerturberBacktestPoint, ...] = ()
    physics_model: str = "newtonian"

    @property
    def average_position_error_km(self) -> float:
        return math.fsum(
            point.position_error_km for point in self.points
        ) / len(self.points)

    @property
    def maximum_position_error_km(self) -> float:
        return max(point.position_error_km for point in self.points)

    @property
    def average_velocity_error_km_s(self) -> float:
        return math.fsum(
            point.velocity_error_km_s for point in self.points
        ) / len(self.points)

    @property
    def maximum_velocity_error_km_s(self) -> float:
        return max(point.velocity_error_km_s for point in self.points)


    @property
    def average_perturber_position_error_km(self) -> float:
        if not self.perturber_points:
            return 0.0

        return math.fsum(
            point.position_error_km for point in self.perturber_points
        ) / len(self.perturber_points)

    @property
    def maximum_perturber_position_error_km(self) -> float:
        if not self.perturber_points:
            return 0.0

        return max(
            point.position_error_km for point in self.perturber_points
        )

    @property
    def average_perturber_velocity_error_km_s(self) -> float:
        if not self.perturber_points:
            return 0.0

        return math.fsum(
            point.velocity_error_km_s for point in self.perturber_points
        ) / len(self.perturber_points)

    @property
    def maximum_perturber_velocity_error_km_s(self) -> float:
        if not self.perturber_points:
            return 0.0

        return max(
            point.velocity_error_km_s for point in self.perturber_points
        )


def _error(message: str) -> Result[BacktestReport]:
    return Result(Status.ERROR, SOURCE, message)


def _blocked(stage: Result) -> Result[BacktestReport]:
    return Result(
        stage.status,
        SOURCE,
        f"Backtest blocked at {stage.source}: {stage.message}",
    )


def _tuple3(values: np.ndarray) -> tuple[float, float, float]:
    return (
        float(values[0]),
        float(values[1]),
        float(values[2]),
    )


def _trajectory_state_at(
    trajectory: Trajectory,
    requested_epoch: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a trajectory state using cubic Hermite interpolation."""

    times = np.asarray(trajectory.times_jd_tdb, dtype=float)
    positions = np.asarray(trajectory.positions_au, dtype=float)
    velocities = np.asarray(
        trajectory.velocities_au_per_day,
        dtype=float,
    )

    if times.ndim != 1 or len(times) < 2:
        raise ValueError("Trajectory must contain at least two time samples.")

    if positions.shape != (len(times), 3):
        raise ValueError("Trajectory positions have an invalid shape.")

    if velocities.shape != (len(times), 3):
        raise ValueError("Trajectory velocities have an invalid shape.")

    if not (
        np.isfinite(times).all()
        and np.isfinite(positions).all()
        and np.isfinite(velocities).all()
    ):
        raise ValueError("Trajectory contains non-finite values.")

    if np.any(np.diff(times) <= 0):
        raise ValueError("Trajectory times must be strictly increasing.")

    tolerance_days = 1e-8

    if requested_epoch < times[0] - tolerance_days:
        raise ValueError("Requested epoch is before the simulated interval.")

    if requested_epoch > times[-1] + tolerance_days:
        raise ValueError("Requested epoch is after the simulated interval.")

    # Use an exact simulation sample when one is available.
    nearest = int(np.argmin(np.abs(times - requested_epoch)))

    if abs(float(times[nearest]) - requested_epoch) <= tolerance_days:
        return positions[nearest].copy(), velocities[nearest].copy()

    right = int(np.searchsorted(times, requested_epoch, side="right"))
    left = right - 1

    if left < 0 or right >= len(times):
        raise ValueError("Could not locate an interpolation interval.")

    step_days = float(times[right] - times[left])

    if not math.isfinite(step_days) or step_days <= 0:
        raise ValueError("Invalid trajectory time interval.")

    u = float((requested_epoch - times[left]) / step_days)

    p0 = positions[left]
    p1 = positions[right]
    m0 = step_days * velocities[left]
    m1 = step_days * velocities[right]

    # Cubic Hermite coefficients in normalized time.
    c0 = p0
    c1 = m0
    c2 = -3.0 * p0 - 2.0 * m0 + 3.0 * p1 - m1
    c3 = 2.0 * p0 + m0 - 2.0 * p1 + m1

    predicted_position = (
        ((c3 * u + c2) * u + c1) * u + c0
    )

    derivative = (
        (3.0 * c3 * u + 2.0 * c2) * u + c1
    )

    predicted_velocity = derivative / step_days

    if not (
        np.isfinite(predicted_position).all()
        and np.isfinite(predicted_velocity).all()
    ):
        raise ValueError("Interpolation produced non-finite values.")

    return predicted_position, predicted_velocity


def run_backtest(
    designation: str,
    start_epoch_jd_tdb: float,
    config: SimulationConfig,
    checkpoint_days: Iterable[float],
) -> Result[BacktestReport]:
    """Run a simulation and compare selected epochs with JPL Horizons.

    The starting asteroid state and all comparison states are retrieved
    from JPL Horizons. The simulation is propagated independently by the
    existing prediction pipeline.
    """

    if not isinstance(designation, str) or not designation.strip():
        return _error("A valid asteroid designation is required.")

    if not isinstance(config, SimulationConfig):
        return _error("A valid SimulationConfig is required.")

    try:
        start_epoch = float(start_epoch_jd_tdb)
    except (TypeError, ValueError, OverflowError):
        return _error("Starting epoch must be a valid TDB Julian Date.")

    if not math.isfinite(start_epoch):
        return _error("Starting epoch must be finite.")

    try:
        horizon = float(config.horizon_days)
        output_step = float(config.output_step_days)
    except (TypeError, ValueError, OverflowError):
        return _error("Simulation horizon and output step must be numbers.")

    if (
        not math.isfinite(horizon)
        or not math.isfinite(output_step)
        or horizon <= 0
        or output_step <= 0
    ):
        return _error("Simulation horizon and output step must be positive and finite.")

    if isinstance(checkpoint_days, (str, bytes)):
        return _error("Checkpoint days must be a sequence of numbers.")

    # Consume at most the configured cap. This also protects against very
    # large or unbounded generators before any JPL network requests begin.
    raw_checkpoints = []
    try:
        for index, value in enumerate(checkpoint_days, start=1):
            if index > MAX_BACKTEST_CHECKPOINTS:
                return _error(
                    f"Requested more than {MAX_BACKTEST_CHECKPOINTS} JPL comparison "
                    "checkpoints; increase the comparison interval or shorten the horizon."
                )
            raw_checkpoints.append(value)
    except TypeError:
        return _error("Checkpoint days must be an iterable of numbers.")

    if not raw_checkpoints:
        return _error("At least one comparison checkpoint is required.")

    normalized_checkpoints = []

    for value in raw_checkpoints:
        try:
            day = float(value)
        except (TypeError, ValueError, OverflowError):
            return _error("Every checkpoint must be a number.")

        if not math.isfinite(day):
            return _error("Checkpoint days must be finite.")

        if day < 0 or day > horizon + 1e-9:
            return _error(
                f"Checkpoint day {day:g} is outside the simulation horizon."
            )

        normalized_checkpoints.append(day)

    normalized_checkpoints.sort()

    for previous, current in zip(
        normalized_checkpoints,
        normalized_checkpoints[1:],
    ):
        if abs(current - previous) <= 1e-10:
            return _error("Duplicate comparison checkpoints were supplied.")

    # Run the existing prediction pipeline.
    simulation_result = prediction.predict(
        designation.strip(),
        start_epoch,
        config,
    )

    if not simulation_result.ok:
        return _blocked(simulation_result)

    output = simulation_result.data

    if not output.target_trajectories:
        return _error("Simulation returned no target trajectory.")

    trajectory = output.target_trajectories[0]

    if trajectory.designation.casefold() != designation.strip().casefold():
        return _error("Simulation returned an unexpected target trajectory.")

    comparison_points = []

    for day in normalized_checkpoints:
        requested_epoch = start_epoch + day

        # Retrieve an independent reference state from JPL.
        reference_result = horizons.get_state_vector(
            designation.strip(),
            requested_epoch,
        )

        if not reference_result.ok:
            return _blocked(reference_result)

        reference = reference_result.data

        expected_reference_epoch = float(f"{requested_epoch:.9f}")

        if abs(
            reference.epoch_jd_tdb - expected_reference_epoch
        ) > 1e-8:
            return _error(
                f"JPL returned an unexpected epoch for day {day:g}."
            )

        if reference.frame != trajectory.frame:
            return _error(
                f"Reference frame mismatch at day {day:g}."
            )

        try:
            predicted_position, predicted_velocity = (
                _trajectory_state_at(trajectory, requested_epoch)
            )
        except (TypeError, ValueError, FloatingPointError) as exc:
            return _error(
                f"Could not interpolate the simulation at day {day:g}: {exc}"
            )

        reference_position = np.asarray(
            reference.position_au,
            dtype=float,
        )
        reference_velocity = np.asarray(
            reference.velocity_au_per_day,
            dtype=float,
        )

        if (
            reference_position.shape != (3,)
            or reference_velocity.shape != (3,)
            or not np.isfinite(reference_position).all()
            or not np.isfinite(reference_velocity).all()
        ):
            return _error(
                f"JPL returned an invalid state vector at day {day:g}."
            )

        position_difference_km = (
            predicted_position - reference_position
        ) * AU_KM

        velocity_difference_km_s = (
            predicted_velocity - reference_velocity
        ) * AU_KM / SECONDS_PER_DAY

        position_error_km = float(
            np.linalg.norm(position_difference_km)
        )

        velocity_error_km_s = float(
            np.linalg.norm(velocity_difference_km_s)
        )

        if not (
            math.isfinite(position_error_km)
            and math.isfinite(velocity_error_km_s)
        ):
            return _error(
                f"Invalid comparison result at day {day:g}."
            )

        comparison_points.append(
            BacktestPoint(
                day_after_start=day,
                epoch_jd_tdb=requested_epoch,
                predicted_position_au=_tuple3(predicted_position),
                reference_position_au=_tuple3(reference_position),
                position_difference_km=_tuple3(
                    position_difference_km
                ),
                position_error_km=position_error_km,
                predicted_velocity_au_per_day=_tuple3(
                    predicted_velocity
                ),
                reference_velocity_au_per_day=_tuple3(
                    reference_velocity
                ),
                velocity_difference_km_s=_tuple3(
                    velocity_difference_km_s
                ),
                velocity_error_km_s=velocity_error_km_s,
            )
        )


    # Compare every simulated massive body against JPL Horizons.
    # Older/mock prediction results without perturber trajectories are
    # still supported, while the real simulation always supplies them.
    perturber_comparison_points = []

    if output.perturber_trajectories:
        simulated_perturbers = {}

        for item in output.perturber_trajectories:
            key = item.designation.strip().casefold()

            if not key or key in simulated_perturbers:
                return _error(
                    "Simulation returned invalid or duplicate perturber trajectories."
                )

            simulated_perturbers[key] = item

        expected_names = {
            name.strip().casefold()
            for name in config.perturbers
        }

        if set(simulated_perturbers) != expected_names:
            return _error(
                "Simulation perturber trajectories do not match the configuration."
            )

        reference_epochs = tuple(
            start_epoch + day for day in normalized_checkpoints
        )

        reference_result = horizons.get_perturber_states_at_epochs(
            tuple(
                item.designation
                for item in output.perturber_trajectories
            ),
            reference_epochs,
        )

        if not reference_result.ok:
            return _blocked(reference_result)

        if not isinstance(reference_result.data, dict):
            return _error("JPL returned an invalid planetary reference collection.")

        references_by_name = {
            name.strip().casefold(): states
            for name, states in reference_result.data.items()
            if isinstance(name, str)
        }

        for item in output.perturber_trajectories:
            name = item.designation.strip()
            key = name.casefold()

            reference_states = references_by_name.get(key)

            if reference_states is None:
                return _error(
                    f"JPL did not return reference states for {name}."
                )

            if len(reference_states) != len(normalized_checkpoints):
                return _error(
                    f"JPL returned an incomplete reference series for {name}."
                )

            for day, requested_epoch, reference in zip(
                normalized_checkpoints,
                reference_epochs,
                reference_states,
            ):
                expected_reference_epoch = float(
                    f"{requested_epoch:.9f}"
                )

                if reference.designation.casefold() != key:
                    return _error(
                        f"JPL returned an unexpected body for {name}."
                    )

                if abs(
                    reference.epoch_jd_tdb - expected_reference_epoch
                ) > 1e-8:
                    return _error(
                        f"JPL returned an unexpected epoch for {name}."
                    )

                if reference.frame != item.frame:
                    return _error(
                        f"Reference frame mismatch for {name} at day {day:g}."
                    )

                try:
                    predicted_position, predicted_velocity = (
                        _trajectory_state_at(item, requested_epoch)
                    )
                except (TypeError, ValueError, FloatingPointError) as exc:
                    return _error(
                        f"Could not interpolate {name} at day {day:g}: {exc}"
                    )

                reference_position = np.asarray(
                    reference.position_au,
                    dtype=float,
                )
                reference_velocity = np.asarray(
                    reference.velocity_au_per_day,
                    dtype=float,
                )

                if (
                    reference_position.shape != (3,)
                    or reference_velocity.shape != (3,)
                    or not np.isfinite(reference_position).all()
                    or not np.isfinite(reference_velocity).all()
                ):
                    return _error(
                        f"JPL returned an invalid state vector for {name}."
                    )

                position_difference_km = (
                    predicted_position - reference_position
                ) * AU_KM

                velocity_difference_km_s = (
                    predicted_velocity - reference_velocity
                ) * AU_KM / SECONDS_PER_DAY

                position_error_km = float(
                    np.linalg.norm(position_difference_km)
                )

                velocity_error_km_s = float(
                    np.linalg.norm(velocity_difference_km_s)
                )

                if not (
                    math.isfinite(position_error_km)
                    and math.isfinite(velocity_error_km_s)
                ):
                    return _error(
                        f"Invalid planetary comparison result for {name}."
                    )

                perturber_comparison_points.append(
                    PerturberBacktestPoint(
                        designation=name,
                        day_after_start=day,
                        epoch_jd_tdb=requested_epoch,
                        predicted_position_au=_tuple3(predicted_position),
                        reference_position_au=_tuple3(reference_position),
                        position_difference_km=_tuple3(
                            position_difference_km
                        ),
                        position_error_km=position_error_km,
                        predicted_velocity_au_per_day=_tuple3(
                            predicted_velocity
                        ),
                        reference_velocity_au_per_day=_tuple3(
                            reference_velocity
                        ),
                        velocity_difference_km_s=_tuple3(
                            velocity_difference_km_s
                        ),
                        velocity_error_km_s=velocity_error_km_s,
                    )
                )

    report = BacktestReport(
        designation=designation.strip(),
        start_epoch_jd_tdb=start_epoch,
        horizon_days=horizon,
        output_step_days=output_step,
        integrator=config.integrator,
        perturbers=tuple(config.perturbers),
        points=tuple(comparison_points),
        ias15_epsilon=float(config.ias15_epsilon),
        perturber_points=tuple(perturber_comparison_points),
        physics_model=config.physics_model,
    )

    return Result(
        Status.OK,
        SOURCE,
        (
            f"Completed {len(report.points)} JPL comparisons "
            f"over a {horizon:g}-day simulation. "
            f"Completed {len(perturber_comparison_points)} planetary comparisons."
        ),
        data=report,
    )
