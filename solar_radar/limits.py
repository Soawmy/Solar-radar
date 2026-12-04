"""Shared, pre-allocation limits for Solar Radar simulations and backtests."""
from __future__ import annotations

import math

MAX_OUTPUT_SAMPLES = 250_000
MAX_BACKTEST_CHECKPOINTS = 50


def _sample_plan(horizon_days: float, output_step_days: float) -> tuple[int, int, bool]:
    try:
        horizon = float(horizon_days)
        step = float(output_step_days)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Simulation duration and output step must be numbers.") from exc

    if not math.isfinite(horizon) or not math.isfinite(step) or horizon <= 0 or step <= 0:
        raise ValueError("Simulation duration and output step must be positive finite numbers.")

    ratio = horizon / step
    if not math.isfinite(ratio):
        raise ValueError("Requested output sample count is too large to represent safely.")

    full_steps = math.floor(ratio + 1e-12)
    exact_endpoint = math.isclose(full_steps * step, horizon, rel_tol=0.0, abs_tol=1e-12)
    count = full_steps + 1 if exact_endpoint else full_steps + 2
    return full_steps, count, exact_endpoint


def output_sample_count(horizon_days: float, output_step_days: float) -> int:
    """Return the number of samples, rejecting oversized requests without allocating."""
    _, count, _ = _sample_plan(horizon_days, output_step_days)
    if count > MAX_OUTPUT_SAMPLES:
        raise ValueError(
            f"Requested {count:,} output samples; the current limit is "
            f"{MAX_OUTPUT_SAMPLES:,}. Increase the output interval or shorten the forecast horizon."
        )
    return count


def build_output_offsets(horizon_days: float, output_step_days: float) -> list[float]:
    """Build offsets only after the requested sample count passes the safety limit."""
    full_steps, count, exact_endpoint = _sample_plan(horizon_days, output_step_days)
    if count > MAX_OUTPUT_SAMPLES:
        raise ValueError(
            f"Requested {count:,} output samples; the current limit is "
            f"{MAX_OUTPUT_SAMPLES:,}. Increase the output interval or shorten the forecast horizon."
        )

    step = float(output_step_days)
    horizon = float(horizon_days)
    offsets = [index * step for index in range(full_steps + 1)]
    if exact_endpoint:
        offsets[-1] = horizon
    else:
        offsets.append(horizon)
    return offsets


def build_backtest_checkpoint_days(
    horizon_days: float,
    interval_days: float,
) -> tuple[float, ...]:
    """Build evenly spaced JPL checkpoints, enforcing the request cap first."""
    try:
        horizon = float(horizon_days)
        interval = float(interval_days)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Backtest horizon and comparison interval must be numbers.") from exc

    if not math.isfinite(horizon) or not math.isfinite(interval) or horizon <= 0 or interval <= 0:
        raise ValueError("Backtest horizon and comparison interval must be positive finite numbers.")

    ratio = horizon / interval
    if not math.isfinite(ratio):
        raise ValueError("Requested JPL checkpoint count is too large to represent safely.")

    full_steps = math.floor(ratio + 1e-12)
    exact_endpoint = full_steps > 0 and math.isclose(
        full_steps * interval, horizon, rel_tol=0.0, abs_tol=1e-9
    )
    count = full_steps if exact_endpoint else full_steps + 1
    if count > MAX_BACKTEST_CHECKPOINTS:
        raise ValueError(
            f"Requested {count:,} JPL comparison checkpoints; the current limit is "
            f"{MAX_BACKTEST_CHECKPOINTS:,} per backtest. Increase the comparison interval "
            "or shorten the backtest horizon."
        )

    checkpoints = [index * interval for index in range(1, full_steps + 1)]
    if exact_endpoint:
        checkpoints[-1] = horizon
    else:
        checkpoints.append(horizon)
    return tuple(checkpoints)
