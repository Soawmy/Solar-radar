"""Typed data contracts shared by every module.

Every public function returns a Result envelope, so the UI can show honest
states (not implemented / empty / ok / error) and never has to invent data.
"""
from __future__ import annotations

import math

from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from enum import Enum
from typing import Generic, Literal, TypeVar

import numpy as np

from solar_radar.config import (
    DEFAULT_ENGINE,
    DEFAULT_INTEGRATOR,
    DEFAULT_OUTPUT_STEP_DAYS,
    DEFAULT_PHYSICS_MODEL,
    DEFAULT_PERTURBERS,
    INTEGRATORS,
    NonGravitationalProvenance,
    PHYSICS_MODELS,
)

T = TypeVar("T")


class Status(str, Enum):
    NOT_IMPLEMENTED = "not_implemented"
    EMPTY = "empty"
    OK = "ok"
    ERROR = "error"


@dataclass(frozen=True)
class Result(Generic[T]):
    status: Status
    source: str
    message: str
    data: T | None = None
    retrieved_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def ok(self) -> bool:
        return self.status is Status.OK and self.data is not None

    @classmethod
    def not_implemented(cls, source: str, feature: str, phase: int) -> Result[T]:
        return cls(
            Status.NOT_IMPLEMENTED,
            source,
            f"{feature} is not implemented yet (planned for Phase {phase}).",
        )

    @classmethod
    def empty(cls, source: str, message: str) -> Result[T]:
        return cls(Status.EMPTY, source, message)


BodyKind = Literal["asteroid", "comet", "unknown"]


@dataclass(frozen=True)
class SmallBody:
    designation: str
    kind: BodyKind
    reported_utc: datetime | None
    source: str


@dataclass(frozen=True)
class OrbitalElements:
    """Perihelion-based elements: valid for elliptic, parabolic and hyperbolic orbits."""
    designation: str
    epoch_jd_tdb: float
    q_au: float
    e: float
    i_deg: float
    node_deg: float
    peri_deg: float
    tp_jd_tdb: float
    source: str


@dataclass(frozen=True)
class StateVector:
    designation: str
    epoch_jd_tdb: float
    position_au: tuple[float, float, float]
    velocity_au_per_day: tuple[float, float, float]
    frame: str
    source: str


@dataclass(frozen=True)
class SimulationConfig:
    integrator: str = DEFAULT_INTEGRATOR
    horizon_days: float = 365.25
    output_step_days: float = DEFAULT_OUTPUT_STEP_DAYS
    perturbers: tuple[str, ...] = DEFAULT_PERTURBERS
    ias15_epsilon: float = 1e-9
    physics_model: str = DEFAULT_PHYSICS_MODEL
    engine: str = DEFAULT_ENGINE
    non_gravitational_parameters: tuple[float, float, float] = (0.0, 0.0, 0.0)
    non_gravitational_provenance: NonGravitationalProvenance | None = None

    def __post_init__(self) -> None:
        if self.engine not in {"rebound", "assist"}:
            raise ValueError("engine must be 'rebound' or 'assist'")

        try:
            parameters = tuple(
                float(value) for value in self.non_gravitational_parameters
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "non_gravitational_parameters must contain three finite numbers"
            ) from exc

        import math

        if len(parameters) != 3 or not all(
            math.isfinite(value) for value in parameters
        ):
            raise ValueError(
                "non_gravitational_parameters must contain three finite numbers"
            )

        object.__setattr__(self, "non_gravitational_parameters", parameters)
        nonzero_nongrav = any(value != 0.0 for value in parameters)
        provenance = self.non_gravitational_provenance
        if nonzero_nongrav and self.engine != "assist":
            raise ValueError(
                "REBOUND does not implement non-gravitational forces; "
                "non-zero A1/A2/A3 parameters are unsupported."
            )
        if nonzero_nongrav and provenance is None:
            raise ValueError(
                "Non-zero A1/A2/A3 parameters require validated object-specific provenance."
            )
        if provenance is not None:
            if self.engine != "assist":
                raise ValueError(
                    "JPL SBDB non-gravitational parameters are supported only by ASSIST."
                )
            if (
                provenance.designation.casefold() not in {"99942", "apophis"}
                or provenance.units != "AU/day^2"
                or provenance.source != "JPL SBDB orbit.model_pars"
                or len(provenance.values_au_day2) != 3
                or not math.isfinite(provenance.epoch_jd_tdb)
                or tuple(provenance.values_au_day2) != parameters
            ):
                raise ValueError(
                    "Non-gravitational parameter provenance does not match the configured values."
                )

        if self.integrator not in INTEGRATORS:
            raise ValueError(
                f"Unknown integrator {self.integrator!r}; use one of {INTEGRATORS}"
            )

        if self.horizon_days <= 0 or self.output_step_days <= 0:
            raise ValueError("horizon_days and output_step_days must be positive")

        if not math.isfinite(self.ias15_epsilon) or self.ias15_epsilon <= 0:
            raise ValueError("ias15_epsilon must be a positive finite number")
        if self.physics_model not in PHYSICS_MODELS:
            raise ValueError(
                f"Unknown physics model {self.physics_model!r}; "
                f"use one of {PHYSICS_MODELS}"
            )


@dataclass(frozen=True)
class Trajectory:
    designation: str
    times_jd_tdb: np.ndarray  # shape (N,)
    positions_au: np.ndarray  # shape (N, 3)
    velocities_au_per_day: np.ndarray  # shape (N, 3)
    frame: str


@dataclass
class SimulationOutput:
    target_trajectories: list[Trajectory]
    perturber_trajectories: list[Trajectory]


@dataclass(frozen=True)
class Encounter:
    designation: str
    body: str
    time_jd_tdb: float
    distance_au: float
    relative_speed_km_s: float


def columns(model: type) -> list[str]:
    """Column names for a dataclass: used to render empty tables with the real schema."""
    return [f.name for f in fields(model)]

@dataclass(frozen=True)
class OrbitalCovariance:
    """JPL SBDB covariance at its explicitly reported TDB epoch."""

    designation: str
    epoch_jd_tdb: float
    labels: tuple[str, ...]
    matrix: np.ndarray
    orbit_epoch_jd_tdb: float | None = None
    elements_epoch_jd_tdb: float | None = None
    elements: tuple[tuple[str, float, str], ...] = ()
    model_parameters: tuple[
        tuple[str, float | None, float | None, str | None, str | None], ...
    ] = ()
    solution_date: str | None = None
    planetary_ephemeris: str | None = None
    small_body_ephemeris: str | None = None
    first_observation: str | None = None
    last_observation: str | None = None
    data_arc_days: float | None = None
    observation_count: int | None = None
    orbit_id: str | None = None
    source: str = "JPL SBDB"
