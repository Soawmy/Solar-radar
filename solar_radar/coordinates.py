"""Coordinate transformations used by the Solar Radar simulation engines."""

from __future__ import annotations

import math
from collections.abc import Sequence

J2000_OBLIQUITY_RAD = math.radians(23.43929111111111)


def _vector3(vector: Sequence[float]) -> tuple[float, float, float]:
    try:
        values = tuple(float(value) for value in vector)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("A coordinate vector must contain three numbers.") from exc

    if len(values) != 3 or not all(math.isfinite(v) for v in values):
        raise ValueError("A coordinate vector must contain three finite numbers.")

    return values


def ecliptic_to_equatorial(
    vector: Sequence[float],
    obliquity_rad: float = J2000_OBLIQUITY_RAD,
) -> tuple[float, float, float]:
    """Rotate a vector from ecliptic to equatorial J2000 coordinates."""
    x, y, z = _vector3(vector)
    angle = float(obliquity_rad)

    if not math.isfinite(angle):
        raise ValueError("Obliquity must be finite.")

    c = math.cos(angle)
    s = math.sin(angle)

    return x, y * c - z * s, y * s + z * c


def equatorial_to_ecliptic(
    vector: Sequence[float],
    obliquity_rad: float = J2000_OBLIQUITY_RAD,
) -> tuple[float, float, float]:
    """Rotate a vector from equatorial to ecliptic J2000 coordinates."""
    x, y, z = _vector3(vector)
    angle = float(obliquity_rad)

    if not math.isfinite(angle):
        raise ValueError("Obliquity must be finite.")

    c = math.cos(angle)
    s = math.sin(angle)

    return x, y * c + z * s, -y * s + z * c
