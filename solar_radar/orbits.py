"""Orbit retrieval: resolve a designation to orbital elements.

Phase 1 plan: JPL SBDB first (it includes covariance), MPC as fallback.
Solutions are never merged silently: every element set keeps its source.
"""
from __future__ import annotations

from solar_radar.models import OrbitalElements, Result

SOURCE = "Orbit retrieval (SBDB, then MPC)"


def get_orbit(designation: str) -> Result[OrbitalElements]:
    if not designation.strip():
        return Result.empty(SOURCE, "No designation entered.")
    return Result.not_implemented(SOURCE, "Orbit retrieval", phase=1)
