"""JPL Horizons state vectors (barycentric, ecliptic J2000, TDB).

Phase 1 plan: VECTORS ephemeris with CENTER='@0', REF_PLANE='ECLIPTIC',
OUT_UNITS='AU-D', requested directly over Requests (no astroquery).
"""
from __future__ import annotations

from solar_radar.models import Result, StateVector

SOURCE = "JPL Horizons"


def get_state_vector(designation: str, epoch_jd_tdb: float) -> Result[StateVector]:
    if not designation.strip():
        return Result.empty(SOURCE, "No designation entered.")
    return Result.not_implemented(SOURCE, "State-vector retrieval", phase=1)


def get_perturber_states(bodies: tuple[str, ...], epoch_jd_tdb: float) -> Result[list[StateVector]]:
    return Result.not_implemented(SOURCE, "Perturber state retrieval", phase=1)
