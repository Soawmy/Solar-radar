"""NASA/JPL Solar System Dynamics client (Scout, SBDB, CAD).

Phase 1 plan:
- fetch_scout(): JPL Scout assessments of NEOCP objects
- fetch_sbdb_elements(): elements + covariance from the Small-Body Database
- fetch_close_approach_reference(): JPL CAD entries, used ONLY to validate our results
"""
from __future__ import annotations

from solar_radar.models import Encounter, OrbitalElements, Result, SmallBody

SOURCE = "JPL SSD"


def fetch_scout() -> Result[list[SmallBody]]:
    return Result.not_implemented(SOURCE, "Scout retrieval", phase=1)


def fetch_sbdb_elements(designation: str) -> Result[OrbitalElements]:
    return Result.not_implemented(SOURCE, "SBDB orbit lookup", phase=1)


def fetch_close_approach_reference(designation: str) -> Result[list[Encounter]]:
    return Result.not_implemented(SOURCE, "JPL CAD reference lookup", phase=1)
