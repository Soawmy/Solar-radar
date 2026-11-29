"""Minor Planet Center client.

Phase 1 plan:
- fetch_neocp(): parse the NEO Confirmation Page (newly reported NEO candidates)
- fetch_pccp(): parse the Possible Comet Confirmation Page
- fetch_orbit(): MPC orbit solution by designation
"""
from __future__ import annotations

from solar_radar.models import OrbitalElements, Result, SmallBody

SOURCE = "MPC"


def fetch_neocp() -> Result[list[SmallBody]]:
    return Result.not_implemented(SOURCE, "NEOCP retrieval", phase=1)


def fetch_pccp() -> Result[list[SmallBody]]:
    return Result.not_implemented(SOURCE, "Possible-comet retrieval", phase=1)


def fetch_orbit(designation: str) -> Result[OrbitalElements]:
    return Result.not_implemented(SOURCE, "MPC orbit lookup", phase=1)
