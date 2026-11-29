"""Close-encounter analysis on simulated trajectories.

Phase 3 plan: find local minima of the distance between the target and each
body (SciPy cubic spline + bounded minimisation), then cross-check against JPL CAD.
"""
from __future__ import annotations

from solar_radar.models import Encounter, Result, Trajectory

SOURCE = "Encounter analysis"


def find_close_approaches(
    target: Trajectory,
    others: list[Trajectory],
    threshold_au: float = 0.05,
) -> Result[list[Encounter]]:
    return Result.not_implemented(SOURCE, "Close-approach analysis", phase=3)
