"""Central configuration: public endpoints, HTTP settings, physical conventions.

All endpoints are free, public and keyless. Phase 0 makes NO network calls.
Endpoints with verified=False must be confirmed before Phase 1 code uses them.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Endpoint:
    name: str
    url: str
    purpose: str
    verified: bool = False


ENDPOINTS: dict[str, Endpoint] = {
    "mpc_neocp": Endpoint(
        "MPC NEO Confirmation Page",
        "https://www.minorplanetcenter.net/iau/NEO/toconfirm_tabular.html",
        "Newly reported, unconfirmed NEO candidates",
    ),
    "mpc_pccp": Endpoint(
        "MPC Possible Comet Confirmation Page",
        "https://www.minorplanetcenter.net/iau/NEO/pccp_tabular.html",
        "Newly reported possible comets",
    ),
    "mpc_orbits": Endpoint(
        "MPC Orbits API",
        "https://data.minorplanetcenter.net/api/get-orb",
        "MPC orbit solution by designation",
    ),
    "jpl_scout": Endpoint(
        "JPL Scout API",
        "https://ssd-api.jpl.nasa.gov/scout.api",
        "JPL orbit/hazard assessment of NEOCP objects",
    ),
    "jpl_sbdb": Endpoint(
        "JPL Small-Body Database API",
        "https://ssd-api.jpl.nasa.gov/sbdb.api",
        "Orbital elements with covariance",
    ),
    "jpl_cad": Endpoint(
        "JPL Close-Approach Data API",
        "https://ssd-api.jpl.nasa.gov/cad.api",
        "Reference close approaches (validation only)",
    ),
    "jpl_horizons": Endpoint(
        "JPL Horizons API",
        "https://ssd.jpl.nasa.gov/api/horizons.api",
        "Barycentric state vectors for bodies and perturbers",
    ),
}

HTTP_TIMEOUT_S = 30
USER_AGENT = "SolarRadar/0.0.1 (scientific research; python-requests)"

# Physical conventions: decided in Phase 0, implemented from Phase 2.
UNITS = ("AU", "day", "Msun")  # passed to rebound.Simulation.units
FRAME = "Solar System Barycentric, ecliptic J2000"
TIME_SCALE = "TDB"

INTEGRATORS = ("ias15", "trace", "mercurius", "whfast")  # verified on REBOUND 5.2.3
DEFAULT_PERTURBERS = (
    "Sun", "Mercury", "Venus", "Earth", "Moon",
    "Mars", "Jupiter", "Saturn", "Uranus", "Neptune",
)
