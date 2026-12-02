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
PHYSICS_MODELS = ("newtonian", "gr_full")
DEFAULT_PERTURBERS = (
    "Sun", "Mercury", "Venus", "Earth", "Moon",
    "Mars", "Jupiter", "Saturn", "Uranus", "Neptune",
)


# JPL DE440 gravitational parameters (GM), in km^3/s^2.
# Mars through Neptune use planetary-system GM values,
# matching Horizons system-barycentre IDs 4, 5, 6, 7 and 8.

GM_KM3_S2 = {
    "Sun": 132712440041.279419,
    "Mercury": 22031.868551,
    "Venus": 324858.592000,
    "Earth": 398600.435507,
    "Moon": 4902.800118,
    "Mars": 42828.375816,
    "Jupiter": 126712764.100000,
    "Saturn": 37940584.841800,
    "Uranus": 5794556.400000,
    "Neptune": 6836527.100580,
}

# Exact IAU astronomical unit and seconds per day.
AU_KM = 149597870.700
SECONDS_PER_DAY = 86400.0
SPEED_OF_LIGHT_KM_S = 299792.458
SPEED_OF_LIGHT_AU_PER_DAY = (
    SPEED_OF_LIGHT_KM_S * SECONDS_PER_DAY / AU_KM
)

# Convert km^3/s^2 into AU^3/day^2.
GM_CONVERSION_FACTOR = SECONDS_PER_DAY**2 / AU_KM**3

# Solar gravitational parameter in REBOUND's numerical units.
GM_SUN_AU3_DAY2 = GM_KM3_S2["Sun"] * GM_CONVERSION_FACTOR

# Each body's mass expressed as a ratio to the Sun's mass.
# These ratios are used with GM_SUN_AU3_DAY2 as REBOUND's G.
REBOUND_MASSES_MSUN = {
    name: gm / GM_KM3_S2["Sun"]
    for name, gm in GM_KM3_S2.items()
}
