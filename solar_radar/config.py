"""Central configuration: public endpoints, HTTP settings, and physical conventions.

JPL endpoints are queried on demand by the application.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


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
USER_AGENT = "SolarRadar/0.2.0 (scientific research; python-requests)"

# Physical conventions used by the numerical engines.
UNITS = ("AU", "day", "Msun")  # passed to rebound.Simulation.units
FRAME = "Solar System Barycentric, ecliptic J2000"
TIME_SCALE = "TDB"

INTEGRATORS = ("ias15", "trace", "mercurius", "whfast")  # verified on REBOUND 5.2.3
PHYSICS_MODELS = ("newtonian", "gr_full")
DEFAULT_ENGINE = "assist"
DEFAULT_INTEGRATOR = "ias15"
DEFAULT_PHYSICS_MODEL = "newtonian"
DEFAULT_OUTPUT_STEP_DAYS = 1.0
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


def load_object_nongrav_parameters(
    designation: str,
) -> tuple[tuple[float, float, float] | None, dict]:
    """Load provenance-aware JPL SBDB non-gravitational parameters.

    Currently this supports only Apophis (99942) from the documented cache
    created by Solar Radar's ASSIST workflow. Arbitrary designations never
    inherit these object-specific values.
    """
    clean = designation.strip().casefold()
    if clean not in {"99942", "apophis"}:
        return None, {
            "available": False,
            "reason": "Non-gravitational parameters are not approved for this object.",
        }

    cache = (
        Path.home()
        / ".cache"
        / "solar-radar-assist"
        / "sbdb"
        / "99942_covariance.json"
    )
    if not cache.is_file():
        return None, {
            "available": False,
            "reason": "No Apophis A1/A2/A3 parameter cache is available.",
            "cache_path": str(cache),
        }

    try:
        payload = json.loads(cache.read_text())
        parameters = {
            str(item["name"]).upper(): item
            for item in payload.get("model_parameters", [])
            if isinstance(item, dict) and item.get("name")
        }
        units = {
            name: str(parameters[name].get("units") or "")
            for name in ("A1", "A2", "A3")
            if name in parameters
        }
        if "A1" not in parameters or "A2" not in parameters:
            return None, {
                "available": False,
                "reason": "Apophis cache lacks A1/A2 or has unsupported units.",
                "cache_path": str(cache),
            }
        a1 = float(parameters["A1"]["value"])
        a2 = float(parameters["A2"]["value"]) if "A2" in parameters else 0.0
        a3 = float(parameters["A3"]["value"]) if "A3" in parameters else 0.0
        if units.get("A1") != "au/d^2" or units.get("A3", "au/d^2") != "au/d^2":
            return None, {
                "available": False,
                "reason": "Apophis cache parameter units are unsupported.",
                "cache_path": str(cache),
            }
        epoch = payload.get("covariance_epoch_jd_tdb")
        if epoch is None:
            return None, {
                "available": False,
                "reason": "Apophis cache has no parameter/covariance epoch.",
                "cache_path": str(cache),
            }
        return (a1, a2, a3), {
            "available": True,
            "designation": "99942",
            "epoch_jd_tdb": float(epoch),
            "time_scale": "TDB",
            "units": "AU/day^2",
            "parameters": {"A1": a1, "A2": a2, "A3": a3},
            "source": "JPL SBDB cached model_parameters",
            "cache_path": str(cache),
        }
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return None, {
            "available": False,
            "reason": f"Apophis cache could not be validated: {type(exc).__name__}",
            "cache_path": str(cache),
        }
