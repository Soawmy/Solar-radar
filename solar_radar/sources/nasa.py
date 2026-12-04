"""NASA/JPL Solar System Dynamics clients used by Solar Radar."""
from __future__ import annotations

import math

import requests
from astropy.time import Time

from solar_radar.config import ENDPOINTS, HTTP_TIMEOUT_S, USER_AGENT
from solar_radar.models import Encounter, OrbitalElements, Result, SmallBody, Status

SOURCE = "JPL SSD"
CAD_API_VERSION = "1.5"


def fetch_scout() -> Result[list[SmallBody]]:
    return Result.not_implemented(SOURCE, "Scout retrieval", phase=2)


def fetch_sbdb_elements(designation: str) -> Result[OrbitalElements]:
    return Result.not_implemented(SOURCE, "SBDB orbit lookup", phase=2)


def _jd_to_utc_api_time(epoch_jd_tdb: float) -> str:
    """Convert a TDB JD to a UTC timestamp accepted by the CAD API."""
    value = float(epoch_jd_tdb)
    if not math.isfinite(value):
        raise ValueError("Epoch must be finite.")
    return Time(value, format="jd", scale="tdb").utc.datetime.strftime("%Y-%m-%dT%H:%M:%S")


def fetch_close_approach_reference(
    designation: str,
    start_epoch_jd_tdb: float | None = None,
    end_epoch_jd_tdb: float | None = None,
    *,
    dist_max_au: float = 0.05,
    body: str = "ALL",
) -> Result[list[Encounter]]:
    """Fetch JPL CAD close-approach references for the requested interval.

    This is an external reference dataset, not a result of Solar Radar's own
    numerical integration. CAD reports nominal close approaches from JPL's
    current small-body orbit solution.
    """
    if not isinstance(designation, str) or not designation.strip():
        return Result(Status.ERROR, SOURCE, "Enter an asteroid designation for JPL CAD lookup.")

    try:
        distance_limit = float(dist_max_au)
    except (TypeError, ValueError, OverflowError):
        return Result(Status.ERROR, SOURCE, "CAD distance limit must be numeric.")
    if not math.isfinite(distance_limit) or distance_limit <= 0:
        return Result(Status.ERROR, SOURCE, "CAD distance limit must be positive and finite.")

    if (start_epoch_jd_tdb is None) != (end_epoch_jd_tdb is None):
        return Result(Status.ERROR, SOURCE, "Supply both start and end epochs, or neither.")

    params = {
        "des": designation.strip(),
        "body": body,
        "dist-max": f"{distance_limit:.8g}",
        "sort": "date",
        "fullname": "true",
    }

    try:
        if start_epoch_jd_tdb is not None:
            start = _jd_to_utc_api_time(start_epoch_jd_tdb)
            end = _jd_to_utc_api_time(end_epoch_jd_tdb)
            if float(end_epoch_jd_tdb) < float(start_epoch_jd_tdb):
                return Result(Status.ERROR, SOURCE, "CAD end epoch must not precede its start epoch.")
            params["date-min"] = start
            params["date-max"] = end

        response = requests.get(
            ENDPOINTS["jpl_cad"].url,
            params=params,
            timeout=HTTP_TIMEOUT_S,
            headers={"User-Agent": USER_AGENT},
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        return Result(Status.ERROR, SOURCE, f"JPL CAD request failed: {exc}")
    except (ValueError, TypeError, OverflowError) as exc:
        return Result(Status.ERROR, SOURCE, f"Invalid JPL CAD request/response: {exc}")

    if not isinstance(payload, dict):
        return Result(Status.ERROR, SOURCE, "JPL CAD returned an unexpected response.")
    if payload.get("error"):
        return Result(Status.ERROR, SOURCE, f"JPL CAD error: {payload['error']}")

    signature = payload.get("signature")
    if not isinstance(signature, dict) or not signature.get("version"):
        return Result(Status.ERROR, SOURCE, "JPL CAD response is missing its API signature/version.")

    fields = payload.get("fields", [])
    rows = payload.get("data", []) or []
    if not isinstance(fields, list) or not isinstance(rows, list):
        return Result(Status.ERROR, SOURCE, "JPL CAD response has an invalid fields/data structure.")
    # The documented CAD zero-count response contains only signature/count,
    # with no fields or data arrays. Treat that as a valid empty result.
    if not rows and payload.get("count", 0) == 0:
        interval_message = "the requested interval" if start_epoch_jd_tdb is not None else "the CAD default date range"
        return Result.empty(
            SOURCE,
            f"No JPL CAD approaches within {distance_limit:g} AU for {designation.strip()} in {interval_message}.",
        )

    required = {"des", "jd", "dist", "v_rel"}
    if not required.issubset(fields):
        return Result(
            Status.ERROR,
            SOURCE,
            "JPL CAD response is missing required columns: " + ", ".join(sorted(required - set(fields))),
        )

    index = {name: fields.index(name) for name in fields}
    encounters: list[Encounter] = []
    try:
        for row in rows:
            if not isinstance(row, list) or len(row) < len(fields):
                continue
            encounter_designation = str(row[index["des"]] or designation).strip()
            epoch = float(row[index["jd"]])
            distance = float(row[index["dist"]])
            speed = float(row[index["v_rel"]])
            approach_body = str(row[index["body"]]).strip() if "body" in index and row[index["body"]] else body
            if not all(math.isfinite(value) for value in (epoch, distance, speed)):
                continue
            encounters.append(Encounter(
                designation=encounter_designation,
                body=approach_body,
                time_jd_tdb=epoch,
                distance_au=distance,
                relative_speed_km_s=speed,
            ))
    except (IndexError, TypeError, ValueError) as exc:
        return Result(Status.ERROR, SOURCE, f"Could not parse JPL CAD records: {exc}")

    if not encounters:
        interval_message = "the requested interval" if start_epoch_jd_tdb is not None else "the CAD default date range"
        return Result.empty(
            SOURCE,
            f"No JPL CAD approaches within {distance_limit:g} AU for {designation.strip()} in {interval_message}.",
        )

    version = signature.get("version", "unknown")
    return Result(
        Status.OK,
        SOURCE,
        f"Retrieved {len(encounters)} JPL CAD close-approach reference(s) (API {version}).",
        data=encounters,
    )
