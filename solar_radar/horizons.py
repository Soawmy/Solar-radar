
"""JPL Horizons state-vector retrieval."""
from __future__ import annotations

import csv
import io
import math

import requests

from solar_radar.config import (
    ENDPOINTS,
    FRAME,
    HTTP_TIMEOUT_S,
    USER_AGENT,
)
from solar_radar.models import Result, StateVector, Status

SOURCE = "JPL Horizons"


def get_state_vector(
    designation: str, epoch_jd_tdb: float
) -> Result[StateVector]:
    if not designation or not designation.strip():
        return Result.empty(SOURCE, "No designation entered.")

    target = designation.strip()

    if "'" in target:
        return Result(Status.ERROR, SOURCE, "Invalid designation.")

    try:
        epoch = float(epoch_jd_tdb)
        if not math.isfinite(epoch):
            raise ValueError
    except (TypeError, ValueError):
        return Result(Status.ERROR, SOURCE, "Invalid TDB Julian Date.")

    command = target if target.endswith(";") else f"{target};"

    params = {
        "format": "json",
        "COMMAND": f"'{command}'",
        "OBJ_DATA": "'NO'",
        "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'VECTORS'",
        "CENTER": "'@0'",
        "TLIST_TYPE": "'JD'",
        "TLIST": f"'{epoch:.9f}'",
        "TIME_TYPE": "'TDB'",
        "REF_PLANE": "'ECLIPTIC'",
        "REF_SYSTEM": "'ICRF'",
        "OUT_UNITS": "'AU-D'",
        "VEC_TABLE": "'2'",
        "VEC_LABELS": "'NO'",
        "VEC_CORR": "'NONE'",
        "CSV_FORMAT": "'YES'",
    }

    try:
        response = requests.get(
            ENDPOINTS["jpl_horizons"].url,
            params=params,
            timeout=HTTP_TIMEOUT_S,
            headers={"User-Agent": USER_AGENT},
        )
        response.raise_for_status()
        payload = response.json()

    except requests.RequestException as exc:
        return Result(Status.ERROR, SOURCE, f"JPL request failed: {exc}")
    except ValueError as exc:
        return Result(Status.ERROR, SOURCE, f"Invalid JPL response: {exc}")

    if not isinstance(payload, dict):
        return Result(Status.ERROR, SOURCE, "Unexpected JPL response.")

    signature = payload.get("signature")
    if not isinstance(signature, dict) or not signature.get("version"):
        return Result(Status.ERROR, SOURCE, "Missing JPL API signature.")

    if payload.get("error"):
        return Result(Status.ERROR, SOURCE, f"JPL error: {payload['error']}")

    result_text = payload.get("result")
    if not isinstance(result_text, str):
        return Result(Status.ERROR, SOURCE, "No result text returned.")

    start = result_text.find("$$SOE")
    end = result_text.find("$$EOE", start + 5)

    if start < 0 or end < 0:
        return Result(
            Status.ERROR,
            SOURCE,
            "JPL returned no state-vector table. Check the designation.",
        )

    rows = csv.reader(
        io.StringIO(result_text[start + 5:end])
    )

    for row in rows:
        if len(row) < 8:
            continue

        try:
            values = [float(row[0])]
            values.extend(float(value) for value in row[2:8])
        except ValueError:
            continue

        if len(values) != 7 or not all(
            math.isfinite(value) for value in values
        ):
            continue

        vector = StateVector(
            designation=target,
            epoch_jd_tdb=values[0],
            position_au=tuple(values[1:4]),
            velocity_au_per_day=tuple(values[4:7]),
            frame=FRAME,
            source=SOURCE,
        )

        return Result(
            Status.OK,
            SOURCE,
            f"Retrieved real state vector for {target}.",
            data=vector,
        )

    return Result(
        Status.ERROR,
        SOURCE,
        "JPL returned a table, but no valid state vector could be parsed.",
    )




def get_perturber_states_at_epochs(
    bodies: tuple[str, ...],
    epochs_jd_tdb: tuple[float, ...],
) -> Result[dict[str, list[StateVector]]]:
    """Retrieve multiple barycentric state vectors per body.

    Uses one JPL Horizons request per body and a discrete TLIST
    containing all requested TDB Julian Dates.
    """

    body_ids = {
        "sun": ("Sun", "10"),
        "mercury": ("Mercury", "199"),
        "venus": ("Venus", "299"),
        "earth": ("Earth", "399"),
        "moon": ("Moon", "301"),
        "mars": ("Mars", "4"),
        "jupiter": ("Jupiter", "5"),
        "saturn": ("Saturn", "6"),
        "uranus": ("Uranus", "7"),
        "neptune": ("Neptune", "8"),
    }

    if isinstance(bodies, (str, bytes)):
        return Result(
            Status.ERROR,
            SOURCE,
            "Perturbers must be supplied as a sequence of body names.",
        )

    try:
        requested_bodies = list(bodies)
    except TypeError:
        return Result(Status.ERROR, SOURCE, "Invalid perturber sequence.")

    if not requested_bodies:
        return Result.empty(SOURCE, "No perturber bodies requested.")

    normalized_bodies = []
    seen_bodies = set()

    for body in requested_bodies:
        if not isinstance(body, str) or not body.strip():
            return Result(Status.ERROR, SOURCE, "Invalid perturber name.")

        key = body.strip().casefold()

        if key not in body_ids:
            return Result(
                Status.ERROR,
                SOURCE,
                f"Unsupported perturber: {body}",
            )

        if key in seen_bodies:
            return Result(
                Status.ERROR,
                SOURCE,
                f"Duplicate perturber: {body}",
            )

        seen_bodies.add(key)
        normalized_bodies.append(body_ids[key])

    if isinstance(epochs_jd_tdb, (str, bytes)):
        return Result(
            Status.ERROR,
            SOURCE,
            "Epochs must be supplied as a sequence of TDB Julian Dates.",
        )

    try:
        raw_epochs = list(epochs_jd_tdb)
    except TypeError:
        return Result(Status.ERROR, SOURCE, "Invalid epoch sequence.")

    if not raw_epochs:
        return Result(Status.ERROR, SOURCE, "At least one epoch is required.")

    if len(raw_epochs) > 10000:
        return Result(
            Status.ERROR,
            SOURCE,
            "Horizons supports at most 10,000 discrete TLIST epochs.",
        )

    epochs = []

    for value in raw_epochs:
        try:
            epoch = float(value)
        except (TypeError, ValueError, OverflowError):
            return Result(Status.ERROR, SOURCE, "Invalid TDB Julian Date.")

        if not math.isfinite(epoch):
            return Result(Status.ERROR, SOURCE, "Epochs must be finite.")

        epochs.append(float(f"{epoch:.9f}"))

    if len(set(epochs)) != len(epochs):
        return Result(
            Status.ERROR,
            SOURCE,
            "Duplicate epochs are not supported.",
        )

    # Horizons requires individually quoted TLIST values.
    tlist = " ".join(f"'{epoch:.9f}'" for epoch in epochs)

    all_vectors: dict[str, list[StateVector]] = {}

    for name, body_id in normalized_bodies:
        params = {
            "format": "json",
            "COMMAND": f"'{body_id}'",
            "OBJ_DATA": "'NO'",
            "MAKE_EPHEM": "'YES'",
            "EPHEM_TYPE": "'VECTORS'",
            "CENTER": "'@0'",
            "TLIST_TYPE": "'JD'",
            "TLIST": tlist,
            "TIME_TYPE": "'TDB'",
            "REF_PLANE": "'ECLIPTIC'",
            "REF_SYSTEM": "'ICRF'",
            "OUT_UNITS": "'AU-D'",
            "VEC_TABLE": "'2'",
            "VEC_LABELS": "'NO'",
            "VEC_CORR": "'NONE'",
            "CSV_FORMAT": "'YES'",
        }

        try:
            response = requests.get(
                ENDPOINTS["jpl_horizons"].url,
                params=params,
                timeout=HTTP_TIMEOUT_S,
                headers={"User-Agent": USER_AGENT},
            )
            response.raise_for_status()
            payload = response.json()

        except (requests.RequestException, ValueError) as exc:
            return Result(
                Status.ERROR,
                SOURCE,
                f"Multi-epoch request failed for {name}: {exc}",
            )

        if not isinstance(payload, dict):
            return Result(
                Status.ERROR,
                SOURCE,
                f"Unexpected response for {name}.",
            )

        signature = payload.get("signature")

        if not isinstance(signature, dict) or not signature.get("version"):
            return Result(
                Status.ERROR,
                SOURCE,
                f"Missing API signature for {name}.",
            )

        if payload.get("error"):
            return Result(
                Status.ERROR,
                SOURCE,
                f"JPL error for {name}: {payload['error']}",
            )

        result_text = payload.get("result")

        if not isinstance(result_text, str):
            return Result(
                Status.ERROR,
                SOURCE,
                f"No result text returned for {name}.",
            )

        start = result_text.find("$$SOE")
        end = result_text.find("$$EOE", start + 5)

        if start < 0 or end < 0:
            return Result(
                Status.ERROR,
                SOURCE,
                f"No vector table returned for {name}.",
            )

        parsed_vectors = []

        rows = csv.reader(io.StringIO(result_text[start + 5:end]))

        for row in rows:
            if len(row) < 8:
                continue

            try:
                values = [float(row[0])]
                values.extend(float(value) for value in row[2:8])
            except (TypeError, ValueError, OverflowError):
                continue

            if len(values) != 7 or not all(
                math.isfinite(value) for value in values
            ):
                continue

            parsed_vectors.append(values)

        if len(parsed_vectors) != len(epochs):
            return Result(
                Status.ERROR,
                SOURCE,
                (
                    f"Expected {len(epochs)} reference states for {name}, "
                    f"but Horizons returned {len(parsed_vectors)}."
                ),
            )

        remaining = list(parsed_vectors)
        body_vectors = []

        for requested_epoch in epochs:
            matches = [
                (index, vector)
                for index, vector in enumerate(remaining)
                if abs(vector[0] - requested_epoch) <= 1e-8
            ]

            if len(matches) != 1:
                return Result(
                    Status.ERROR,
                    SOURCE,
                    (
                        f"Missing or ambiguous reference epoch for {name}: "
                        f"{requested_epoch:.9f}."
                    ),
                )

            index, vector = matches[0]
            remaining.pop(index)

            body_vectors.append(
                StateVector(
                    designation=name,
                    epoch_jd_tdb=vector[0],
                    position_au=tuple(vector[1:4]),
                    velocity_au_per_day=tuple(vector[4:7]),
                    frame=FRAME,
                    source=SOURCE,
                )
            )

        all_vectors[name] = body_vectors

    return Result(
        Status.OK,
        SOURCE,
        (
            f"Retrieved {len(all_vectors)} perturbers at "
            f"{len(epochs)} epochs."
        ),
        data=all_vectors,
    )


def get_perturber_states(
    bodies: tuple[str, ...], epoch_jd_tdb: float
) -> Result[list[StateVector]]:
    if not bodies:
        return Result.empty(SOURCE, "No perturber bodies requested.")

    body_ids = {
        "sun": ("Sun", "10"),
        "mercury": ("Mercury", "199"),
        "venus": ("Venus", "299"),
        "earth": ("Earth", "399"),
        "moon": ("Moon", "301"),
        "mars": ("Mars", "4"),
        "jupiter": ("Jupiter", "5"),
        "saturn": ("Saturn", "6"),
        "uranus": ("Uranus", "7"),
        "neptune": ("Neptune", "8"),
    }

    try:
        epoch = float(epoch_jd_tdb)
        if not math.isfinite(epoch):
            raise ValueError
    except (TypeError, ValueError):
        return Result(Status.ERROR, SOURCE, "Invalid TDB Julian Date.")

    requested = []
    seen = set()

    for body in bodies:
        if not isinstance(body, str) or not body.strip():
            return Result(Status.ERROR, SOURCE, "Invalid perturber name.")

        key = body.strip().casefold()

        if key not in body_ids:
            return Result(
                Status.ERROR,
                SOURCE,
                f"Unsupported perturber: {body}",
            )

        if key in seen:
            return Result(
                Status.ERROR,
                SOURCE,
                f"Duplicate perturber: {body}",
            )

        seen.add(key)
        requested.append(body_ids[key])

    vectors = []
    requested_epoch = float(f"{epoch:.9f}")

    for name, body_id in requested:
        params = {
            "format": "json",
            "COMMAND": f"'{body_id}'",
            "OBJ_DATA": "'NO'",
            "MAKE_EPHEM": "'YES'",
            "EPHEM_TYPE": "'VECTORS'",
            "CENTER": "'@0'",
            "TLIST_TYPE": "'JD'",
            "TLIST": f"'{epoch:.9f}'",
            "TIME_TYPE": "'TDB'",
            "REF_PLANE": "'ECLIPTIC'",
            "REF_SYSTEM": "'ICRF'",
            "OUT_UNITS": "'AU-D'",
            "VEC_TABLE": "'2'",
            "VEC_LABELS": "'NO'",
            "VEC_CORR": "'NONE'",
            "CSV_FORMAT": "'YES'",
        }

        try:
            response = requests.get(
                ENDPOINTS["jpl_horizons"].url,
                params=params,
                timeout=HTTP_TIMEOUT_S,
                headers={"User-Agent": USER_AGENT},
            )
            response.raise_for_status()
            payload = response.json()

        except (requests.RequestException, ValueError) as exc:
            return Result(
                Status.ERROR,
                SOURCE,
                f"Request failed for {name}: {exc}",
            )

        if not isinstance(payload, dict):
            return Result(
                Status.ERROR, SOURCE, f"Unexpected response for {name}."
            )

        signature = payload.get("signature")
        if not isinstance(signature, dict) or not signature.get("version"):
            return Result(
                Status.ERROR, SOURCE, f"Missing API signature for {name}."
            )

        if payload.get("error"):
            return Result(
                Status.ERROR,
                SOURCE,
                f"JPL error for {name}: {payload['error']}",
            )

        result_text = payload.get("result")

        if not isinstance(result_text, str):
            return Result(
                Status.ERROR, SOURCE, f"No result text returned for {name}."
            )

        start = result_text.find("$$SOE")
        end = result_text.find("$$EOE", start + 5)

        if start < 0 or end < 0:
            return Result(
                Status.ERROR, SOURCE, f"No vector table returned for {name}."
            )

        rows = csv.reader(
            io.StringIO(result_text[start + 5:end])
        )

        vector = None

        for row in rows:
            if len(row) < 8:
                continue

            try:
                values = [float(row[0])]
                values.extend(float(value) for value in row[2:8])
            except ValueError:
                continue

            if len(values) != 7 or not all(
                math.isfinite(value) for value in values
            ):
                continue

            vector = values
            break

        if vector is None:
            return Result(
                Status.ERROR,
                SOURCE,
                f"Could not parse a valid vector for {name}.",
            )

        if abs(vector[0] - requested_epoch) > 1e-8:
            return Result(
                Status.ERROR,
                SOURCE,
                f"Epoch mismatch for {name}.",
            )

        vectors.append(
            StateVector(
                designation=name,
                epoch_jd_tdb=vector[0],
                position_au=tuple(vector[1:4]),
                velocity_au_per_day=tuple(vector[4:7]),
                frame=FRAME,
                source=SOURCE,
            )
        )

    return Result(
        Status.OK,
        SOURCE,
        f"Retrieved {len(vectors)} perturber state vectors from JPL Horizons.",
        data=vectors,
    )
