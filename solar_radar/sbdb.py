"""JPL Small-Body Database covariance retrieval and validation."""

from __future__ import annotations

import math

import numpy as np
import requests

from solar_radar.config import HTTP_TIMEOUT_S, USER_AGENT
from solar_radar.models import OrbitalCovariance, Result, Status

SOURCE = "JPL SBDB"
ENDPOINT = "https://ssd-api.jpl.nasa.gov/sbdb.api"


def _number(value, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid numeric field: {field}") from exc

    if not math.isfinite(result):
        raise ValueError(f"Non-finite numeric field: {field}")

    return result


def _named_values(items, *, include_sigma=False, canonicalize_orbital_names=False):
    output = []

    for item in items or []:
        if not isinstance(item, dict):
            continue

        name = str(item.get("name") or item.get("label") or "").strip()
        if not name:
            continue

        if canonicalize_orbital_names:
            name = {"om": "node", "w": "peri"}.get(name, name)

        raw_value = item.get("value")
        value = None if raw_value is None else _number(raw_value, name)

        if include_sigma:
            raw_sigma = item.get("sigma")
            sigma = None if raw_sigma is None else _number(raw_sigma, name + ".sigma")
            output.append((
                name,
                value,
                sigma,
                item.get("units"),
                item.get("kind"),
            ))
        elif value is not None:
            output.append((
                name,
                value,
                str(item.get("units") or ""),
            ))

    return tuple(output)


def _matrix_from_covariance(data, labels):
    n = len(labels)

    if n < 6:
        raise ValueError(
            f"Expected at least six orbital parameters, received {n}."
        )

    try:
        matrix = np.asarray(data, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Covariance data is not numeric.") from exc

    if matrix.shape == (n * n,):
        matrix = matrix.reshape((n, n))

    if matrix.shape != (n, n):
        raise ValueError(
            f"Covariance shape {matrix.shape} does not match "
            f"{n} labels."
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Covariance contains non-finite values.")

    if not np.allclose(matrix, matrix.T, rtol=1e-8, atol=1e-30):
        raise ValueError("Covariance matrix is not symmetric.")

    matrix = 0.5 * (matrix + matrix.T)

    diagonal = np.diag(matrix)

    # Covariance parameters have different units and numerical scales.
    # Never compare their variances against one global magnitude threshold.
    if np.any(diagonal < 0.0):
        raise ValueError("Covariance contains a negative variance.")

    zero_variance = np.flatnonzero(diagonal == 0.0)

    for index in zero_variance:
        if np.any(matrix[index, :] != 0.0):
            raise ValueError(
                "Zero-variance covariance parameter has nonzero "
                "cross-covariance."
            )

    active = diagonal > 0.0

    if np.any(active):
        sigmas = np.sqrt(diagonal[active])

        # Convert mixed-unit covariance into a dimensionless
        # correlation matrix before checking positive semidefiniteness.
        correlation = matrix[np.ix_(active, active)] / np.outer(
            sigmas, sigmas
        )

        correlation = 0.5 * (correlation + correlation.T)

        minimum_eigenvalue = float(
            np.min(np.linalg.eigvalsh(correlation))
        )

        if minimum_eigenvalue < -1e-7:
            raise ValueError(
                "Covariance is not positive semidefinite; "
                f"minimum correlation eigenvalue is {minimum_eigenvalue}."
            )

    return matrix


def parse_covariance_payload(
    payload: dict,
    requested_designation: str,
) -> OrbitalCovariance:
    if not isinstance(payload, dict):
        raise ValueError("SBDB response must be a JSON object.")

    signature = payload.get("signature")
    if not isinstance(signature, dict) or not signature.get("version"):
        raise ValueError("SBDB response is missing its API signature.")

    if payload.get("error"):
        raise ValueError(str(payload["error"]))

    orbit = payload.get("orbit")
    if not isinstance(orbit, dict):
        raise ValueError("SBDB response does not contain orbit data.")

    covariance = orbit.get("covariance")
    if not isinstance(covariance, dict):
        raise ValueError(
            "JPL SBDB has no covariance available for this orbit."
        )

    labels = covariance.get("labels")
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(label, str) and label for label in labels)
    ):
        raise ValueError("Covariance parameter labels are missing or invalid.")

    if len(set(labels)) != len(labels):
        raise ValueError("Covariance parameter labels contain duplicates.")

    matrix = _matrix_from_covariance(covariance.get("data"), labels)

    epoch_value = covariance.get("epoch", orbit.get("cov_epoch"))
    covariance_epoch = _number(epoch_value, "covariance epoch")

    raw_orbit_epoch = orbit.get("epoch")
    orbit_epoch = (
        None if raw_orbit_epoch is None
        else _number(raw_orbit_epoch, "orbit epoch")
    )

    # SBDB's covariance.elements, when supplied, refers to the solution
    # epoch associated with the covariance. Ordinary orbit.elements may
    # refer to a different epoch. Preserve that distinction explicitly.
    covariance_elements = covariance.get("elements")
    if isinstance(covariance_elements, list):
        elements = _named_values(covariance_elements, canonicalize_orbital_names=True)
        elements_epoch = covariance_epoch
    else:
        elements = _named_values(orbit.get("elements", []), canonicalize_orbital_names=True)
        elements_epoch = orbit_epoch

    model_parameters = _named_values(
        orbit.get("model_pars", []),
        include_sigma=True,
    )

    raw_data_arc = orbit.get("data_arc")
    raw_observation_count = orbit.get("n_obs_used")

    return OrbitalCovariance(
        designation=requested_designation,
        epoch_jd_tdb=covariance_epoch,
        labels=tuple(labels),
        matrix=matrix,
        orbit_epoch_jd_tdb=orbit_epoch,
        elements_epoch_jd_tdb=elements_epoch,
        elements=elements,
        model_parameters=model_parameters,
        solution_date=orbit.get("soln_date"),
        planetary_ephemeris=orbit.get("pe_used"),
        small_body_ephemeris=orbit.get("sb_used"),
        first_observation=orbit.get("first_obs"),
        last_observation=orbit.get("last_obs"),
        data_arc_days=(
            None if raw_data_arc is None
            else _number(raw_data_arc, "data arc")
        ),
        observation_count=(
            None if raw_observation_count is None
            else int(raw_observation_count)
        ),
        orbit_id=(
            None if orbit.get("orbit_id") is None
            else str(orbit["orbit_id"])
        ),
    )


def get_orbital_covariance(
    designation: str,
) -> Result[OrbitalCovariance]:
    if not isinstance(designation, str) or not designation.strip():
        return Result.empty(SOURCE, "No asteroid designation supplied.")

    target = designation.strip()

    params = {
        "des": target,
        "cov": "mat",
        "full-prec": "true",
    }

    try:
        response = requests.get(
            ENDPOINT,
            params=params,
            timeout=HTTP_TIMEOUT_S,
            headers={"User-Agent": USER_AGENT},
        )
        response.raise_for_status()
        payload = response.json()

    except requests.RequestException as exc:
        return Result(Status.ERROR, SOURCE, f"SBDB request failed: {exc}")
    except ValueError as exc:
        return Result(Status.ERROR, SOURCE, f"Invalid SBDB JSON: {exc}")

    try:
        covariance = parse_covariance_payload(payload, target)
    except (TypeError, ValueError, OverflowError, np.linalg.LinAlgError) as exc:
        return Result(Status.ERROR, SOURCE, str(exc))

    return Result(
        Status.OK,
        SOURCE,
        (
            f"Retrieved {len(covariance.labels)}x"
            f"{len(covariance.labels)} covariance for {target} "
            f"at JD TDB {covariance.epoch_jd_tdb}."
        ),
        data=covariance,
    )
