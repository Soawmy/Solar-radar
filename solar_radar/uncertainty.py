"""Orbital-element conversion and covariance transformation."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from solar_radar.config import GM_SUN_AU3_DAY2

ELEMENT_NAMES = ("e", "q", "tp", "node", "peri", "i")

FINITE_DIFFERENCE_STEPS = {
    "e": 1e-7,
    "q": 1e-7,
    "tp": 1e-4,
    "node": 1e-5,
    "peri": 1e-5,
    "i": 1e-5,
}

AU_KM = 149597870.700


def orbital_elements_to_cartesian(
    elements: Mapping[str, float],
    epoch_jd_tdb: float,
    mu: float = GM_SUN_AU3_DAY2,
) -> np.ndarray:
    """Convert elliptic heliocentric ecliptic elements to Cartesian state.

    Input elements:
        e: eccentricity
        q: perihelion distance, AU
        tp: time of perihelion passage, TDB JD
        node: longitude of ascending node, degrees
        peri: argument of perihelion, degrees
        i: inclination, degrees

    Output order:
        x, y, z, vx, vy, vz

    Position units are AU; velocity units are AU/day.
    """

    try:
        values = {name: float(elements[name]) for name in ELEMENT_NAMES}
        epoch = float(epoch_jd_tdb)
        mu = float(mu)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid or incomplete orbital elements.") from exc

    if not all(math.isfinite(v) for v in (*values.values(), epoch, mu)):
        raise ValueError("Orbital elements and epoch must be finite.")

    e = values["e"]
    q = values["q"]

    if not 0.0 <= e < 1.0:
        raise ValueError("Only elliptic orbits (0 <= e < 1) are supported.")

    if q <= 0.0 or mu <= 0.0:
        raise ValueError("Perihelion distance and gravitational parameter must be positive.")

    a = q / (1.0 - e)
    n = math.sqrt(mu / a**3)

    mean_anomaly = math.remainder(
        n * (epoch - values["tp"]),
        2.0 * math.pi,
    )

    eccentric_anomaly = mean_anomaly if e < 0.8 else math.copysign(
        math.pi, mean_anomaly or 1.0
    )

    for _ in range(100):
        residual = (
            eccentric_anomaly
            - e * math.sin(eccentric_anomaly)
            - mean_anomaly
        )
        derivative = 1.0 - e * math.cos(eccentric_anomaly)
        correction = residual / derivative
        eccentric_anomaly -= correction

        if abs(correction) < 2e-15:
            break
    else:
        raise ValueError("Kepler equation did not converge.")

    E = eccentric_anomaly
    root = math.sqrt(1.0 - e * e)
    denominator = 1.0 - e * math.cos(E)

    r_pf = np.array([
        a * (math.cos(E) - e),
        a * root * math.sin(E),
        0.0,
    ])

    v_pf = np.array([
        -a * n * math.sin(E) / denominator,
        a * n * root * math.cos(E) / denominator,
        0.0,
    ])

    node = math.radians(values["node"])
    peri = math.radians(values["peri"])
    inclination = math.radians(values["i"])

    cO, sO = math.cos(node), math.sin(node)
    cw, sw = math.cos(peri), math.sin(peri)
    ci, si = math.cos(inclination), math.sin(inclination)

    rotation = np.array([
        [
            cO * cw - sO * sw * ci,
            -cO * sw - sO * cw * ci,
            0.0,
        ],
        [
            sO * cw + cO * sw * ci,
            -sO * sw + cO * cw * ci,
            0.0,
        ],
        [
            sw * si,
            cw * si,
            0.0,
        ],
    ])

    state = np.concatenate((rotation @ r_pf, rotation @ v_pf))

    if not np.all(np.isfinite(state)):
        raise ValueError("Orbital-element conversion produced non-finite state.")

    return state


def finite_difference_state_jacobian(
    elements: Mapping[str, float],
    epoch_jd_tdb: float,
) -> np.ndarray:
    """Return d(Cartesian state)/d(e,q,tp,node,peri,i), shape (6,6)."""

    jacobian = np.zeros((6, 6), dtype=float)

    for column, name in enumerate(ELEMENT_NAMES):
        step = FINITE_DIFFERENCE_STEPS[name]

        plus = dict(elements)
        minus = dict(elements)

        plus[name] = float(plus[name]) + step
        minus[name] = float(minus[name]) - step

        plus_state = orbital_elements_to_cartesian(plus, epoch_jd_tdb)
        minus_state = orbital_elements_to_cartesian(minus, epoch_jd_tdb)

        jacobian[:, column] = (plus_state - minus_state) / (2.0 * step)

    if not np.all(np.isfinite(jacobian)):
        raise ValueError("Orbital-element Jacobian contains non-finite values.")

    return jacobian


def map_parameter_covariance(
    sensitivity: np.ndarray,
    parameter_covariance: np.ndarray,
) -> np.ndarray:
    """Map parameter covariance into Cartesian state covariance."""

    sensitivity = np.asarray(sensitivity, dtype=float)
    parameter_covariance = np.asarray(parameter_covariance, dtype=float)

    if sensitivity.ndim != 2:
        raise ValueError("Sensitivity matrix must be two-dimensional.")

    if parameter_covariance.shape != (
        sensitivity.shape[1],
        sensitivity.shape[1],
    ):
        raise ValueError("Parameter covariance does not match sensitivity matrix.")

    if not np.all(np.isfinite(sensitivity)):
        raise ValueError("Sensitivity matrix contains non-finite values.")

    if not np.all(np.isfinite(parameter_covariance)):
        raise ValueError("Parameter covariance contains non-finite values.")

    if not np.allclose(
        parameter_covariance,
        parameter_covariance.T,
        rtol=1e-8,
        atol=1e-30,
    ):
        raise ValueError("Parameter covariance is not symmetric.")

    result = sensitivity @ parameter_covariance @ sensitivity.T
    result = 0.5 * (result + result.T)

    if not np.all(np.isfinite(result)):
        raise ValueError("Propagated covariance is non-finite.")

    return result


def position_uncertainty_ellipsoid(
    state_covariance: np.ndarray,
) -> dict:
    """Extract 1-sigma position ellipsoid from a 6x6 state covariance."""

    covariance = np.asarray(state_covariance, dtype=float)

    if covariance.shape != (6, 6):
        raise ValueError("State covariance must have shape (6, 6).")

    position = 0.5 * (
        covariance[:3, :3] + covariance[:3, :3].T
    )

    eigenvalues, eigenvectors = np.linalg.eigh(position)

    scale = max(float(np.max(np.abs(eigenvalues))), np.finfo(float).tiny)

    if float(np.min(eigenvalues)) < -1e-9 * scale:
        raise ValueError("Position covariance is not positive semidefinite.")

    eigenvalues = np.clip(eigenvalues, 0.0, None)
    order = np.argsort(eigenvalues)[::-1]

    return {
        "sigma_x_au": float(math.sqrt(max(position[0, 0], 0.0))),
        "sigma_y_au": float(math.sqrt(max(position[1, 1], 0.0))),
        "sigma_z_au": float(math.sqrt(max(position[2, 2], 0.0))),
        "principal_axes_1sigma_km": (
            np.sqrt(eigenvalues[order]) * AU_KM
        ).tolist(),
        "principal_directions": eigenvectors[:, order].tolist(),
    }
