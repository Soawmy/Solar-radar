import math

import numpy as np
import pytest

from solar_radar.config import GM_SUN_AU3_DAY2
from solar_radar.uncertainty import (
    finite_difference_state_jacobian,
    map_parameter_covariance,
    orbital_elements_to_cartesian,
    position_uncertainty_ellipsoid,
)


def circular_elements():
    return {
        "e": 0.0,
        "q": 1.0,
        "tp": 2451545.0,
        "node": 0.0,
        "peri": 0.0,
        "i": 0.0,
    }


def test_circular_orbit_state_at_perihelion():
    state = orbital_elements_to_cartesian(
        circular_elements(),
        2451545.0,
    )

    assert state[:3] == pytest.approx((1.0, 0.0, 0.0))
    assert state[3:] == pytest.approx(
        (0.0, math.sqrt(GM_SUN_AU3_DAY2), 0.0)
    )


def test_orbital_rotation_changes_orientation():
    elements = circular_elements()
    elements["peri"] = 90.0

    state = orbital_elements_to_cartesian(elements, 2451545.0)

    assert state[:3] == pytest.approx((0.0, 1.0, 0.0), abs=1e-12)


def test_orbital_jacobian_is_finite_six_by_six():
    elements = {
        "e": 0.191,
        "q": 0.746,
        "tp": 2459000.0,
        "node": 204.0,
        "peri": 126.0,
        "i": 3.3,
    }

    jacobian = finite_difference_state_jacobian(elements, 2459215.5)

    assert jacobian.shape == (6, 6)
    assert np.all(np.isfinite(jacobian))


def test_non_elliptic_orbit_is_rejected():
    elements = circular_elements()
    elements["e"] = 1.2

    with pytest.raises(ValueError, match="elliptic"):
        orbital_elements_to_cartesian(elements, 2451545.0)


def test_covariance_mapping_matches_linear_algebra():
    jacobian = np.eye(6)
    covariance = np.eye(6) * 0.25

    result = map_parameter_covariance(jacobian, covariance)

    assert result == pytest.approx(covariance)


def test_uncertainty_ellipsoid_returns_descending_axes():
    covariance = np.diag([9.0, 4.0, 1.0, 0.1, 0.2, 0.3])

    result = position_uncertainty_ellipsoid(covariance)

    axes = result["principal_axes_1sigma_km"]

    assert axes[0] > axes[1] > axes[2]
    assert len(result["principal_directions"]) == 3


def test_invalid_covariance_shape_is_rejected():
    with pytest.raises(ValueError, match="shape"):
        position_uncertainty_ellipsoid(np.eye(3))
