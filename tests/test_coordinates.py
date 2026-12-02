import math

import pytest

from solar_radar.coordinates import (
    J2000_OBLIQUITY_RAD,
    ecliptic_to_equatorial,
    equatorial_to_ecliptic,
)


def test_ecliptic_equatorial_round_trip():
    original = (1.25, -0.75, 0.42)

    equatorial = ecliptic_to_equatorial(original)
    restored = equatorial_to_ecliptic(equatorial)

    assert restored == pytest.approx(original, abs=1e-14)


def test_rotation_preserves_x_component():
    original = (2.0, 3.0, 4.0)

    result = ecliptic_to_equatorial(original)

    assert result[0] == original[0]


def test_rotation_preserves_vector_norm():
    original = (1.25, -0.75, 0.42)
    result = ecliptic_to_equatorial(original)

    original_norm = math.sqrt(sum(v * v for v in original))
    result_norm = math.sqrt(sum(v * v for v in result))

    assert result_norm == pytest.approx(original_norm, abs=1e-14)


@pytest.mark.parametrize(
    "invalid",
    [
        (1.0, 2.0),
        (1.0, 2.0, 3.0, 4.0),
        (1.0, float("nan"), 3.0),
        (1.0, float("inf"), 3.0),
    ],
)
def test_invalid_vectors_are_rejected(invalid):
    with pytest.raises(ValueError):
        ecliptic_to_equatorial(invalid)


def test_non_finite_obliquity_is_rejected():
    with pytest.raises(ValueError):
        ecliptic_to_equatorial((1.0, 2.0, 3.0), float("nan"))


def test_known_j2000_obliquity():
    assert math.degrees(J2000_OBLIQUITY_RAD) == pytest.approx(
        23.43929111111111
    )
