import numpy as np
import pytest

from solar_radar.historical_orbits import parse_mpec_orbit_text


SAMPLE_MPEC = """
MPEC 2004-Y25 : 2004 MN4
M.P.E.C. 2004-Y25 Issued 2004 Dec. 20, 06:22 UT

Orbital elements:
2004 MN4
Epoch 2005 Jan. 30.0 TT = JDT 2453400.5 MPC
M 137.33718              (2000.0)            P               Q
n   1.11290657     Peri.  126.27521     +0.87243599     +0.48813494
a   0.9222109      Node   204.53386     -0.46493852     +0.81377716
e   0.1906904      Incl.    3.32419     -0.15062407     +0.31542195
P   0.89           H   19.3           G   0.15           U   7

Residuals in seconds of arc
"""


def test_parse_mpec_orbit_and_all_paired_elements():
    orbit = parse_mpec_orbit_text(SAMPLE_MPEC)

    assert orbit.mpec_code == "2004-Y25"
    assert orbit.designation == "2004 MN4"
    assert orbit.epoch_tt_jd == 2453400.5
    assert orbit.mean_anomaly_deg == pytest.approx(137.33718)
    assert orbit.mean_motion_deg_day == pytest.approx(1.11290657)
    assert orbit.argument_perihelion_deg == pytest.approx(126.27521)
    assert orbit.semimajor_axis_au == pytest.approx(0.9222109)
    assert orbit.ascending_node_deg == pytest.approx(204.53386)
    assert orbit.eccentricity == pytest.approx(0.1906904)
    assert orbit.inclination_deg == pytest.approx(3.32419)
    assert orbit.issue_datetime_utc.isoformat() == "2004-12-20T06:22:00+00:00"

    state = orbit.heliocentric_state_ecliptic()
    assert state.shape == (6,)
    assert np.isfinite(state).all()
    assert 0.7 < np.linalg.norm(state[:3]) < 1.2


def test_orbit_can_be_evaluated_at_publication_epoch():
    orbit = parse_mpec_orbit_text(SAMPLE_MPEC)

    state_at_element_epoch = orbit.heliocentric_state_ecliptic()
    state_at_publication = orbit.heliocentric_state_ecliptic(
        orbit.issue_epoch_tdb_jd
    )

    assert np.isfinite(state_at_publication).all()
    assert not np.allclose(state_at_element_epoch, state_at_publication)


def test_parser_rejects_missing_orbital_elements():
    with pytest.raises(ValueError, match="orbital-elements"):
        parse_mpec_orbit_text(
            "MPEC 2004-Y25 : 2004 MN4\nIssued 2004 Dec. 20, 06:22 UT"
        )


def test_parser_rejects_non_elliptic_orbit():
    malformed = SAMPLE_MPEC.replace(
        "e   0.1906904",
        "e   1.1906904",
    )

    with pytest.raises(ValueError, match="elliptic"):
        parse_mpec_orbit_text(malformed)
