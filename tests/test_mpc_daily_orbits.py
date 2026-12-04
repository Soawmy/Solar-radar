from datetime import datetime, timezone

import pytest
from astropy.time import Time

from solar_radar.mpc_daily_orbits import (
    parse_mpc_daily_orbit_update_line,
    unpack_mpc_epoch_tt,
)

SAMPLE = (
    "K04M04N 19.4  0.15 K051U 137.218 126.374 "
    "204.481   3.331 0.19110   0.92233   2 X"
)

ISSUE = datetime(2004, 12, 23, 7, 11, tzinfo=timezone.utc)


def test_unpack_mpc_packed_epoch_k051u():
    decoded = unpack_mpc_epoch_tt("K051U")

    assert decoded == datetime(2005, 1, 30)
    assert Time(decoded, scale="tt").jd == pytest.approx(2453400.5)


def test_parse_daily_orbit_update_row():
    result = parse_mpc_daily_orbit_update_line(
        SAMPLE,
        mpec_code="2004-Y48",
        issue_datetime_utc=ISSUE,
    )

    assert result.designation == "2004 MN4"
    assert result.packed_designation == "K04M04N"
    assert result.packed_epoch == "K051U"
    assert result.epoch_tt_jd == pytest.approx(2453400.5)
    assert result.mean_anomaly_deg == pytest.approx(137.218)
    assert result.argument_perihelion_deg == pytest.approx(126.374)
    assert result.ascending_node_deg == pytest.approx(204.481)
    assert result.inclination_deg == pytest.approx(3.331)
    assert result.eccentricity == pytest.approx(0.19110)
    assert result.semimajor_axis_au == pytest.approx(0.92233)
    assert result.opposition_count == 2


def test_daily_orbit_mean_motion_is_explicitly_derived():
    result = parse_mpc_daily_orbit_update_line(
        SAMPLE,
        mpec_code="2004-Y48",
        issue_datetime_utc=ISSUE,
    )

    assert result.derived_mean_motion_deg_day > 0
    assert "derived" in result.mean_motion_source.lower()

    orbit = result.to_orbit_solution()
    assert orbit.mpec_code == "2004-Y48"
    assert orbit.epoch_tt_jd == pytest.approx(2453400.5)


@pytest.mark.parametrize("bad_epoch", ["K05DU", "K0510", "X051U", "K051W"])
def test_reject_invalid_packed_epoch(bad_epoch):
    with pytest.raises(ValueError):
        unpack_mpc_epoch_tt(bad_epoch)


def test_reject_non_apophis_row():
    with pytest.raises(ValueError, match="Apophis"):
        parse_mpc_daily_orbit_update_line(
            "00012 6.7 0.15 K051U 10 20 30 4 0.1 2.4 5 X",
            mpec_code="2004-Y48",
            issue_datetime_utc=ISSUE,
        )


def test_reject_naive_publication_datetime():
    with pytest.raises(ValueError, match="timezone-aware"):
        parse_mpc_daily_orbit_update_line(
            SAMPLE,
            mpec_code="2004-Y48",
            issue_datetime_utc=datetime(2004, 12, 23, 7, 11),
        )


def test_october_day_30_is_valid_packed_epoch():
    assert unpack_mpc_epoch_tt("K05AU") == datetime(2005, 10, 30)
