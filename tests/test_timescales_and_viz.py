from datetime import datetime, timezone

import numpy as np
import pytest

from solar_radar.models import Trajectory
from solar_radar.timescales import utc_to_jd_tdb
from solar_radar.visualization import trajectory_figure


def test_j2000_epoch():
    # J2000.0 = 2000-01-01 12:00:00 TT = 11:58:55.816 UTC; TDB differs from TT by < 2 ms.
    jd = utc_to_jd_tdb(datetime(2000, 1, 1, 11, 58, 55, 816000, tzinfo=timezone.utc))
    assert jd == pytest.approx(2451545.0, abs=1e-7)


def test_naive_datetime_rejected():
    with pytest.raises(ValueError):
        utc_to_jd_tdb(datetime(2000, 1, 1))


def test_empty_figure_has_no_traces():
    assert len(trajectory_figure([]).data) == 0


def test_figure_plots_exactly_what_it_is_given():
    # Geometric test fixture for the plotting function only; never shown in the app.
    t = Trajectory(
        designation="fixture",
        times_jd_tdb=np.array([0.0, 1.0]),
        positions_au=np.array([[0, 0, 0], [1, 1, 1]], dtype=float),
        velocities_au_per_day=np.array([[0, 1, 0], [0, 1, 0]], dtype=float),
        frame="test",
)
    fig = trajectory_figure([t])
    assert len(fig.data) == 1 and list(fig.data[0].x) == [0.0, 1.0]
