import numpy as np
import pytest

from solar_radar.visualization import (
    uncertainty_figure,
    uncertainty_growth_figure,
)


def sample_report():
    return {
        "target": "99942",
        "engine": "ASSIST",
        "physics_model": "gr_full",
        "results": [
            {
                "days_since_covariance_epoch": 100.0,
                "uncertainty": {
                    "principal_axes_1sigma_km": [3.0, 2.0, 1.0],
                    "principal_directions": np.eye(3).tolist(),
                },
            },
            {
                "days_since_covariance_epoch": 115.0,
                "uncertainty": {
                    "principal_axes_1sigma_km": [4.0, 2.5, 1.2],
                    "principal_directions": np.eye(3).tolist(),
                },
            },
        ],
    }


def test_uncertainty_figure_renders_a_real_ellipsoid():
    fig = uncertainty_figure(sample_report(), 0)

    surfaces = [trace for trace in fig.data if trace.type == "surface"]
    assert len(surfaces) == 1
    assert fig.layout.scene.xaxis.title.text == "ΔX [km]"
    assert len(fig.data) == 5


def test_uncertainty_growth_figure_has_three_principal_axes():
    fig = uncertainty_growth_figure(sample_report())

    assert len(fig.data) == 3
    assert list(fig.data[0].x) == [0.0, 15.0]
    assert list(fig.data[0].y) == [3.0, 4.0]


def test_uncertainty_figure_rejects_non_orthonormal_directions():
    report = sample_report()
    report["results"][0]["uncertainty"]["principal_directions"] = [
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]

    with pytest.raises(ValueError, match="orthonormal"):
        uncertainty_figure(report, 0)


def test_uncertainty_figure_rejects_invalid_axes():
    report = sample_report()
    report["results"][0]["uncertainty"]["principal_axes_1sigma_km"] = [
        3.0,
        0.0,
        1.0,
    ]

    with pytest.raises(ValueError, match="invalid values"):
        uncertainty_figure(report, 0)
