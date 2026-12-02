import numpy as np

from solar_radar import sbdb
from solar_radar.models import Status


def payload(matrix=None):
    if matrix is None:
        matrix = [
            [1.0, 0.1, 0.0, 0.0, 0.0, 0.0],
            [0.1, 2.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 5.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 6.0],
        ]

    return {
        "signature": {"version": "1.0"},
        "object": {"des": "99942"},
        "orbit": {
            "epoch": "2461200.5",
            "cov_epoch": "2459215.5",
            "orbit_id": "test",
            "soln_date": "2024-06-25",
            "pe_used": "DE441",
            "sb_used": "SB441-N16",
            "first_obs": "2004-03-15",
            "last_obs": "2022-04-09",
            "data_arc": "6599",
            "n_obs_used": "7370",
            "covariance": {
                "epoch": "2459215.5",
                "labels": ["e", "q", "tp", "node", "peri", "i"],
                "data": matrix,
            },
            "elements": [
                {"name": "e", "value": 0.191, "units": ""},
                {"name": "q", "value": 0.746, "units": "au"},
            ],
            "model_pars": [
                {
                    "name": "A1",
                    "value": 5e-13,
                    "sigma": 4.9e-13,
                    "units": "au/d2",
                    "kind": "E",
                }
            ],
        },
    }


def test_parse_full_covariance_and_metadata():
    result = sbdb.parse_covariance_payload(payload(), "99942")

    assert result.designation == "99942"
    assert result.epoch_jd_tdb == 2459215.5
    assert result.orbit_epoch_jd_tdb == 2461200.5
    assert result.labels == ("e", "q", "tp", "node", "peri", "i")
    assert result.matrix.shape == (6, 6)
    assert result.planetary_ephemeris == "DE441"
    assert result.small_body_ephemeris == "SB441-N16"
    assert result.observation_count == 7370
    assert result.model_parameters[0][0] == "A1"


def test_flat_full_matrix_is_reshaped():
    original = np.asarray(payload()["orbit"]["covariance"]["data"])
    flattened = original.reshape(-1).tolist()

    result_payload = payload(flattened)
    parsed = sbdb.parse_covariance_payload(result_payload, "99942")

    assert parsed.matrix.shape == (6, 6)
    assert np.allclose(parsed.matrix, original)


def test_covariance_is_symmetric():
    matrix = payload()["orbit"]["covariance"]["data"]
    matrix[0][1] = 0.5

    try:
        sbdb.parse_covariance_payload(payload(matrix), "99942")
    except ValueError as exc:
        assert "symmetric" in str(exc)
    else:
        raise AssertionError("Non-symmetric covariance was accepted.")


def test_indefinite_covariance_is_rejected():
    matrix = np.eye(6)
    matrix[0, 1] = 2.0
    matrix[1, 0] = 2.0

    try:
        sbdb.parse_covariance_payload(payload(matrix.tolist()), "99942")
    except ValueError as exc:
        assert "positive semidefinite" in str(exc)
    else:
        raise AssertionError("Indefinite covariance was accepted.")


def test_missing_covariance_is_rejected():
    data = payload()
    data["orbit"]["covariance"] = None

    try:
        sbdb.parse_covariance_payload(data, "99942")
    except ValueError as exc:
        assert "no covariance" in str(exc)
    else:
        raise AssertionError("Missing covariance was accepted.")


def test_invalid_labels_are_rejected():
    data = payload()
    data["orbit"]["covariance"]["labels"] = ["e", "e", "tp", "node", "peri", "i"]

    try:
        sbdb.parse_covariance_payload(data, "99942")
    except ValueError as exc:
        assert "duplicates" in str(exc)
    else:
        raise AssertionError("Duplicate labels were accepted.")


def test_api_request_uses_full_matrix(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return payload()

    def fake_get(url, params, timeout, headers):
        captured.update(params)
        return FakeResponse()

    monkeypatch.setattr(sbdb.requests, "get", fake_get)

    result = sbdb.get_orbital_covariance("99942")

    assert result.status is Status.OK
    assert captured["des"] == "99942"
    assert captured["cov"] == "mat"
    assert captured["full-prec"] == "true"


def test_mixed_unit_covariance_with_tiny_valid_variance_is_accepted():
    # A tiny variance can be valid even when another parameter's
    # variance is many orders of magnitude larger.
    matrix = np.eye(6)
    matrix[1, 1] = 1e-22
    matrix[0, 1] = 5e-12
    matrix[1, 0] = 5e-12

    parsed = sbdb.parse_covariance_payload(
        payload(matrix.tolist()),
        "99942",
    )

    assert parsed.matrix[1, 1] == 1e-22
    assert parsed.matrix[0, 1] == 5e-12


def test_solution_epoch_elements_normalize_jpl_short_names():
    data = payload()
    data["orbit"]["covariance"]["elements"] = [
        {"name": "e", "value": 0.191},
        {"name": "q", "value": 0.745},
        {"name": "tp", "value": 2459101.0},
        {"name": "om", "label": "node", "value": 204.0},
        {"name": "w", "label": "peri", "value": 126.0},
        {"name": "i", "value": 3.3},
    ]

    result = sbdb.parse_covariance_payload(data, "99942")
    elements = dict(
        (name, value)
        for name, value, units in result.elements
    )

    assert set(("e", "q", "tp", "node", "peri", "i")).issubset(elements)
    assert elements["node"] == 204.0
    assert elements["peri"] == 126.0
    assert result.elements_epoch_jd_tdb == result.epoch_jd_tdb
