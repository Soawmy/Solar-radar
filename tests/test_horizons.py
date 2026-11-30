
"""Automated tests for JPL Horizons state-vector retrieval."""

from solar_radar import horizons
from solar_radar.models import Status


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def make_payload(epoch):
    return {
        "signature": {"version": "1.2"},
        "result": f"""
        $$SOE
        {epoch:.9f}, A.D. 2000-Jan-01 12:00:00.0000, 1.0, 2.0, 3.0, 0.1, 0.2, 0.3,
        $$EOE
        """,
    }


def test_get_state_vector_success(monkeypatch):
    captured = {}

    def fake_get(url, **kwargs):
        captured.update(kwargs)
        epoch = float(kwargs["params"]["TLIST"].strip("'"))
        return FakeResponse(make_payload(epoch))

    monkeypatch.setattr(horizons.requests, "get", fake_get)

    result = horizons.get_state_vector("99942", 2451545.0)

    assert result.status is Status.OK
    assert result.data.designation == "99942"
    assert result.data.position_au == (1.0, 2.0, 3.0)
    assert result.data.velocity_au_per_day == (0.1, 0.2, 0.3)
    assert result.data.epoch_jd_tdb == 2451545.0

    assert captured["params"]["COMMAND"] == "'99942;'"
    assert captured["params"]["CENTER"] == "'@0'"
    assert captured["params"]["OUT_UNITS"] == "'AU-D'"


def test_blank_designation_does_not_make_request(monkeypatch):
    def fail_request(*args, **kwargs):
        raise AssertionError("Unexpected network request")

    monkeypatch.setattr(horizons.requests, "get", fail_request)

    result = horizons.get_state_vector("  ", 2451545.0)

    assert result.status is Status.EMPTY


def test_jpl_api_error_is_reported(monkeypatch):
    payload = {
        "signature": {"version": "1.2"},
        "error": "No matching object found",
        "result": "No matching object found",
    }

    monkeypatch.setattr(
        horizons.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(payload),
    )

    result = horizons.get_state_vector(
        "not-a-real-asteroid", 2451545.0
    )

    assert result.status is Status.ERROR
    assert "No matching object found" in result.message


def test_get_perturber_states_success(monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        params = kwargs["params"]
        calls.append(params)

        epoch = float(params["TLIST"].strip("'"))
        return FakeResponse(make_payload(epoch))

    monkeypatch.setattr(horizons.requests, "get", fake_get)

    result = horizons.get_perturber_states(
        ("Sun", "Earth"), 2451545.0
    )

    assert result.status is Status.OK
    assert len(result.data) == 2

    assert result.data[0].designation == "Sun"
    assert result.data[1].designation == "Earth"

    assert calls[0]["COMMAND"] == "'10'"
    assert calls[1]["COMMAND"] == "'399'"

    assert all(
        body.epoch_jd_tdb == 2451545.0
        for body in result.data
    )


def test_unsupported_perturber_does_not_make_request(monkeypatch):
    def fail_request(*args, **kwargs):
        raise AssertionError("Unexpected network request")

    monkeypatch.setattr(horizons.requests, "get", fail_request)

    result = horizons.get_perturber_states(
        ("Pluto",), 2451545.0
    )

    assert result.status is Status.ERROR
    assert "Unsupported perturber" in result.message
