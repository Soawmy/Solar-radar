from __future__ import annotations

from datetime import datetime, timezone

import pytest

from solar_radar.models import Status
from solar_radar.sources import nasa


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_cad_parses_records_and_uses_requested_interval(monkeypatch):
    captured = {}
    payload = {
        "signature": {"version": "1.5", "source": "NASA/JPL"},
        "fields": ["des", "orbit_id", "jd", "cd", "dist", "v_rel", "body"],
        "data": [["99942", "206", "2462240.407091595", "2029-Apr-13 21:46", "0.0002541", "7.42249", "Earth"]],
    }

    def fake_get(url, *, params, timeout, headers):
        captured["url"] = url
        captured["params"] = params
        captured["timeout"] = timeout
        return FakeResponse(payload)

    monkeypatch.setattr(nasa.requests, "get", fake_get)
    start = 2462000.5
    end = 2462300.5
    result = nasa.fetch_close_approach_reference("99942", start, end, dist_max_au=0.05, body="ALL")

    assert result.ok
    assert len(result.data) == 1
    assert result.data[0].designation == "99942"
    assert result.data[0].body == "Earth"
    assert result.data[0].distance_au == pytest.approx(0.0002541)
    assert result.data[0].relative_speed_km_s == pytest.approx(7.42249)
    assert captured["params"]["des"] == "99942"
    assert captured["params"]["body"] == "ALL"
    assert "date-min" in captured["params"] and "date-max" in captured["params"]


def test_cad_returns_empty_for_zero_records(monkeypatch):
    # JPL's documented zero-count response has no fields/data arrays.
    payload = {"signature": {"version": "1.5"}, "count": 0}
    monkeypatch.setattr(nasa.requests, "get", lambda *args, **kwargs: FakeResponse(payload))
    result = nasa.fetch_close_approach_reference("99942", 2460000.5, 2460001.5)
    assert result.status is Status.EMPTY


def test_cad_rejects_reversed_interval():
    result = nasa.fetch_close_approach_reference("99942", 2460001.5, 2460000.5)
    assert result.status is Status.ERROR
