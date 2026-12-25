"""Exercise API result memory/expiry limits and bounded client tracking."""

from collections import OrderedDict

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from solar_radar import api


@pytest.fixture
def empty_result_store(monkeypatch):
    monkeypatch.setattr(api, "_predictions", OrderedDict())
    monkeypatch.setattr(api, "_backtests", OrderedDict())
    monkeypatch.setattr(api, "_retained_result_bytes", 0)


def test_total_storage_budget_evicts_old_results_and_preserves_new_retrieval(
    monkeypatch, empty_result_store,
):
    with api._result_lock:
        api._request_timestamps.clear()
    monkeypatch.setattr(api, "MAX_RETAINED_RESULT_BYTES", 1_000_000)
    api._store_result(api._predictions, "old", {"prediction_id": "old", "value": "x" * 100})
    old_size = api._predictions["old"]["retained_bytes"]
    monkeypatch.setattr(api, "MAX_RETAINED_RESULT_BYTES", old_size + 20)
    api._store_result(api._predictions, "new", {"prediction_id": "new", "value": "x" * 100})

    assert "old" not in api._predictions
    assert api._retained_result_bytes <= api.MAX_RETAINED_RESULT_BYTES
    assert TestClient(api.app).get("/api/v1/predictions/new").json()["prediction_id"] == "new"
    assert TestClient(api.app).get("/api/v1/predictions/old").status_code == 404


def test_single_result_over_budget_returns_meaningful_http_error(
    monkeypatch, empty_result_store,
):
    monkeypatch.setattr(api, "MAX_RETAINED_RESULT_BYTES", 64)
    with pytest.raises(HTTPException) as error:
        api._store_result(api._backtests, "large", {"value": "x" * 1000})
    assert error.value.status_code == 413
    assert "memory budget" in error.value.detail
    assert not api._backtests


def test_expired_result_is_removed_and_releases_accounted_memory(empty_result_store):
    api._store_result(api._backtests, "expired", {"backtest_id": "expired"})
    api._backtests["expired"]["_stored_at_monotonic"] -= api.RESULT_TTL_SECONDS + 1
    api._cleanup_result_storage()
    assert not api._backtests
    assert api._retained_result_bytes == 0
    assert TestClient(api.app).get("/api/v1/backtests/expired").status_code == 404


def test_rate_limit_client_registry_evicts_clients_at_its_bound(monkeypatch):
    monkeypatch.setattr(api, "MAX_RATE_LIMIT_CLIENTS", 2)
    monkeypatch.setattr(api, "RATE_LIMIT_MAX_REQUESTS", 30)
    with api._request_lock:
        api._request_timestamps.clear()
    for host in ("192.0.2.1", "192.0.2.2", "192.0.2.3"):
        TestClient(api.app, client=(host, 1234)).get("/api/v1/not-a-route")
    assert len(api._request_timestamps) <= 2
    with api._request_lock:
        api._request_timestamps.clear()
