"""Fetch step: a failing chunk raises a named error and leaves no partial cache file."""

from datetime import date

import pytest

import energy_forecast.data.fetch as fetch


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_failing_chunk_names_source_and_leaves_no_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "RAW", tmp_path)
    monkeypatch.setattr(fetch.time, "sleep", lambda _: None)
    calls = {"n": 0}

    def flaky_get(url, params=None, timeout=None):
        calls["n"] += 1
        # First chunk succeeds, the second chunk always fails.
        if params and params.get("publishDateTimeFrom", "").startswith("2023-01-08"):
            raise fetch.requests.ConnectionError("boom")
        return _Resp({"data": [{"startTime": "2023-01-01T00:00:00Z", "demand": 1, "publishTime": "x"}]})

    monkeypatch.setattr(fetch.requests, "get", flaky_get)

    with pytest.raises(fetch.FetchError) as err:
        fetch.fetch_indo(date(2023, 1, 1), date(2023, 1, 14))
    assert "INDO chunk 2023-01-08" in str(err.value)
    assert not (tmp_path / "indo.parquet").exists()
    # Retries happened for the failing chunk (4 attempts) on top of the successful first chunk.
    assert calls["n"] == 1 + 4


def test_retry_then_success_writes_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "RAW", tmp_path)
    monkeypatch.setattr(fetch.time, "sleep", lambda _: None)
    attempts = {"n": 0}

    def transient(url, params=None, timeout=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise fetch.requests.ConnectionError("transient")
        return _Resp({"data": [{"startTime": "2023-01-01T00:00:00Z", "demand": 1, "publishTime": "x"}]})

    monkeypatch.setattr(fetch.requests, "get", transient)
    df = fetch.fetch_indo(date(2023, 1, 1), date(2023, 1, 7))
    assert len(df) == 1
    assert (tmp_path / "indo.parquet").exists()
