"""Inference service: request rules (422), day-ahead output, startup failure, determinism, logs."""

import logging
import os
import subprocess
import sys
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from tests.conftest import needs_panel

from energy_forecast.config import PROCESSED, REPO_ROOT, TZ
from energy_forecast.serving.app import create_app
from energy_forecast.serving.service import ModelVersionError, load_model

pytestmark = needs_panel  # the request is built from the committed panel

LONDON = ZoneInfo(TZ)
TARGET = date(2025, 6, 2)


@pytest.fixture(scope="module")
def panel():
    return pd.read_parquet(PROCESSED / "half_hourly.parquet")


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


def _request(panel, target=TARGET):
    local = panel["ts"].dt.tz_convert(TZ).dt.date
    hist_days = [target - timedelta(days=k) for k in range(2, 9)]
    hist = panel[local.isin(hist_days)]
    wx = panel[local == target]
    issue = datetime(target.year, target.month, target.day, 10, 0, tzinfo=LONDON) - timedelta(days=1)
    return {
        "target_date": target.isoformat(),
        "issue_time": issue.isoformat(),
        "demand_history": [
            {"ts": t.isoformat(), "demand_mw": float(v)}
            for t, v in zip(hist["ts"], hist["demand_mw"], strict=True)
        ],
        "weather_forecast": [
            {"ts": t.isoformat(), "temp_c": float(a), "wind_kmh": float(b)}
            for t, a, b in zip(wx["ts"], wx["temp_fc_c"], wx["wind_fc_kmh"], strict=True)
        ],
    }


def test_valid_request_returns_48_half_hours_with_version_and_issue_time(client, panel):
    r = client.post("/forecast", json=_request(panel))
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["forecasts"]) == 48
    assert body["model_version"] == load_model().version
    assert body["issue_time"].startswith("2025-06-01T10:00:00")
    assert all(pd.notna(row["forecast_mw"]) for row in body["forecasts"])


def test_identical_requests_give_identical_forecasts(client, panel):
    req = _request(panel)
    assert (
        client.post("/forecast", json=req).json()["forecasts"]
        == client.post("/forecast", json=req).json()["forecasts"]
    )


def test_naive_timestamp_is_rejected(client, panel):
    req = _request(panel)
    req["demand_history"][0]["ts"] = "2025-05-25T00:00:00"
    r = client.post("/forecast", json=req)
    assert r.status_code == 422
    assert "timezone information is required" in r.text


def test_negative_demand_is_rejected_and_names_the_timestamp(client, panel):
    req = _request(panel)
    bad_ts = req["demand_history"][5]["ts"]
    req["demand_history"][5]["demand_mw"] = -10.0
    r = client.post("/forecast", json=req)
    assert r.status_code == 422
    assert bad_ts[:16] in r.json()["detail"]


def test_demand_on_the_day_before_target_breaks_the_cutoff(client, panel):
    req = _request(panel)
    req["demand_history"].append({"ts": "2025-06-01T12:00:00+01:00", "demand_mw": 25000.0})
    r = client.post("/forecast", json=req)
    assert r.status_code == 422
    assert "must end before 2025-06-01" in r.json()["detail"]


def test_missing_forecast_weather_is_rejected(client, panel):
    req = _request(panel)
    # Weather is hourly: remove both half-hours of the first hour, so that hour has no value.
    req["weather_forecast"] = req["weather_forecast"][2:]
    r = client.post("/forecast", json=req)
    assert r.status_code == 422
    assert "forecast weather missing" in r.json()["detail"]


def test_insufficient_history_names_the_missing_date_and_clock(client, panel):
    req = _request(panel)
    # Remove the seven-days-earlier value for 12:00 local.
    req["demand_history"] = [
        h
        for h in req["demand_history"]
        if not (
            h["ts"].startswith("2025-05-26") and "T11:00" in h["ts"] or h["ts"].startswith("2025-05-26T12:00")
        )
    ]
    r = client.post("/forecast", json=req)
    assert r.status_code == 422
    assert "2025-05-26" in r.json()["detail"] and "12:00" in r.json()["detail"]


def test_wrong_issue_time_is_rejected(client, panel):
    req = _request(panel)
    req["issue_time"] = "2025-06-01T09:00:00+01:00"
    r = client.post("/forecast", json=req)
    assert r.status_code == 422
    assert "issue_time must be" in r.json()["detail"]


def test_health_reports_status_and_model_version(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_version"] == load_model().version
    assert body["config_hash"] and body["loaded_at"]


def test_missing_model_version_raises_at_load():
    with pytest.raises(ModelVersionError):
        load_model("00000000-1999-01-01")


def test_service_refuses_to_start_with_a_missing_version():
    env = dict(os.environ, ENERGY_FORECAST_MODEL_VERSION="00000000-1999-01-01")
    proc = subprocess.run(
        [sys.executable, "-c", "import energy_forecast.serving.app"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "00000000-1999-01-01" in proc.stderr


def test_logs_contain_no_demand_or_temperature_values(client, panel, caplog):
    req = _request(panel)
    req["demand_history"][0]["demand_mw"] = 31234.5678
    req["weather_forecast"][0]["temp_c"] = 17.123456
    caplog.set_level(logging.INFO, logger="energy_forecast.access")
    client.post("/forecast", json=req)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "method=POST" in text and "path=/forecast" in text
    assert "31234.5678" not in text and "17.123456" not in text
