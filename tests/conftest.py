"""Shared fixtures: a small synthetic half-hourly panel with the columns the pipeline expects.

Used only by tests. The real study data is never generated; it always comes from the cache.
"""

import numpy as np
import pandas as pd
import pytest

from energy_forecast.config import METRICS_JSON_PATH, PROCESSED, RESULTS
from energy_forecast.data.prepare import build_calendar

PANEL = PROCESSED / "half_hourly.parquet"
FORECASTS = PROCESSED / "forecasts.parquet"
needs_panel = pytest.mark.skipif(
    not PANEL.exists(), reason="half_hourly.parquet missing; run energy-forecast prepare"
)
needs_forecasts = pytest.mark.skipif(
    not (PANEL.exists() and FORECASTS.exists()),
    reason="forecasts.parquet missing; run energy-forecast pipeline",
)
needs_results = pytest.mark.skipif(
    not (RESULTS / "cost.json").exists() or not METRICS_JSON_PATH.exists(),
    reason="analysis results missing; run energy-forecast pipeline",
)


def make_panel(days: int = 40, start: str = "2024-03-01", seed: int = 0) -> pd.DataFrame:
    ts = pd.date_range(start, periods=days * 48, freq="30min", tz="UTC")
    rng = np.random.default_rng(seed)
    hour = ts.hour + ts.minute / 60.0
    temp = 10 + 5 * np.sin(2 * np.pi * np.arange(len(ts)) / (48 * 7)) + rng.normal(0, 0.5, len(ts))
    df = pd.DataFrame(
        {
            "ts": ts,
            "demand_mw": 25000 + 3000 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 200, len(ts)),
            "temp_fc_c": temp,
            "temp_obs_c": temp + rng.normal(0, 0.3, len(ts)),
            "wind_fc_kmh": 20 + rng.normal(0, 2, len(ts)),
            "wind_obs_kmh": 20 + rng.normal(0, 2, len(ts)),
            "sbp": 60.0,
            "ssp": 60.0,
            "apx_price": 60.0,
            "net_imbalance_mwh": 0.0,
        }
    )
    return build_calendar(df)


@pytest.fixture
def panel():
    return make_panel()
