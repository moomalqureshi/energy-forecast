"""Backtest: no look-ahead in training, metric definitions, shared evaluation set, smoke gate."""

import json
from datetime import date

import numpy as np
import pandas as pd
from tests.conftest import make_panel, needs_panel, needs_results

import energy_forecast.backtest.metrics as metrics_mod
import energy_forecast.backtest.run as run_mod
import energy_forecast.backtest.smoke as smoke_mod
from energy_forecast.backtest.metrics import bias, load_forecasts, mae, mape, rmse, segment_table
from energy_forecast.backtest.run import months, run_backtest
from energy_forecast.config import PROCESSED, RESULTS


def test_training_uses_only_days_before_each_forecast_month(monkeypatch):
    panel = make_panel(days=120, start="2024-01-01")
    seen = []
    real = run_mod.training_rows

    def spy(feats, month_start):
        out = real(feats, month_start)
        seen.append((month_start, out["local_date"].max()))
        return out

    monkeypatch.setattr(run_mod, "training_rows", spy)
    run_backtest(panel, start=date(2024, 2, 1), end=date(2024, 3, 31))
    assert seen, "expected retraining to happen"
    for month_start, max_train_day in seen:
        assert max_train_day < month_start


def test_months_helper_covers_each_month_once():
    spans = list(months(date(2024, 1, 15), date(2024, 3, 2)))
    assert [s for s, _ in spans] == [date(2024, 1, 1), date(2024, 2, 1), date(2024, 3, 1)]


def test_metric_functions_match_hand_computed_values():
    actual = pd.Series([100.0, 200.0, 400.0])
    pred = pd.Series([110.0, 180.0, 400.0])
    e = pred - actual  # -> [10, -20, 0]
    assert mae(e) == (10 + 20 + 0) / 3
    assert np.isclose(rmse(e), np.sqrt((100 + 400 + 0) / 3))
    assert np.isclose(bias(actual, pred), ((100 - 110) + (200 - 180) + 0) / 3)  # actual-pred; + = under
    assert np.isclose(mape(actual, pred), (10 / 100 + 20 / 200 + 0) / 3 * 100)


def test_mape_excludes_zero_demand_hours():
    actual = pd.Series([0.0, 100.0])
    pred = pd.Series([5.0, 90.0])
    assert np.isclose(mape(actual, pred), 10.0)


def test_empty_segment_is_listed_with_zero_count_and_no_metrics():
    fc = pd.DataFrame(
        {
            "segment_all": 1,
            "peak": ["other", "other"],
            "day_type": ["weekday", "weekday"],
            "season": ["winter", "winter"],
            "temp_regime": pd.Categorical(
                ["mild (5-15C)", "mild (5-15C)"], categories=["cold (<5C)", "mild (5-15C)", "warm (>15C)"]
            ),
            "price_regime": pd.Categorical(
                ["0-100 GBP", "0-100 GBP"], categories=["negative", "0-100 GBP", ">100 GBP"]
            ),
            "actual": [100.0, 100.0],
            "naive7": [90.0, 110.0],
            "gbm_fc": [95.0, 105.0],
            "sbp": [60.0, 60.0],
            "ssp": [60.0, 60.0],
        }
    )
    seg = segment_table(fc)
    empty = seg[(seg["segment"] == "temperature") & (seg["level"] == "cold (<5C)")].iloc[0]
    assert empty["n"] == 0
    assert pd.isna(empty["gbm_fc_MAE"])


def test_all_candidates_scored_on_the_same_half_hours(tmp_path, monkeypatch):
    fc = pd.DataFrame(
        {
            "ts": pd.date_range("2024-01-01", periods=4, freq="30min", tz="UTC"),
            "local_date": ["2024-01-01"] * 4,
            "clock": ["00:00", "00:30", "01:00", "01:30"],
            "actual": [100.0, 110.0, 120.0, 130.0],
            "sbp": [50.0] * 4,
            "ssp": [50.0] * 4,
            "is_holiday": [0] * 4,
            "is_weekend": [0] * 4,
            "temp_fc_c": [10.0] * 4,
            "temp_obs_c": [10.0] * 4,
            "naive7": [90.0, np.nan, 100.0, 115.0],  # one half-hour has no baseline value
            "mean7": [95.0, 105.0, 110.0, 125.0],
            "gbm_fc": [99.0, 109.0, 121.0, 128.0],
            "gbm_noweather": [98.0, 108.0, 119.0, 127.0],
            "gbm_obs": [99.5, 109.5, 120.5, 129.5],
        }
    )
    tmp_path.mkdir(exist_ok=True)
    fc.to_parquet(tmp_path / "forecasts.parquet")
    monkeypatch.setattr(metrics_mod, "PROCESSED", tmp_path)
    scored, excluded = load_forecasts(return_excluded=True)
    assert excluded == 1
    assert len(scored) == 3
    assert scored[["naive7", "mean7", "gbm_fc", "gbm_noweather", "gbm_obs"]].notna().all().all()


class _ConstantModel:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


@needs_panel
def test_smoke_passes_on_the_committed_snapshot():
    df = pd.read_parquet(PROCESSED / "half_hourly.parquet")
    result = smoke_mod.check(df)
    assert result["passed"] is True
    assert result["days"] == 120


@needs_panel
def test_smoke_fails_when_the_candidate_is_a_constant_predictor(monkeypatch):
    monkeypatch.setattr(run_mod, "make_model", lambda *a, **k: _ConstantModel())
    df = pd.read_parquet(PROCESSED / "half_hourly.parquet")
    result = smoke_mod.check(df)
    assert result["passed"] is False
    assert result["gbm_fc_MAE_MW"] > result["naive7_MAE_MW"]


@needs_results
def test_results_metadata_contains_required_keys():
    meta = json.loads((RESULTS / "metrics.json").read_text())["metadata"]
    for key in [
        "config_hash",
        "retrain_ids",
        "data_range",
        "evaluation_dates",
        "cut_off",
        "excluded_half_hours_missing_a_value",
        "candidates_scored_on_identical_half_hours",
    ]:
        assert key in meta, key
    assert meta["retrain_ids"][0].endswith("-2024-01-01")
