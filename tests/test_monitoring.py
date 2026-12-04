"""Monitoring: daily errors, rolling ratio, drift and alerts on small hand-checked fixtures."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from energy_forecast.config import load_config
from energy_forecast.monitoring.monitor import build_report, daily_errors, drift, rolling_ratio

START = date(2025, 12, 1)
CFG = load_config()


def _day_rows(day, forecast=20000.0, offset=100.0, periods=48, temp=10.0):
    clocks = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 30)][:periods]
    actual = [forecast + offset] * periods
    return pd.DataFrame(
        {
            "local_date": [day] * periods,
            "clock": clocks,
            "forecast": [forecast] * periods,
            "actual": actual,
            "temp_fc_c": [temp] * periods,
            "wind_fc_kmh": [20.0] * periods,
        }
    )


def _history(days=10, offset=100.0, temp=10.0, uncovered_last=0):
    frames = []
    for k in range(days):
        d = START + timedelta(days=k)
        f = _day_rows(d, offset=offset, temp=temp)
        if k >= days - uncovered_last:
            f["actual"] = np.nan
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def test_complete_day_error_record_uses_all_half_hours():
    rec = daily_errors(_day_rows(START, offset=100.0)).iloc[0]
    assert rec["complete"] and rec["covered_half_hours"] == 48
    assert rec["mae_MW"] == 100.0
    assert rec["bias_MW"] == 100.0  # actual - forecast: under-forecast
    assert np.isclose(rec["mape_pct"], 100 / 20100 * 100, atol=0.01)


def test_partial_day_is_marked_and_reports_coverage():
    f = _day_rows(START, offset=100.0)
    f.loc[24:, "actual"] = np.nan  # only the first 24 half-hours have actuals
    rec = daily_errors(f).iloc[0]
    assert not rec["complete"]
    assert rec["covered_half_hours"] == 24
    assert rec["mae_MW"] == 100.0  # computed on covered half-hours only


def test_rolling_ratio_is_trailing_mae_over_backtest_mae():
    hist = _history(days=8, offset=1500.0)
    errors = daily_errors(hist)
    as_of = START + timedelta(days=7)
    ratio = rolling_ratio(errors, hist, as_of, window=7, backtest_mae=1244.7)
    assert np.isclose(ratio, 1500.0 / 1244.7)


def test_rolling_ratio_needs_seven_complete_days():
    hist = _history(days=8, offset=1500.0, uncovered_last=2)
    errors = daily_errors(hist)
    assert rolling_ratio(errors, hist, START + timedelta(days=7), 7, 1244.7) is None


def _ref():
    return {"temp_fc_c": {"mean": 10.0, "sd": 5.0}, "wind_fc_kmh": {"mean": 20.0, "sd": 4.0}}


def _window_actuals(temp, end, days=14):
    frames = []
    for k in range(days):
        d = end - timedelta(days=k)
        frames.append(_day_rows(d, temp=temp))
    return pd.concat(frames, ignore_index=True)


def test_shifted_temperature_is_drifted_and_unshifted_is_not():
    end = START + timedelta(days=30)
    shifted = drift(_window_actuals(temp=15.0, end=end), end, 14, _ref(), 0.5)
    assert shifted["temp_fc_c"]["drifted"] is True
    assert np.isclose(shifted["temp_fc_c"]["standardised_shift"], 1.0)
    unshifted = drift(_window_actuals(temp=10.1, end=end), end, 14, _ref(), 0.5)
    assert unshifted["temp_fc_c"]["drifted"] is False


def _report(actuals_offset, days=10, uncovered_last=0, temp=10.0, backtest_mae=1244.7):
    hist = _history(days=days, offset=actuals_offset, temp=temp, uncovered_last=uncovered_last)
    fc = hist[["local_date", "clock", "forecast"]].copy()
    act = hist[["local_date", "clock", "actual", "temp_fc_c", "wind_fc_kmh"]].copy()
    as_of = START + timedelta(days=days - 1)
    return build_report(fc, act, as_of, backtest_mae, _ref(), CFG)


def test_each_alert_type_is_produced_by_its_fixture():
    # Trailing MAE of 2,000 MW against a backtest MAE of 1,244.7 MW gives a ratio of 1.61, above the 1.3 threshold.
    ratio_report = _report(actuals_offset=2000.0)
    assert any(
        a["metric"] == "rolling_mae_ratio" and a["severity"] == "warning" for a in ratio_report["alerts"]
    )

    drift_report = _report(actuals_offset=100.0, temp=20.0)
    assert any(
        a["metric"] == "drift:temp_fc_c" and a["severity"] == "warning" for a in drift_report["alerts"]
    )

    gap_report = _report(actuals_offset=100.0, uncovered_last=2)
    info = [a for a in gap_report["alerts"] if a["metric"] == "missing_actuals"]
    assert info and info[0]["severity"] == "info"


def test_no_alerts_for_a_healthy_fixture():
    report = _report(actuals_offset=100.0)
    assert report["alerts"] == []


def test_report_has_errors_drift_and_alerts_sections():
    report = _report(actuals_offset=100.0)
    for key in ["errors", "drift", "alerts"]:
        assert key in report
    assert {"local_date", "mae_MW", "bias_MW", "complete"} <= set(report["errors"][0])
