"""Monitoring of a deployed day-ahead forecast from stored forecasts and stored actuals.

Inputs are plain tables, so the monitor runs without the inference service:
  forecasts: local_date, clock, forecast (MW)           the day-ahead forecasts that were issued
  actuals:   local_date, clock, actual (MW), temp_fc_c, wind_fc_kmh   published demand and weather
  reference: training-period mean and standard deviation of each weather input

Rules (see the forecast-monitoring spec):
  - daily error (MAE, MAPE, bias) is recorded for each forecast day; a day with missing actuals
    is marked partial and states how many half-hours it covers;
  - rolling ratio: MAE over the trailing 7 complete days divided by the backtest MAE of the
    deployed model version;
  - drift: the trailing 14-day mean of each weather input, shifted by the training mean and
    divided by the training SD, is flagged when its absolute value exceeds the threshold;
  - alerts: warning when the ratio exceeds its threshold or an input is drifted; info when the
    last N days have no actuals.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from energy_forecast.config import load_config

WEATHER_INPUTS = ["temp_fc_c", "wind_fc_kmh"]


def _mape(actual: pd.Series, forecast: pd.Series) -> float:
    keep = actual != 0
    return float(((actual - forecast).abs()[keep] / actual[keep]).mean() * 100)


def daily_errors(joined: pd.DataFrame) -> pd.DataFrame:
    """One record per forecast day. `joined` has forecast and actual aligned on local_date and clock."""
    rows = []
    for day, g in joined.groupby("local_date"):
        covered = g["actual"].notna()
        n_fc = len(g)
        n_cov = int(covered.sum())
        rec = {
            "local_date": str(day),
            "half_hours": n_fc,
            "covered_half_hours": n_cov,
            "complete": n_cov == n_fc,
            "mae_MW": None,
            "mape_pct": None,
            "bias_MW": None,
        }
        if n_cov:
            gg = g[covered]
            e = gg["actual"] - gg["forecast"]
            rec.update(
                mae_MW=round(float(e.abs().mean()), 1),
                mape_pct=round(_mape(gg["actual"], gg["forecast"]), 2),
                bias_MW=round(float(e.mean()), 1),  # actual - forecast: + = under-forecast
            )
        rows.append(rec)
    return pd.DataFrame(rows)


def rolling_ratio(
    errors: pd.DataFrame, joined: pd.DataFrame, as_of: date, window: int, backtest_mae: float
) -> float | None:
    """Pooled MAE over the trailing `window` complete days ending at as_of, divided by backtest MAE."""
    complete_days = set(errors.loc[errors["complete"], "local_date"])
    days = [str(as_of - timedelta(days=k)) for k in range(window)]
    if not all(d in complete_days for d in days):
        return None
    sel = joined[joined["local_date"].astype(str).isin(days) & joined["actual"].notna()]
    trailing_mae = float((sel["actual"] - sel["forecast"]).abs().mean())
    return trailing_mae / backtest_mae


def reference_stats(history: pd.DataFrame, train_end: date) -> dict[str, dict[str, float]]:
    """Mean and standard deviation of each weather input over the training period."""
    train = history[history["local_date"] <= train_end]
    return {c: {"mean": float(train[c].mean()), "sd": float(train[c].std())} for c in WEATHER_INPUTS}


def drift(actuals: pd.DataFrame, as_of: date, window: int, reference: dict, threshold: float) -> dict:
    start = as_of - timedelta(days=window - 1)
    recent = actuals[(actuals["local_date"] >= start) & (actuals["local_date"] <= as_of)]
    out = {}
    for c in WEATHER_INPUTS:
        ref = reference[c]
        shift = (float(recent[c].mean()) - ref["mean"]) / ref["sd"] if len(recent) else float("nan")
        out[c] = {
            "window_mean": round(float(recent[c].mean()), 3) if len(recent) else None,
            "reference_mean": round(ref["mean"], 3),
            "standardised_shift": round(shift, 3) if np.isfinite(shift) else None,
            "drifted": bool(np.isfinite(shift) and abs(shift) > threshold),
        }
    return out


def build_report(
    forecasts: pd.DataFrame,
    actuals: pd.DataFrame,
    as_of: date,
    backtest_mae: float,
    reference: dict,
    config: dict | None = None,
) -> dict:
    cfg = (config or load_config())["monitoring"]
    joined = forecasts.merge(
        actuals[["local_date", "clock", "actual"]], on=["local_date", "clock"], how="left"
    )
    joined = joined[joined["local_date"] <= as_of]
    errors = daily_errors(joined)

    ratio = rolling_ratio(errors, joined, as_of, cfg["rolling_error_window_days"], backtest_mae)
    drift_result = drift(actuals, as_of, cfg["drift_window_days"], reference, cfg["drift_threshold_sd"])

    alerts = []
    if ratio is not None and ratio > cfg["error_ratio_warning"]:
        alerts.append(
            {
                "severity": "warning",
                "metric": "rolling_mae_ratio",
                "value": round(ratio, 3),
                "threshold": cfg["error_ratio_warning"],
                "date": str(as_of),
            }
        )
    for c, res in drift_result.items():
        if res["drifted"]:
            alerts.append(
                {
                    "severity": "warning",
                    "metric": f"drift:{c}",
                    "value": res["standardised_shift"],
                    "threshold": cfg["drift_threshold_sd"],
                    "date": str(as_of),
                }
            )
    # Info alert when every one of the last N days has no actuals at all.
    gap_days = [str(as_of - timedelta(days=k)) for k in range(cfg["missing_actuals_info_days"])]
    no_actuals = []
    for d in gap_days:
        rec = errors.loc[errors["local_date"] == d]
        if rec.empty or int(rec["covered_half_hours"].iloc[0]) == 0:
            no_actuals.append(d)
    if len(no_actuals) == len(gap_days):
        alerts.append(
            {
                "severity": "info",
                "metric": "missing_actuals",
                "value": len(no_actuals),
                "threshold": cfg["missing_actuals_info_days"],
                "date": str(as_of),
                "detail": no_actuals,
            }
        )

    return {
        "as_of": str(as_of),
        "errors": errors.to_dict(orient="records"),
        "rolling": {
            "window_days": cfg["rolling_error_window_days"],
            "mae_ratio_to_backtest": None if ratio is None else round(ratio, 3),
            "backtest_mae_MW": round(backtest_mae, 1),
        },
        "drift": drift_result,
        "alerts": alerts,
    }
