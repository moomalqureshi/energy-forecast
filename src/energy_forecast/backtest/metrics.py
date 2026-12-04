"""Accuracy metrics and segment tables for the backtest forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_forecast.config import BASE, CANDIDATES, MAIN, PROCESSED
from energy_forecast.costs.imbalance import half_hour_cost

SEASON = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "spring",
    4: "spring",
    5: "spring",
    6: "summer",
    7: "summer",
    8: "summer",
    9: "autumn",
    10: "autumn",
    11: "autumn",
}


SEGMENT_LEVELS = {
    "time_of_day_peak": ["evening peak 16-20", "other"],
    "day_type": ["weekday", "weekend", "bank holiday"],
    "season": ["winter", "spring", "summer", "autumn"],
    "temperature": ["cold (<5C)", "mild (5-15C)", "warm (>15C)"],
    "price_regime": ["negative", "0-100 GBP", ">100 GBP"],
}


def load_forecasts(return_excluded: bool = False):
    """Forecast table restricted to half-hours where every candidate has a value.

    All candidates are scored on the same half-hours. Rows dropped here are those where a
    baseline or model has no value (for example the first two weeks of the data).
    """
    fc = pd.read_parquet(PROCESSED / "forecasts.parquet")
    n_before = len(fc)
    fc = fc.dropna(subset=list(CANDIDATES)).copy()
    excluded = n_before - len(fc)
    fc["local_date"] = pd.to_datetime(fc["local_date"])
    fc["hour"] = fc["clock"].str.slice(0, 2).astype(int)
    fc["temp_regime"] = pd.cut(
        fc.groupby("local_date")["temp_fc_c"].transform("mean"),  # day-mean forecast temperature
        bins=[-50, 5, 15, 50],
        labels=SEGMENT_LEVELS["temperature"],
    )
    fc["peak"] = np.where(fc["hour"].between(16, 19), "evening peak 16-20", "other")
    fc["day_type"] = np.select(
        [fc["is_holiday"].astype(bool), fc["is_weekend"].astype(bool)],
        ["bank holiday", "weekend"],
        default="weekday",
    )
    fc["season"] = fc["local_date"].dt.month.map(SEASON)
    fc["price_regime"] = pd.cut(  # right=False: negative is strictly < 0
        fc["sbp"], bins=[-1e9, 0, 100, 1e9], labels=SEGMENT_LEVELS["price_regime"], right=False
    )
    if return_excluded:
        return fc, excluded
    return fc


def gross_cost_gbp(fc: pd.DataFrame, model: str) -> float:
    """Gross imbalance cost (sum of |cost|, GBP) of one candidate over the given half-hours."""
    c = half_hour_cost(fc["actual"], fc[model], fc["sbp"], fc["ssp"])
    return float(np.nansum(np.abs(c)))


def mae(e: pd.Series) -> float:
    return float(e.abs().mean())


def rmse(e: pd.Series) -> float:
    return float(np.sqrt((e**2).mean()))


def bias(actual: pd.Series, pred: pd.Series) -> float:
    """Mean of actual minus forecast. Positive means the forecast was too low (under-forecast)."""
    return float((actual - pred).mean())


def mape(actual: pd.Series, pred: pd.Series) -> float:
    """Mean absolute percentage error in percent, excluding half-hours with zero demand."""
    keep = actual != 0
    return float(((actual - pred).abs()[keep] / actual[keep]).mean() * 100)


def metrics(fc: pd.DataFrame) -> dict:
    out = {}
    base_mae = mae(fc[BASE] - fc["actual"])
    for m in CANDIDATES:
        e = fc[m] - fc["actual"]
        out[m] = {
            "label": CANDIDATES[m],
            "MAE_MW": round(mae(e), 1),
            "MAPE_pct": round(mape(fc["actual"], fc[m]), 2),
            "RMSE_MW": round(rmse(e), 1),
            "bias_MW": round(bias(fc["actual"], fc[m]), 1),  # + = under-forecast
            "MAE_reduction_vs_naive_pct": round((1 - mae(e) / base_mae) * 100, 1),
        }
    return out


def segment_table(fc: pd.DataFrame) -> pd.DataFrame:
    """Metrics per segment level. Levels with no half-hours are listed with n = 0 and no metrics."""
    rows = []
    segs = {
        "all": pd.Series("all", index=fc.index),
        "time_of_day_peak": fc["peak"],
        "day_type": fc["day_type"],
        "season": fc["season"],
        "temperature": fc["temp_regime"].astype(str),
        "price_regime": fc["price_regime"].astype(str),
    }
    for seg_name, labels in segs.items():
        levels = ["all"] if seg_name == "all" else SEGMENT_LEVELS[seg_name]
        groups = fc.groupby(labels).groups
        for level in levels:
            if level not in groups:
                rows.append(
                    {
                        "segment": seg_name,
                        "level": level,
                        "n": 0,
                        "naive7_MAE": None,
                        "gbm_fc_MAE": None,
                        "gbm_fc_bias": None,
                        "MAE_reduction_pct": None,
                    }
                )
                continue
            g = fc.loc[groups[level]]
            base_mae = mae(g[BASE] - g["actual"])
            main_mae = mae(g[MAIN] - g["actual"])
            base_cost = gross_cost_gbp(g, BASE)
            main_cost = gross_cost_gbp(g, MAIN)
            rows.append(
                {
                    "segment": seg_name,
                    "level": level,
                    "n": int(len(g)),
                    "naive7_MAE": round(base_mae, 1),
                    "gbm_fc_MAE": round(main_mae, 1),
                    "gbm_fc_bias": round(bias(g["actual"], g[MAIN]), 1),  # + = under-forecast
                    "MAE_reduction_pct": round((1 - main_mae / base_mae) * 100, 1),
                    "naive7_gross_cost_GBP_m": round(base_cost / 1e6, 3),
                    "gbm_fc_gross_cost_GBP_m": round(main_cost / 1e6, 3),
                }
            )
    return pd.DataFrame(rows)


def hour_profile(fc: pd.DataFrame) -> pd.DataFrame:
    prof = {}
    for m in CANDIDATES:
        e = (fc[m] - fc["actual"]).abs()
        prof[m] = e.groupby(fc["clock"]).mean()
    return pd.DataFrame(prof)


def period(fc: pd.DataFrame) -> dict:
    return {
        "first_test_day": str(fc["local_date"].min().date()),
        "last_test_day": str(fc["local_date"].max().date()),
        "half_hours": int(len(fc)),
        "days": int(fc["local_date"].nunique()),
    }
