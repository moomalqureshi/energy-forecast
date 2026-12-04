"""Day-ahead feature construction with a strict information cut-off.

A forecast is issued at 10:00 Europe/London on day D-1 for the 48 half-hours of day D.
Demand history is therefore limited to local days D-2 and earlier; weather is the
forecast for day D. See the demand-forecast-models spec.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from energy_forecast.config import WINDOW_START

CALENDAR = ["clock_sin", "clock_cos", "dow", "month", "is_weekend", "is_holiday", "trend_days"]
DEMAND_HISTORY = ["lag2", "lag7", "mean7"]
WEATHER = ["temp", "temp_day_mean", "hdd", "cdd", "wind"]


def clock_features(clock: pd.Series) -> tuple[pd.Series, pd.Series]:
    minutes = clock.str.slice(0, 2).astype(int) * 60 + clock.str.slice(3, 5).astype(int)
    angle = 2 * np.pi * minutes / (24 * 60)
    return pd.Series(np.sin(angle), index=clock.index), pd.Series(np.cos(angle), index=clock.index)


def build_features(df: pd.DataFrame, weather: str) -> pd.DataFrame:
    """Build day-ahead features for every row.

    weather: "forecast" uses temp_fc/wind_fc; "observed" uses temp_obs/wind_obs.
    """
    df = df.copy()
    temp_col = "temp_fc_c" if weather == "forecast" else "temp_obs_c"
    wind_col = "wind_fc_kmh" if weather == "forecast" else "wind_obs_kmh"

    # Demand matrix indexed by (local date, clock). Used only for lags of 2+ days.
    mat = df.pivot_table(index="local_date", columns="clock", values="demand_mw", aggfunc="first")
    mat = mat.sort_index()
    all_dates = pd.date_range(mat.index.min(), mat.index.max()).date
    mat = mat.reindex(all_dates)
    mat.index = pd.Index(all_dates)

    def shifted(days: int) -> pd.Series:
        shifted_mat = mat.shift(days)
        return pd.Series(
            [
                shifted_mat.at[d, c] if (d in shifted_mat.index and c in shifted_mat.columns) else np.nan
                for d, c in zip(df["local_date"], df["clock"], strict=True)
            ],
            index=df.index,
            dtype=float,
        )

    df["lag2"] = shifted(2).values
    df["lag7"] = shifted(7).values

    # Mean of D-2 .. D-8 at the same clock time. All-NaN rows (start of data) stay NaN.
    stacked = np.stack([shifted(k).values for k in range(2, 9)], axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows at the start of the data
        df["mean7"] = np.nanmean(stacked, axis=0)

    # Daily weather aggregates for day D (forecast values, known at issue time).
    df["temp"] = df[temp_col]
    df["wind"] = df[wind_col]
    df["temp_day_mean"] = df.groupby("local_date")[temp_col].transform("mean")
    df["hdd"] = np.maximum(0.0, 15.5 - df[temp_col])
    df["cdd"] = np.maximum(0.0, df[temp_col] - 22.0)

    df["clock_sin"], df["clock_cos"] = clock_features(df["clock"])
    # Anchored to a fixed study start, not to the data passed in, so a service with a short
    # history computes the same value for the same day as the backtest did.
    df["trend_days"] = (df["ts"] - WINDOW_START).dt.total_seconds() / 86400.0
    df["is_weekend"] = df["is_weekend"].astype(int)
    df["is_holiday"] = df["is_holiday"].astype(int)
    return df
