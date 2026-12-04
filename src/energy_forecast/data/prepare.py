"""Build one clean half-hourly panel from the raw downloads.

Output: analysis/data/processed/half_hourly.parquet (one row per UTC half-hour)
        analysis/results/data_quality.json

Every removed row is counted by reason, and the report includes an accounting identity:

    raw demand rows
      - identical overlap duplicates
      - rows outside the study window
      = unique in-window half-hours
      - autumn clock-change duplicates (local clock key seen before)
      - non-positive demand
      = final rows

Temperatures outside -30..45 C are flagged and counted but kept. Negative system prices are
valid data and are kept.
"""

from __future__ import annotations

import json
from pathlib import Path

import holidays
import pandas as pd

from energy_forecast.config import (
    CITIES,
    PROCESSED,
    RAW,
    RESULTS,
    TZ,
    WINDOW_END,
    WINDOW_START,
)

TEMP_MIN_C = -30.0
TEMP_MAX_C = 45.0


class ConflictingDuplicateError(ValueError):
    """Two demand rows share a half-hour but carry different values."""


def weighted_weather(path: Path) -> pd.DataFrame:
    w = pd.read_parquet(path)
    w["wt"] = w["temp_c"] * w["weight"]
    w["ww"] = w["wind_kmh"] * w["weight"]
    g = w.groupby("time").agg(temp_c=("wt", "sum"), wind_kmh=("ww", "sum"), wsum=("weight", "sum"))
    g["temp_c"] = g["temp_c"] / g["wsum"]
    g["wind_kmh"] = g["wind_kmh"] / g["wsum"]
    return g[["temp_c", "wind_kmh"]]


def resolve_demand(indo_raw: pd.DataFrame, window_start=WINDOW_START, window_end=WINDOW_END):
    """Remove overlap duplicates and out-of-window rows from the raw INDO download.

    Raises ConflictingDuplicateError if a timestamp appears with different demand values.
    """
    df = indo_raw.copy()
    df["ts"] = pd.to_datetime(df["startTime"], utc=True)
    conflicts = df.groupby("ts")["demand"].nunique()
    n_conflicts = int((conflicts > 1).sum())
    if n_conflicts:
        first = conflicts[conflicts > 1].index[0]
        raise ConflictingDuplicateError(f"{n_conflicts} timestamps have conflicting demand, first {first}")
    n_raw = len(df)
    df = df.drop_duplicates(subset=["ts"], keep="first")
    n_duplicates = n_raw - len(df)
    in_window = (df["ts"] >= window_start) & (df["ts"] < window_end)
    n_outside = int((~in_window).sum())
    df = df.loc[in_window, ["ts", "demand"]].rename(columns={"demand": "demand_mw"})
    stats = {
        "indo_raw_rows": n_raw,
        "indo_conflicting_duplicates": n_conflicts,
        "indo_identical_duplicates_removed": n_duplicates,
        "outside_window_removed": n_outside,
        "unique_in_window_half_hours": len(df),
    }
    return df.reset_index(drop=True), stats


def build_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Add local (Europe/London) calendar fields. Clock key HH:MM is used to align days."""
    df = df.copy()
    local = df["ts"].dt.tz_convert(TZ)
    df["local_ts"] = local
    df["local_date"] = local.dt.date
    df["clock"] = local.dt.strftime("%H:%M")
    df["dow"] = local.dt.day_of_week
    df["month"] = local.dt.month
    df["is_weekend"] = df["dow"] >= 5
    uk_hols = holidays.UK(years=sorted(set(local.dt.year)))
    df["is_holiday"] = df["local_date"].map(lambda d: d in uk_hols)
    return df


def drop_local_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep the first occurrence of each (local date, clock) key; count the rest.

    On the autumn transition, local 01:00-01:59 occurs twice; the second occurrence is dropped
    so that lookups by clock time are unambiguous.
    """
    dup = df.duplicated(subset=["local_date", "clock"], keep="first")
    return df.loc[~dup].reset_index(drop=True), int(dup.sum())


def apply_plausibility(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    nonpositive = df["demand_mw"] <= 0
    out = df.loc[~nonpositive].reset_index(drop=True)
    stats = {
        "demand_nonpositive_removed": int(nonpositive.sum()),
        "temp_out_of_range_flagged": int(
            ((out["temp_fc_c"] < TEMP_MIN_C) | (out["temp_fc_c"] > TEMP_MAX_C)).sum()
        ),
        "negative_price_hours": int((out["sbp"] < 0).sum()),
        "sbp_equals_ssp_share": float((out["sbp"] == out["ssp"]).mean()),
    }
    return out, stats


def build() -> pd.DataFrame:
    quality: dict = {"cities": list(CITIES)}

    indo, demand_stats = resolve_demand(pd.read_parquet(RAW / "indo.parquet"))
    quality.update(demand_stats)

    # System prices (cash-out) and APX day-ahead price (context only), on the same UTC half-hour.
    sp = pd.read_parquet(RAW / "system_prices.parquet")
    sp["ts"] = pd.to_datetime(sp["startTime"], utc=True)
    sp = sp.drop_duplicates(subset=["ts"])[["ts", "systemBuyPrice", "systemSellPrice", "netImbalanceVolume"]]
    sp = sp.rename(
        columns={"systemBuyPrice": "sbp", "systemSellPrice": "ssp", "netImbalanceVolume": "net_imbalance_mwh"}
    )
    mid = pd.read_parquet(RAW / "mid_apx.parquet")
    mid["ts"] = pd.to_datetime(mid["startTime"], utc=True)
    mid = mid.drop_duplicates(subset=["ts"])[["ts", "price"]].rename(columns={"price": "apx_price"})

    # Weather is hourly: each half-hour takes the value of its hour.
    wf = weighted_weather(RAW / "weather_cities.parquet").rename(
        columns={"temp_c": "temp_fc_c", "wind_kmh": "wind_fc_kmh"}
    )
    wo = weighted_weather(RAW / "weather_observed.parquet").rename(
        columns={"temp_c": "temp_obs_c", "wind_kmh": "wind_obs_kmh"}
    )

    df = indo.merge(sp, on="ts", how="left").merge(mid, on="ts", how="left")
    df["hour_ts"] = df["ts"].dt.floor("h")
    df = df.merge(wf, left_on="hour_ts", right_index=True, how="left")
    df = df.merge(wo, left_on="hour_ts", right_index=True, how="left").drop(columns=["hour_ts"])

    quality["missing_price_sbp"] = int(df["sbp"].isna().sum())
    quality["missing_apx_price"] = int(df["apx_price"].isna().sum())
    quality["missing_temp_forecast"] = int(df["temp_fc_c"].isna().sum())
    quality["missing_temp_observed"] = int(df["temp_obs_c"].isna().sum())

    # How far the weather forecast is from what was observed (the gap the observed-weather model bounds).
    both = df.dropna(subset=["temp_fc_c", "temp_obs_c"])
    quality["temp_forecast_vs_observed_MAE_C"] = round(
        float((both["temp_fc_c"] - both["temp_obs_c"]).abs().mean()), 2
    )
    quality["temp_forecast_vs_observed_bias_C"] = round(
        float((both["temp_fc_c"] - both["temp_obs_c"]).mean()), 2
    )

    df = build_calendar(df)
    quality["bank_holiday_days"] = int(df.loc[df["is_holiday"], "local_date"].nunique())

    df, dst_removed = drop_local_duplicates(df)
    quality["dst_duplicate_clock_rows_removed"] = dst_removed

    df, plaus = apply_plausibility(df)
    quality.update(plaus)

    df = df.sort_values("ts").reset_index(drop=True)
    quality["final_rows"] = int(len(df))
    quality["accounting_identity_holds"] = bool(
        quality["indo_raw_rows"]
        - quality["indo_identical_duplicates_removed"]
        - quality["outside_window_removed"]
        - dst_removed
        - plaus["demand_nonpositive_removed"]
        == quality["final_rows"]
    )
    expected = int((WINDOW_END - WINDOW_START).total_seconds() // 1800)
    quality["expected_half_hours"] = expected
    quality["half_hours_absent_from_source"] = int(expected - quality["unique_in_window_half_hours"])
    quality["first_ts"] = str(df["ts"].min())
    quality["last_ts"] = str(df["ts"].max())

    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "half_hourly.parquet", index=False)
    (RESULTS / "data_quality.json").write_text(json.dumps(quality, indent=2))
    return df
