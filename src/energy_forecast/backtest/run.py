"""Monthly rolling-origin backtest of the day-ahead demand candidates.

Models compared on the same test days (2024-01-01 .. 2025-12-31, local by default):
  - naive7        : same clock time one week earlier (seasonal naive baseline)
  - mean7         : mean of the same clock time over D-2 .. D-8
  - gbm_noweather : gradient boosting, calendar + demand history only
  - gbm_fc        : gradient boosting + forecast weather (main candidate)
  - gbm_obs       : gradient boosting + observed weather (upper bound)

Retraining happens at the start of every month, using only target days before that month.
Each monthly retrain is identified as "<config hash prefix>-<first day of month>".
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from energy_forecast.config import PROCESSED, TEST_END, TEST_START
from energy_forecast.features.build import CALENDAR, DEMAND_HISTORY, WEATHER, build_features
from energy_forecast.models.gbm import make_model

BLOCK_COLUMNS = [
    "ts",
    "local_date",
    "clock",
    "demand_mw",
    "temp_fc_c",
    "temp_obs_c",
    "sbp",
    "ssp",
    "net_imbalance_mwh",
    "apx_price",
    "is_holiday",
    "is_weekend",
    "month",
    "dow",
    "lag2",
]


def months(start: date, end: date):
    """Yield (first day, first day of next month) for every month touching [start, end]."""
    first = pd.Timestamp(start).replace(day=1)
    last = pd.Timestamp(end)
    cur = first
    while cur <= last:
        nxt = cur + pd.offsets.MonthBegin(1)
        yield cur.date(), nxt.date()
        cur = nxt


def training_rows(feats: pd.DataFrame, month_start: date) -> pd.DataFrame:
    """Rows usable to train the model for a forecast month: labelled days strictly before it."""
    return feats[(feats["local_date"] < month_start) & feats["demand_mw"].notna()]


def retrain_id(config_hash: str, month_start: date) -> str:
    return f"{config_hash[:8]}-{month_start.isoformat()}"


def variant_specs() -> dict[str, tuple[str, list[str]]]:
    """Gradient-boosted candidates: name -> (weather source, feature columns)."""
    base_cols = CALENDAR + DEMAND_HISTORY
    return {
        "gbm_fc": ("forecast", base_cols + WEATHER),
        "gbm_noweather": ("forecast", base_cols),  # weather features removed
        "gbm_obs": ("observed", base_cols + WEATHER),  # upper bound only
    }


def run_backtest(df: pd.DataFrame, start: date = TEST_START, end: date = TEST_END) -> pd.DataFrame:
    feats = {"forecast": build_features(df, "forecast"), "observed": build_features(df, "observed")}
    feats_fc = feats["forecast"]
    variants = {name: (feats[src], cols) for name, (src, cols) in variant_specs().items()}

    out_frames = []
    for m_start, m_end in months(start, end):
        lo = max(m_start, start)
        hi = min(m_end, end + pd.Timedelta(days=1).to_pytimedelta())  # exclusive upper bound
        test_mask_all = (feats_fc["local_date"] >= lo) & (feats_fc["local_date"] < hi)
        if not test_mask_all.any():
            continue
        test_idx = feats_fc.index[test_mask_all]

        block = feats_fc.loc[test_idx, BLOCK_COLUMNS].copy()
        block["forecast_month"] = str(m_start)
        block["naive7"] = feats_fc.loc[test_idx, "lag7"].values
        block["mean7"] = feats_fc.loc[test_idx, "mean7"].values

        for name, (feats_src, cols) in variants.items():
            train = training_rows(feats_src, m_start)
            model = make_model()
            model.fit(train[cols], train["demand_mw"])
            block[name] = model.predict(feats_src.loc[test_idx, cols])

        out_frames.append(block)

    fc = pd.concat(out_frames, ignore_index=True)
    fc = fc.rename(columns={"demand_mw": "actual"})
    return fc


def main() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / "half_hourly.parquet")
    fc = run_backtest(df)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    fc.to_parquet(PROCESSED / "forecasts.parquet", index=False)
    return fc
