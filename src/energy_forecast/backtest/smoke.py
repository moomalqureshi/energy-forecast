"""CI smoke check: the main candidate must not be worse than the seasonal naive baseline.

Window: the last 120 days of the test period (2025-09-03 .. 2025-12-31), backtested with the same
monthly retraining as the full backtest. The check fails if gbm_fc's MAE exceeds naive7's.
"""

from __future__ import annotations

import json
from datetime import timedelta

import pandas as pd

from energy_forecast.backtest.metrics import BASE, MAIN, mae
from energy_forecast.backtest.run import run_backtest
from energy_forecast.config import PROCESSED, RESULTS, TEST_END
from energy_forecast.costs.imbalance import cost

SMOKE_DAYS = 120


def smoke_window():
    end = TEST_END
    start = end - timedelta(days=SMOKE_DAYS - 1)
    return start, end


def check(df: pd.DataFrame) -> dict:
    start, end = smoke_window()
    fc = run_backtest(df, start=start, end=end)
    fc = fc.dropna(subset=[BASE, MAIN]).copy()
    base = mae(fc[BASE] - fc["actual"])
    cand = mae(fc[MAIN] - fc["actual"])
    result = {
        "window": [start.isoformat(), end.isoformat()],
        "days": int(fc["local_date"].nunique()),
        "half_hours": int(len(fc)),
        "naive7_MAE_MW": round(base, 1),
        "gbm_fc_MAE_MW": round(cand, 1),
        "naive7_gross_cost_GBP_m": cost(fc)["naive7"]["gross_cost_GBP_m"],
        "gbm_fc_gross_cost_GBP_m": cost(fc)["gbm_fc"]["gross_cost_GBP_m"],
        "passed": bool(cand <= base),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "smoke.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> int:
    df = pd.read_parquet(PROCESSED / "half_hourly.parquet")
    result = check(df)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        print("SMOKE FAILED: gbm_fc MAE is worse than the seasonal naive baseline")
        return 1
    print("smoke passed")
    return 0
