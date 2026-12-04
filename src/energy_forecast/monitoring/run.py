"""Run the monitor from stored files only: the forecast table, the processed panel and the metrics file.

It does not start or call the inference service.
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd

from energy_forecast.config import MODELS, PROCESSED, RESULTS, load_config
from energy_forecast.monitoring.monitor import build_report, reference_stats

REPORT_DIR = RESULTS / "monitoring"


def run_monitor(as_of: date | None = None, models_dir=MODELS) -> dict:
    panel = pd.read_parquet(PROCESSED / "half_hourly.parquet")
    panel["local_date"] = panel["local_ts"].dt.date
    actuals = panel[["local_date", "clock", "demand_mw", "temp_fc_c", "wind_fc_kmh"]].rename(
        columns={"demand_mw": "actual"}
    )

    fc = pd.read_parquet(PROCESSED / "forecasts.parquet")
    forecasts = fc[["local_date", "clock", "gbm_fc"]].rename(columns={"gbm_fc": "forecast"})
    forecasts["local_date"] = pd.to_datetime(forecasts["local_date"]).dt.date

    version = load_config()["serving"]["model_version"]
    meta = json.loads((models_dir / version / "metadata.json").read_text())
    train_end = date.fromisoformat(meta["train_end"])
    reference = reference_stats(actuals, train_end)

    metrics = json.loads((RESULTS / "metrics.json").read_text())
    backtest_mae = metrics["models"]["gbm_fc"]["MAE_MW"]

    if as_of is None:
        as_of = actuals["local_date"].max()
    report = build_report(forecasts, actuals, as_of, backtest_mae, reference)
    report["model_version"] = version
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{as_of.isoformat()}.json").write_text(json.dumps(report, indent=2))
    return report
