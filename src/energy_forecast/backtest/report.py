"""Figures and result files for the backtest and cost analysis."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from energy_forecast.backtest.metrics import (
    BASE,
    MAIN,
    hour_profile,
    mae,
    metrics,
    period,
    segment_table,
)
from energy_forecast.backtest.run import months, retrain_id
from energy_forecast.config import FIGURES, RESULTS, TEST_END, TEST_START
from energy_forecast.costs.imbalance import cost
from energy_forecast.models.store import config_hash


def make_figures(fc: pd.DataFrame, hp: pd.DataFrame, seg: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

    # 1. Rolling 30-day MAE: main vs baseline.
    daily = fc.groupby("local_date").apply(
        lambda g: pd.Series({BASE: mae(g[BASE] - g["actual"]), MAIN: mae(g[MAIN] - g["actual"])}),
        include_groups=False,
    )
    roll = daily.rolling(30, min_periods=10).mean()
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(roll.index, roll[BASE], label="Seasonal naive", color="#9aa0a6")
    ax.plot(roll.index, roll[MAIN], label="GBM + weather forecast", color="#1a73e8")
    ax.set_ylabel("MAE (MW), 30-day rolling")
    ax.set_title("Day-ahead half-hourly demand error over time (test period 2024-2025)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "rolling_mae.png")
    plt.close(fig)

    # 2. MAE by half-hour of day.
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for m, lab in [(BASE, "Seasonal naive"), (MAIN, "GBM + weather forecast")]:
        ax.plot(range(len(hp)), hp[m].values, label=lab, color="#9aa0a6" if m == BASE else "#1a73e8")
    ticks = list(range(0, len(hp), 4))
    ax.set_xticks(ticks)
    ax.set_xticklabels([hp.index[i] for i in ticks], rotation=0)
    ax.set_ylabel("MAE (MW)")
    ax.set_title("Error by half-hour of day")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "mae_by_time_of_day.png")
    plt.close(fig)

    # 3. Bias by temperature regime and season.
    s = seg[seg["segment"] == "temperature"].set_index("level")
    s2 = seg[seg["segment"] == "season"].set_index("level")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].bar(s.index, s["gbm_fc_bias"], color="#1a73e8")
    axes[0].axhline(0, color="black", lw=0.6)
    axes[0].set_title("Mean error by temperature (MW)\n+ = under-forecast")
    axes[0].tick_params(axis="x", labelrotation=15)
    axes[1].bar(s2.index, s2["gbm_fc_bias"], color="#1a73e8")
    axes[1].axhline(0, color="black", lw=0.6)
    axes[1].set_title("Mean error by season (MW)\n+ = under-forecast")
    fig.tight_layout()
    fig.savefig(FIGURES / "bias_by_temperature_season.png")
    plt.close(fig)

    # 4. Imbalance price vs forecast error (sign).
    sample = fc.sample(min(6000, len(fc)), random_state=0)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.scatter(sample["sbp"], sample["actual"] - sample[MAIN], s=3, alpha=0.3, color="#1a73e8")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlim(-50, 300)
    ax.set_xlabel("System buy price (GBP/MWh)")
    ax.set_ylabel("Forecast error (MW): actual - forecast")
    ax.set_title("Imbalance price against forecast error (sample)")
    fig.tight_layout()
    fig.savefig(FIGURES / "price_vs_error.png")
    plt.close(fig)


def _write_supporting_tables(fc: pd.DataFrame) -> None:
    """Tables behind specific claims in REPORT.md: bias by time of day, bank holidays and years."""
    g = fc.assign(err=fc["actual"] - fc[MAIN])
    bias_hh = g.groupby("clock")["err"].mean().round(1).rename("gbm_fc_bias_MW")
    bias_hh.to_csv(RESULTS / "bias_by_halfhour.csv")

    hol = (
        g[g["is_holiday"].astype(bool)]
        .groupby("local_date")
        .agg(
            half_hours=("actual", "size"),
            actual_mean_MW=("actual", "mean"),
            forecast_mean_MW=(MAIN, "mean"),
        )
    )
    hol["error_MW"] = hol["actual_mean_MW"] - hol["forecast_mean_MW"]  # + = under-forecast
    hol.round(1).to_csv(RESULTS / "bank_holidays.csv")


def _by_year(fc: pd.DataFrame) -> dict:
    out = {}
    for year, gy in fc.assign(year=pd.to_datetime(fc["local_date"]).dt.year).groupby("year"):
        out[str(year)] = {
            "actual_mean_MW": round(float(gy["actual"].mean()), 1),
            "gbm_fc_forecast_mean_MW": round(float(gy[MAIN].mean()), 1),
            "gbm_fc_bias_MW": round(float((gy["actual"] - gy[MAIN]).mean()), 1),
        }
    return out


def write_results(fc: pd.DataFrame, excluded: int = 0) -> dict:
    """Compute every analysis output from the forecast table and write it under results/."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    m = metrics(fc)
    seg = segment_table(fc)
    hp = hour_profile(fc)
    c = cost(fc)
    corr = float(np.corrcoef(fc["actual"] - fc[MAIN], fc["sbp"])[0, 1])
    cfg_hash = config_hash()
    meta = {
        "config_hash": cfg_hash,
        "retrain_ids": [retrain_id(cfg_hash, m_start) for m_start, _ in months(TEST_START, TEST_END)],
        "retrain_rule": "retrained on the first day of each month, using only earlier target days",
        "cut_off": "demand up to local day D-2; weather forecast for day D; issued 10:00 Europe/London on D-1",
        "data_range": {"first_ts": str(fc["ts"].min()), "last_ts": str(fc["ts"].max())},
        "evaluation_dates": period(fc),
        "excluded_half_hours_missing_a_value": int(excluded),
        "candidates_scored_on_identical_half_hours": True,
        "by_year": _by_year(fc),
    }
    (RESULTS / "metrics.json").write_text(
        json.dumps(
            {"metadata": meta, "period": period(fc), "models": m, "corr_error_vs_price": round(corr, 3)},
            indent=2,
        )
    )
    seg.to_csv(RESULTS / "segments.csv", index=False)
    _write_supporting_tables(fc)
    hp.round(1).to_csv(RESULTS / "mae_by_halfhour.csv")
    (RESULTS / "cost.json").write_text(json.dumps(c, indent=2))
    make_figures(fc, hp, seg)
    return {"metrics": m, "cost": c}
