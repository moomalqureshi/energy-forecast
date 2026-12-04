"""Imbalance cost of forecast error at Elexon system prices.

Convention (per half-hour, MWh = MW * 0.5):
  error = actual - forecast      (positive = under-forecast, the system is short)
  cost  = 0.5 * error * price    price = SBP if short (error > 0), SSP if long (error < 0)
  net cost  : signed sum. Positive means the position paid money overall.
  gross cost: sum of |cost|. The exposure a desk carries, which does not cancel.
Position = forecast. Costs are for a hypothetical book covering all GB demand, so the
figures show relative differences between forecasts, not a real P&L.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_forecast.config import BASE, CANDIDATES, HALF_HOUR_MWH, MAIN

SETTLEMENT_ASSUMPTION = (
    "Single cash-out price in practice: SBP equals SSP in 99.99% of half-hours, so buy/sell "
    "distinction barely matters here. Position = forecast. Costs are for a hypothetical "
    "book that covers all GB demand."
)


def half_hour_cost(actual: pd.Series, forecast: pd.Series, sbp: pd.Series, ssp: pd.Series) -> pd.Series:
    err = actual - forecast
    price = pd.Series(np.where(err > 0, sbp, ssp), index=err.index)
    return HALF_HOUR_MWH * err * price


def _per_mwh(total_gbp: float, energy_mwh: float) -> float | None:
    """Cost per MWh of forecast energy. None when the forecast has no energy (for example all zeros)."""
    if energy_mwh == 0:
        return None
    return round(total_gbp / energy_mwh, 3)


def cost(fc: pd.DataFrame) -> dict:
    res = {}
    for m in CANDIDATES:
        err = fc["actual"] - fc[m]
        c = half_hour_cost(fc["actual"], fc[m], fc["sbp"], fc["ssp"])
        res[m] = {
            "net_cost_GBP_m": round(float(np.nansum(c)) / 1e6, 3),
            "gross_cost_GBP_m": round(float(np.nansum(np.abs(c))) / 1e6, 3),
            "net_cost_GBP_per_MWh_forecast": _per_mwh(
                float(np.nansum(c)), float(HALF_HOUR_MWH * fc[m].sum())
            ),
            "share_gross_cost_from_under_forecast_pct": round(
                float(np.nansum(np.abs(c[err > 0]))) / float(np.nansum(np.abs(c))) * 100, 1
            ),
            "share_gross_cost_from_over_forecast_pct": round(
                float(np.nansum(np.abs(c[err <= 0]))) / float(np.nansum(np.abs(c))) * 100, 1
            ),
        }
    main_c = half_hour_cost(fc["actual"], fc[MAIN], fc["sbp"], fc["ssp"])
    top = main_c.abs().sort_values(ascending=False)
    n1 = max(1, int(len(top) * 0.01))
    res["concentration"] = {
        "top_1pct_half_hours_share_of_gross_cost_pct": round(float(top.iloc[:n1].sum() / top.sum() * 100), 1),
        "top_1pct_half_hours_count": n1,
    }
    neg = fc["sbp"] < 0
    res["negative_price_periods"] = {
        "share_of_half_hours_pct": round(float(neg.mean() * 100), 2),
        "share_of_gross_cost_pct": round(float(main_c.abs()[neg].sum() / main_c.abs().sum() * 100), 2),
    }
    base_gross = res[BASE]["gross_cost_GBP_m"]
    res["vs_naive"] = {
        m: {
            "gross_saving_vs_naive_GBP_m": round(base_gross - res[m]["gross_cost_GBP_m"], 3),
            "gross_saving_vs_naive_pct": round((1 - res[m]["gross_cost_GBP_m"] / base_gross) * 100, 1),
        }
        for m in CANDIDATES
    }
    res["settlement_assumption"] = SETTLEMENT_ASSUMPTION
    return res
