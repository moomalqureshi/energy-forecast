"""Imbalance cost: formula fixtures, direction shares, segment savings, header and scope."""

import json

import numpy as np
import pandas as pd
from tests.conftest import needs_forecasts, needs_results

from energy_forecast.backtest.metrics import load_forecasts
from energy_forecast.config import RESULTS
from energy_forecast.costs.imbalance import cost, half_hour_cost


def _one(actual, forecast, sbp, ssp):
    return float(
        half_hour_cost(pd.Series([actual]), pd.Series([forecast]), pd.Series([sbp]), pd.Series([ssp])).iloc[0]
    )


def test_under_forecast_is_priced_at_buy_price_and_is_a_cost():
    # 1000 MW short for half an hour = 500 MWh at 100 GBP/MWh -> 50,000 GBP cost
    assert _one(25000, 24000, sbp=100.0, ssp=80.0) == 50000.0


def test_over_forecast_is_priced_at_sell_price_and_is_a_gain():
    # 1000 MW long for half an hour = 500 MWh sold at 80 GBP/MWh -> cost of -40,000 GBP
    assert _one(24000, 25000, sbp=100.0, ssp=80.0) == -40000.0


def _mixed_fc():
    return pd.DataFrame(
        {
            "actual": [25000.0, 24000.0, 26000.0, 25500.0],
            "naive7": [24000.0, 25000.0, 25000.0, 25000.0],
            "mean7": [24000.0, 25000.0, 25000.0, 25000.0],
            "gbm_fc": [24000.0, 25000.0, 25500.0, 25500.0],
            "gbm_noweather": [24000.0, 25000.0, 25000.0, 25000.0],
            "gbm_obs": [24000.0, 25000.0, 25500.0, 25500.0],
            "sbp": [100.0, 80.0, 120.0, 60.0],
            "ssp": [90.0, 70.0, 110.0, 50.0],
        }
    )


def test_direction_shares_sum_to_100_on_a_mixed_fixture():
    res = cost(_mixed_fc())
    for m in ["naive7", "gbm_fc"]:
        total = (
            res[m]["share_gross_cost_from_under_forecast_pct"]
            + res[m]["share_gross_cost_from_over_forecast_pct"]
        )
        assert abs(total - 100.0) < 0.2


def test_net_can_be_small_while_gross_is_large():
    fc = pd.DataFrame(
        {
            "actual": [25000.0, 24000.0],
            "naive7": [24000.0, 25000.0],
            "mean7": [24000.0, 25000.0],
            "gbm_fc": [24000.0, 25000.0],
            "gbm_noweather": [24000.0, 25000.0],
            "gbm_obs": [24000.0, 25000.0],
            "sbp": [100.0, 100.0],
            "ssp": [100.0, 100.0],
        }
    )
    res = cost(fc)
    assert res["gbm_fc"]["net_cost_GBP_m"] == 0.0
    assert res["gbm_fc"]["gross_cost_GBP_m"] > 0.0


def test_candidate_saving_is_naive_gross_minus_candidate_gross():
    res = cost(_mixed_fc())
    saving = res["vs_naive"]["gbm_fc"]["gross_saving_vs_naive_GBP_m"]
    assert np.isclose(
        saving, res["naive7"]["gross_cost_GBP_m"] - res["gbm_fc"]["gross_cost_GBP_m"], atol=1e-3
    )


@needs_results
def test_segment_table_gross_cost_matches_the_overall_totals():
    seg = pd.read_csv(RESULTS / "segments.csv")
    overall = seg[seg["segment"] == "all"].iloc[0]
    cost_json = json.loads((RESULTS / "cost.json").read_text())
    assert np.isclose(overall["naive7_gross_cost_GBP_m"], cost_json["naive7"]["gross_cost_GBP_m"], atol=1e-3)
    assert np.isclose(overall["gbm_fc_gross_cost_GBP_m"], cost_json["gbm_fc"]["gross_cost_GBP_m"], atol=1e-3)


@needs_results
def test_settlement_assumption_is_stated_in_the_output():
    cost_json = json.loads((RESULTS / "cost.json").read_text())
    assert "Single cash-out price" in cost_json["settlement_assumption"]
    assert "hypothetical" in cost_json["settlement_assumption"]


@needs_forecasts
def test_price_error_correlation_matches_a_direct_computation():
    fc = load_forecasts()
    direct = float(np.corrcoef(fc["actual"] - fc["gbm_fc"], fc["sbp"])[0, 1])
    stored = json.loads((RESULTS / "metrics.json").read_text())["corr_error_vs_price"]
    assert abs(direct - stored) < 1e-3


def _keys(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(k.lower())
            _keys(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _keys(v, out)
    return out


@needs_results
def test_cost_output_has_no_bid_position_or_trading_fields():
    keys = _keys(json.loads((RESULTS / "cost.json").read_text()), set())
    banned = ("bid", "offer", "position", "trade", "trading", "instruction")
    offending = {k for k in keys if any(b in k for b in banned)}
    assert not offending, offending
