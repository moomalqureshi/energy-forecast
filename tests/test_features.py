"""Feature construction: the D-2 information cut-off and the baseline definitions."""

import numpy as np
import pandas as pd
from tests.conftest import make_panel

from energy_forecast.features.build import build_features

CUTOFF_COLS = ["lag2", "lag7", "mean7"]


def _at(feats: pd.DataFrame, day, clock: str) -> pd.Series:
    row = feats[(feats["local_date"] == day) & (feats["clock"] == clock)]
    assert len(row) == 1
    return row.iloc[0]


def test_features_for_day_t_ignore_demand_from_t_minus_1_onwards():
    base = make_panel(days=40)
    target = base["local_date"].iloc[48 * 20]  # a day in the middle of the panel
    f0 = build_features(base, "forecast")

    perturbed = base.copy()
    # Replace demand on day T-1 onwards with unrelated values.
    day_minus_1 = (pd.Timestamp(target) - pd.Timedelta(days=1)).date()
    mask = perturbed["local_date"] >= day_minus_1
    assert mask.any()
    perturbed.loc[mask, "demand_mw"] = 1.0e6
    f1 = build_features(perturbed, "forecast")

    for clock in ["00:00", "12:00", "17:30", "23:30"]:
        a = _at(f0, target, clock)
        b = _at(f1, target, clock)
        for col in CUTOFF_COLS:
            assert np.isclose(a[col], b[col], equal_nan=True), (col, clock)


def test_positive_control_day_t_minus_2_does_change_features():
    """If this failed, the leakage test above would prove nothing."""
    base = make_panel(days=40)
    target = base["local_date"].iloc[48 * 20]
    f0 = build_features(base, "forecast")
    perturbed = base.copy()
    day_minus_2 = (pd.Timestamp(target) - pd.Timedelta(days=2)).date()
    perturbed.loc[perturbed["local_date"] == day_minus_2, "demand_mw"] = 1.0e6
    f1 = build_features(perturbed, "forecast")
    a = _at(f0, target, "12:00")
    b = _at(f1, target, "12:00")
    assert a["lag2"] != b["lag2"]


def test_lag7_is_the_same_clock_time_one_week_earlier():
    base = make_panel(days=40)
    feats = build_features(base, "forecast")
    target = base["local_date"].iloc[48 * 20]
    week_before = (pd.Timestamp(target) - pd.Timedelta(days=7)).date()
    expected = base.loc[(base["local_date"] == week_before) & (base["clock"] == "09:00"), "demand_mw"].iloc[0]
    assert _at(feats, target, "09:00")["lag7"] == expected


def test_mean7_is_the_mean_of_days_t_minus_2_to_t_minus_8():
    base = make_panel(days=40)
    feats = build_features(base, "forecast")
    target = base["local_date"].iloc[48 * 20]
    days = [(pd.Timestamp(target) - pd.Timedelta(days=k)).date() for k in range(2, 9)]
    vals = [
        base.loc[(base["local_date"] == d) & (base["clock"] == "06:00"), "demand_mw"].iloc[0] for d in days
    ]
    assert np.isclose(_at(feats, target, "06:00")["mean7"], np.mean(vals))


def test_missing_history_is_missing_not_filled():
    base = make_panel(days=40)
    feats = build_features(base, "forecast")
    first_day = base["local_date"].iloc[0]
    row = _at(feats, first_day, "12:00")
    assert np.isnan(row["lag2"]) and np.isnan(row["lag7"]) and np.isnan(row["mean7"])
