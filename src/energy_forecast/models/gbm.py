"""Gradient-boosted candidate model (scikit-learn HistGradientBoostingRegressor)."""

from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingRegressor

from energy_forecast.config import HYPERPARAMETERS  # noqa: E402  (single source: configs/default.yaml)


def make_model(hyperparameters: dict | None = None) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(**(hyperparameters or HYPERPARAMETERS))
