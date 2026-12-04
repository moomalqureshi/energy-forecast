# Proposal

## Why

An application for an Energy Forecast Expert role asks for evidence across the short-term demand forecasting loop: data work, feature engineering, backtesting, deployment, monitoring, and translating forecast error into trading cost. Synthetic data would show the mechanics but not whether the results hold on real demand. This change builds a small, reproducible project on public GB half-hourly demand, prices and weather, so the reported numbers are real and can be checked.

## What Changes

- Add a Python project that produces **day-ahead, half-hourly forecasts of GB national demand** (Elexon INDO series). Each forecast is issued at 10:00 Europe/London on day D-1 and covers the 48 half-hours of day D.
- Add a data pipeline that downloads and caches three public sources without credentials (Elexon BMRS demand, Elexon system prices, Open-Meteo weather), aligns them on UTC half-hours, validates them, and writes a data-quality report that accounts for every removed row.
- Add feature engineering using only information available at issue time: demand from D-2 and earlier, calendar and bank-holiday features, and the weather forecast that existed at the time.
- Add candidate models compared on the same days: seasonal naive, mean of the last seven comparable days, and gradient boosting (scikit-learn) with no weather, with the weather forecast, and with observed weather as an upper bound.
- Add a monthly rolling-origin backtest over 2024–2025 (731 days, 35,079 half-hours) with MAE, MAPE, RMSE and bias, segmented by time of day, day type, season, temperature regime and price regime.
- Add a small HTTP inference service that loads a trained model version, validates requests, and returns day-ahead forecasts with version metadata.
- Add forecast monitoring: daily realised error against actuals, input drift checks against the training period, and threshold alerts.
- Add an imbalance-cost analysis that prices each half-hour's forecast error at Elexon system buy or sell prices, reports gross and net cost, and states that the result is for a hypothetical book covering all GB demand.
- Add CI (lint, unit tests, and a smoke backtest on a committed data snapshot) via GitHub Actions.
- Add `analysis/REPORT.md` as the written deliverable, with the headline results, error analysis, cost analysis, limitations and reproduction steps.

## Capabilities

### New Capabilities

- `demand-data-pipeline`: Download, caching, alignment and validation of GB half-hourly demand, system prices and weather into one clean dataset with a rejection and data-quality report.
- `demand-forecast-models`: Day-ahead feature construction and training of seasonal naive, mean-of-days and gradient-boosted demand models, with versioned model artifacts.
- `forecast-backtesting`: Monthly rolling-origin backtest of forecast candidates, with overall and segmented error metrics and baseline comparison.
- `forecast-inference-api`: HTTP service that validates a day-ahead request, loads a model version, and returns half-hourly forecasts with version and issue-time metadata.
- `forecast-monitoring`: Daily realised-error tracking, input drift checks, and threshold alerting for deployed forecasts.
- `imbalance-cost-analysis`: Conversion of forecast error into imbalance cost at system prices, with cost attribution and comparison of candidates.

### Modified Capabilities

None. The repository has no existing specs.

## Out of Scope

- Live market, weather or TSO feeds, and any authenticated third-party API. The project downloads historical public data once and runs from its cache.
- Bidding optimisation, position sizing, or trading decisions. The cost analysis reports the cost of forecast error only.
- Probabilistic forecasts, embedded-generation (solar) modelling, and reconciliation across meters or regions.
- Production infrastructure (cloud hosting, secrets management, a database). The service runs locally and in CI.
- A dashboard beyond static report files.

## Data and Assumptions

- **Demand target:** Elexon INDO, initial national demand outturn, half-hourly. It is transmission-level demand and is not a single portfolio's load. Its exact definition is to be confirmed against Elexon documentation before results are quoted.
- **Prices:** Elexon system buy and sell prices (DISEBSP) for the cost analysis. They are identical in 99.99% of half-hours in 2023–2025, so the two-price rule reduces to one cash-out price in practice. The APX day-ahead price (MID) is downloaded for context and is not used in any cost.
- **Weather:** Open-Meteo Historical Forecast API for the forecasts that existed at issue time, averaged over four cities with population-based weights (London 0.40, Birmingham 0.20, Manchester 0.20, Glasgow 0.20). Observed ERA5 weather from the Open-Meteo archive is used only as an upper bound.
- **Period:** 1 January 2023 to 31 December 2025. Models train on 2023 and are tested on 2024–2025.
- **Runtime:** Python 3.11 or later. scikit-learn `HistGradientBoostingRegressor` is the gradient-boosting library. LightGBM was considered but its OpenMP dependency is not available on the development machine.

## Impact

- New code under `analysis/` (fetch, prepare, forecast, analyse scripts) and, for the packaged service, `src/`, `tests/`, `configs/`, `.github/workflows/`, `README.md` and `pyproject.toml`.
- New data: a committed snapshot of the raw and processed inputs (about 10 MB) so CI and reviewers can run without network access.
- Dependencies: pandas, numpy, pyarrow, scikit-learn, matplotlib, holidays, requests; and FastAPI, uvicorn, pydantic, pytest, ruff, httpx for the service and tests.
- No existing code or APIs are affected because the repository had no prior code.
