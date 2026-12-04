# Energy demand forecasting on real GB data

Day-ahead, half-hourly forecasts of GB national electricity demand, built on public data, with the full loop: data pipeline, feature engineering, backtesting, imbalance cost, an inference service, and monitoring.

The written analysis and its results are in **[analysis/REPORT.md](analysis/REPORT.md)**.

## Headline results (2024–2025 test period, 731 days)

| Model | MAE (MW) | MAE vs seasonal naive |
|---|---|---|
| Seasonal naive (same time last week) | 2,093 | — |
| Gradient boosting, calendar and demand history only | 1,713 | −18% |
| **Gradient boosting with forecast weather (main)** | **1,245** | **−41%** |

Gross imbalance cost of the main model is £1.75bn against £3.04bn for the naive baseline, for a hypothetical book covering all GB demand. The figures compare forecasts; they are not a P&L.

The main findings are a Christmas over-forecast of 2.4–4.5 GW a day, an under-forecast that grew in 2025, and that high-price half-hours (above £100/MWh, 28% of the time) carry 46% of the imbalance cost.

## Problem framing

A GB demand forecast is issued each day at 10:00 London time for the 48 half-hours of the next day. Forecast error creates imbalance: energy bought or sold at the system price to balance the difference between forecast and actual demand. This project measures how much accuracy is worth in cost, and where the errors concentrate.

Each forecast uses only information available at issue time: demand up to two days before the target day, and the weather forecast for the target day. Nothing from the target day or the day before is used.

## Data

| Source | What | Used for |
|---|---|---|
| Elexon INDO | Initial national demand outturn, half-hourly (MW) | target |
| Elexon DISEBSP | System buy and sell prices and net imbalance volume | imbalance cost |
| Elexon MID (APXMIDP) | APX day-ahead price | context only |
| Open-Meteo Historical Forecast | Temperature and wind for four cities, as forecast at the time | model inputs |
| Open-Meteo archive (ERA5) | The same weather, observed | upper bound only |

No credentials are needed. The raw download (about 4 MB) is committed under `analysis/data/raw/`, so the pipeline runs offline. Definitions and caveats are in [docs/data.md](docs/data.md). In particular, INDO is transmission-level demand and not a single portfolio's load.

## Layout

```
src/energy_forecast/
  config.py            paths, study period, shared constants (reads configs/default.yaml)
  data/                fetch (network, cached), prepare (cleaning and accounting)
  features/build.py    day-ahead features with the D-2 cut-off
  models/              gradient-boosted candidate; versioned, write-once model store
  backtest/            monthly rolling-origin backtest, metrics, smoke gate, figures
  costs/imbalance.py   imbalance cost at system prices
  serving/             FastAPI inference service
  monitoring/          daily error, rolling ratio, drift, alerts
configs/default.yaml   all tunable settings
analysis/              committed data snapshot, results, trained model, REPORT.md
docs/                  data, models, api, monitoring
tests/                 unit and integration tests (pytest)
```

## Run it

Requires Python 3.11 or later.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"

make lint                                   # ruff
make test                                   # pytest
.venv/bin/energy-forecast pipeline          # prepare, backtest, analyse, train (about 5 minutes)
.venv/bin/energy-forecast smoke             # CI gate: main model vs baseline on the last 120 days
.venv/bin/energy-forecast monitor           # daily monitoring report from stored files
```

To refresh the raw data from the APIs (needs network), run `.venv/bin/energy-forecast fetch` after deleting the file to refresh from `analysis/data/raw/`. See [docs/data.md](docs/data.md).

Serve the forecast:

```bash
.venv/bin/uvicorn energy_forecast.serving.app:app --port 8000
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/forecast -H 'Content-Type: application/json' \
  --data @docs/examples/forecast_request.json
```

See [docs/api.md](docs/api.md) for the request rules and errors.

## Limitations

- Demand is national transmission-level demand (INDO), not a portfolio's load.
- The imbalance cost is for a hypothetical book covering all GB demand, with position equal to the forecast. It compares forecasts and is not a trading result.
- The weather input is a four-city average of forecasts. The archived forecast run may not be the exact 10:00 run.
- No hyperparameter tuning and no probabilistic output.
- Embedded generation is not modelled explicitly. Elexon's INDO definition does not say whether embedded generation is included.

The full list is in [analysis/REPORT.md](analysis/REPORT.md).
