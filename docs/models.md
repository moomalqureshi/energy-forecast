# Models

## Candidates

All candidates forecast half-hourly GB national demand (INDO) for the 48 half-hours of day D, issued at 10:00 Europe/London on day D-1. See `analysis/REPORT.md` for the results.

| Name | Definition |
|---|---|
| `naive7` | Seasonal naive baseline: the same clock time one week earlier |
| `mean7` | Mean of the same clock time over days D-2 to D-8 |
| `gbm_noweather` | Gradient boosting on calendar and demand history only |
| `gbm_fc` | Gradient boosting with forecast weather. **Main candidate.** |
| `gbm_obs` | Gradient boosting with observed (ERA5) weather. Upper bound only, never served. |

Demand history is limited to days D-2 and earlier. See `src/energy_forecast/features/build.py`.

## Gradient-boosted model

- Library: scikit-learn `HistGradientBoostingRegressor`. LightGBM was considered but its OpenMP library was not available on the development machine.
- Hyperparameters: `configs/default.yaml`, under `model.hyperparameters`.
- Missing feature values are passed to the model as missing (the model handles them), so rows with unavailable history are kept.

## Versioning

A stored model has a version ID of the form `<hash>-<train_end>`:

- `<hash>` is the first 8 characters of the SHA-256 of the model configuration: the feature list, the weather source and the hyperparameters.
- `<train_end>` is the last local day in the training data.

Artifacts are write-once. Training again with the same configuration and data returns the same version and leaves the existing files untouched. A later training end date creates a new version, and older versions are kept. If a directory with the same version exists but its metadata differs from the current configuration, training stops with an error rather than overwriting it.

Each version directory under `analysis/models/` contains:

- `model.joblib`: the fitted model.
- `metadata.json`: version, configuration hash, training end date, number of training rows, feature list, weather source and hyperparameters.

## Commands

```bash
.venv/bin/energy-forecast train
```

Trains the main candidate on all available data and stores it. Running it again reuses the existing version. The command prints the metadata as JSON, including `"status": "created"` or `"status": "reused_existing"`.

## Backtest

The backtest retrains the candidates monthly (see `src/energy_forecast/backtest/run.py`) and does not use the stored artifact. The stored artifact is the one a service would load (see `docs/api.md`).
