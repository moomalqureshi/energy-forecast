# Monitoring

The monitor checks a deployed day-ahead forecast from stored files only. It does not call the inference service.

## Run

```bash
.venv/bin/energy-forecast monitor                 # last day in the panel
.venv/bin/energy-forecast monitor --as-of 2025-12-31
```

The report is written to `analysis/results/monitoring/<as-of>.json` and a summary is printed.

## Inputs

| Input | Source |
|---|---|
| Issued forecasts | `analysis/data/processed/forecasts.parquet` (column `gbm_fc`) |
| Realised demand and weather | `analysis/data/processed/half_hourly.parquet` |
| Training-period weather statistics | the same panel, up to the `train_end` date of the served model |
| Backtest MAE of the served model | `analysis/results/metrics.json` |
| Served model version | `serving.model_version` in `configs/default.yaml` |

## Checks

- **Daily error.** For each forecast day, MAE, MAPE and bias (actual minus forecast; positive means under-forecast). A day with missing actuals is marked `complete: false` and reports how many half-hours it covers. Its error is computed on the covered half-hours only.
- **Rolling ratio.** Pooled MAE over the trailing 7 complete days, divided by the backtest MAE of the served model. Undefined if any of the 7 days is incomplete.
- **Input drift.** For temperature and wind, the trailing 14-day mean minus the training-period mean, divided by the training-period standard deviation. Drift is flagged when the absolute value exceeds 0.5.

## Alerts

| Severity | Metric | Raised when |
|---|---|---|
| warning | `rolling_mae_ratio` | ratio above 1.3 |
| warning | `drift:<input>` | input shift above 0.5 SD |
| info | `missing_actuals` | none of the last 2 days has any actuals |

Thresholds and windows are in `configs/default.yaml` under `monitoring`.

## Report

The report for 2025-12-31 (abridged to the last forecast day in the `errors` list):

```json
{
  "as_of": "2025-12-31",
  "model_version": "28f0f702-2025-12-31",
  "errors": [
    {
      "local_date": "2025-12-31",
      "half_hours": 48,
      "covered_half_hours": 48,
      "complete": true,
      "mae_MW": 2504.5,
      "mape_pct": 7.85,
      "bias_MW": -2504.5
    }
  ],
  "rolling": {
    "window_days": 7,
    "mae_ratio_to_backtest": 1.599,
    "backtest_mae_MW": 1244.7
  },
  "drift": {
    "temp_fc_c": {
      "window_mean": 6.187,
      "reference_mean": 11.828,
      "standardised_shift": -1.015,
      "drifted": true
    },
    "wind_fc_kmh": {
      "window_mean": 12.754,
      "reference_mean": 12.203,
      "standardised_shift": 0.111,
      "drifted": false
    }
  },
  "alerts": [
    {
      "severity": "warning",
      "metric": "rolling_mae_ratio",
      "value": 1.599,
      "threshold": 1.3,
      "date": "2025-12-31"
    },
    {
      "severity": "warning",
      "metric": "drift:temp_fc_c",
      "value": -1.015,
      "threshold": 0.5,
      "date": "2025-12-31"
    }
  ]
}
```
