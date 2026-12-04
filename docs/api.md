# Inference API

The service returns day-ahead, half-hourly forecasts of GB national demand for one local
target date. It is a FastAPI app loaded from `energy_forecast.serving.app`.

## Start the service

```bash
.venv/bin/uvicorn energy_forecast.serving.app:app --port 8000
```

The model version is set in `configs/default.yaml` under `serving.model_version`. The environment
variable `ENERGY_FORECAST_MODEL_VERSION` overrides it. If the version does not exist, or was trained with a
different configuration, the service exits with a non-zero status and names the version in its error.

## Health

```bash
curl -s http://localhost:8000/health
```

Returns `status`, `model_version`, `config_hash` and `loaded_at`.

## Forecast

```bash
curl -s -X POST http://localhost:8000/forecast \
  -H 'Content-Type: application/json' \
  --data @docs/examples/forecast_request.json
```

The example request forecasts local day 2025-06-02 from data available at 10:00 on 2025-06-01.

### Request

| Field | Meaning |
|---|---|
| `target_date` | Local (Europe/London) date to forecast. |
| `issue_time` | Must be 10:00 Europe/London on the day before `target_date`, with a timezone offset. |
| `demand_history` | Half-hourly demand (MW) with timestamps. Must cover local days `target_date - 2` and `target_date - 7` at every clock time of the target day, and must end before `target_date - 1`. |
| `weather_forecast` | Forecast temperature (°C) and wind (km/h) for every hour of the target day. Use the four-city weighted values from `configs/default.yaml`. |

All timestamps must include a timezone offset. Demand may not be negative.

### Response

```json
{
  "model_version": "28f0f702-2025-12-31",
  "target_date": "2025-06-02",
  "issue_time": "2025-06-01T10:00:00+01:00",
  "forecasts": [
    {"ts": "2025-06-01T23:00:00+00:00", "clock": "00:00", "forecast_mw": 23257.9}
  ]
}
```

One row per half-hour of the target local day: 48 on most days, 46 or 50 on clock-change days.

### Errors

Rule violations return HTTP 422 with `detail` naming the problem:

| Problem | Example `detail` |
|---|---|
| No timezone on a timestamp | `timezone information is required` |
| Negative demand | `negative demand -10.0 at 2025-05-30T12:00:00+01:00` |
| Demand on the day before the target | `demand history must end before 2025-06-01 00:00 local; ...` |
| Missing weather for an hour | `forecast weather missing for ...` |
| Missing lag for a clock time | `demand history missing for 2025-05-26 at 12:00 local ...` |
| Wrong issue time | `issue_time must be ... (10:00 Europe/London on the day before target_date)` |

## Logs

Each request writes one access log line: method, path, status, latency and model version. Demand and weather values are never logged.
