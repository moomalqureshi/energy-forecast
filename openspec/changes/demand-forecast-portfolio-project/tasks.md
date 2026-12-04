# Tasks

## 1. Real-data analysis (implemented in analysis/)

- [x] 1.1 Download INDO, system prices, APX (MID), forecast weather and observed weather to `analysis/data/raw/` with weekly chunking and retries; verify each cache file exists and `fetch_meta.json` records the row counts (INDO 52,763; system prices 52,602; weather 105,216 per source)
- [x] 1.2 Build the aligned half-hourly panel in UTC with local clock keys and bank-holiday flags; verify `analysis/results/data_quality.json` accounts for every row (52,763 raw − 156 identical duplicates − 1 outside window − 6 DST duplicates − 0 non-positive = 52,600 final; 2 half-hours absent from source against 52,608 expected)
- [x] 1.3 Build day-ahead features using only D-2 and earlier demand and the forecast weather; verify the forecast table has 35,079 scored half-hours over 731 days (2024-01-01 to 2025-12-31) with no missing baseline values after exclusion
- [x] 1.4 Run the monthly rolling-origin backtest for naive7, mean7, GBM without weather, GBM with forecast weather, and GBM with observed weather; verify `analysis/data/processed/forecasts.parquet` contains all five columns for every scored half-hour
- [x] 1.5 Compute accuracy, segment and imbalance-cost results; verify `analysis/results/metrics.json` reports the main model at MAE 1,244.7 MW and `cost.json` reports gross cost £1,749m against naive £3,040m
- [x] 1.6 Write `analysis/REPORT.md` with method, results, limitations and reproduction commands; verify each number in it matches `metrics.json`, `segments.csv` or `cost.json`
- [x] 1.7 Record the limitations of INDO by checking Elexon's published definition (saved as `Initial National Demand Out-Turn - Elexon BSC.pdf`): transmission-level metering, transmission losses included, station transformer load, pumped storage and interconnector demand excluded, and whether embedded generation is included left explicitly unresolved because the definition does not state it; verify the REPORT limitation quotes that definition
- [x] 1.8 Persist the trained model version for the main candidate (version ID from config hash and training end date); verify retraining with identical inputs returns the same ID and does not overwrite the artifact

## 2. Packaging and configuration

- [x] 2.1 Create `pyproject.toml` with Python 3.11 requirement, runtime dependencies (pandas, numpy, pyarrow, pyyaml, scikit-learn, matplotlib, holidays, requests, fastapi, uvicorn, pydantic) and dev dependencies (pytest, ruff, httpx); verify `pip install -e .[dev]` succeeds in a clean virtual environment
- [x] 2.2 Move the analysis scripts into the `src/energy_forecast/` package (`data/`, `features/`, `models/`, `backtest/`, `costs/`, `serving/`, `monitoring/`) without changing their outputs; verify the regenerated `metrics.json` matches the committed one exactly
- [x] 2.3 Add `configs/default.yaml` with the issue time, the horizon rule, the four-city weights, the bank-holiday country, the model hyperparameters and the monitoring thresholds; verify a config-loader unit test reads every key
- [x] 2.4 Add ruff configuration and a Makefile with `lint`, `test`, `smoke`, `backtest` and `serve` targets; verify `make lint` passes on the package

## 3. Data acquisition and pipeline

- [x] 3.1 Implement the fetch step with per-source caching, retries and failure reporting that writes no partial file; verify a unit test with a mocked failing chunk leaves no cache file
- [x] 3.2 Implement the duplicate rule (drop identical overlaps, fail on conflicting values); verify one test per case
- [x] 3.3 Implement the DST rule (local clock keys, drop and count second occurrence); verify fixtures for the autumn and spring transition days
- [x] 3.4 Implement the validation rules (non-positive demand, temperature bounds, keep negative prices) and the data-quality report with row accounting; verify the accounting identity holds on the committed snapshot
- [x] 3.5 Commit the raw snapshot (about 4 MB) and document the refresh procedure in `docs/data.md`; verify the prepare step runs with the network disabled

## 4. Features and models

- [x] 4.1 Implement feature construction with the D-2 cut-off and clock-time lags; verify a leakage test that changing any demand value on D-1 or later leaves features unchanged
- [x] 4.2 Implement the naive7 and mean7 baselines; verify fixtures with hand-computed values and a missing-history case
- [x] 4.3 Implement the gradient-boosted candidate and the three weather variants, using scikit-learn; verify training on the 2023 fixture completes and produces finite predictions
- [x] 4.4 Implement versioned, write-once artifacts (version from config hash and end date); verify identical retrain reuses the version and a later end date creates a new one
- [x] 4.5 Implement `train` and document models and versioning in `docs/models.md`; verify the documented command runs

## 5. Backtesting

- [x] 5.1 Implement the monthly rolling-origin backtest with training restricted to days before each month; verify a test that no training row has a target day on or after the month start
- [x] 5.2 Implement MAE, MAPE, RMSE and bias (positive = under-forecast) and the segment definitions from the spec; verify metric functions against hand-computed values and that an empty segment reports count zero
- [x] 5.3 Implement the shared evaluation set and the excluded-row count; verify two candidates are scored on identical half-hours
- [x] 5.4 Implement the results file with metadata; verify every metadata key is present
- [x] 5.5 Add the CI smoke backtest on the last 120 days of 2025 that fails if the candidate's MAE exceeds naive7's; verify by temporarily forcing the candidate to a constant predictor locally and observing the failure

## 6. Imbalance cost

- [x] 6.1 Implement the half-hourly cost using system buy price for under-forecasts and system sell price for over-forecasts; verify hand-computed fixtures for one under-forecast and one over-forecast half-hour
- [x] 6.2 Implement gross and net cost, attribution by error direction, and concentration figures; verify shares sum to 100 percent on a mixed fixture
- [x] 6.3 Implement cost by segment and the candidate comparison in pounds and percent; verify the saving equals naive gross cost minus candidate gross cost
- [x] 6.4 Implement the settlement-assumption header and the price-error correlation; verify the header is present and the correlation matches a direct computation
- [x] 6.5 Confirm the cost output contains no bid, position or trading fields; verify with a test on the report keys

## 7. Inference API

- [x] 7.1 Implement request models with validation for timezone-aware timestamps, the D-1 and D cut-off, non-negative demand and complete forecast weather; verify a 422 test for each case
- [x] 7.2 Implement the day-ahead forecast endpoint returning 48 rows (or the transition-day count) with version and issue time; verify with an httpx test client against the committed snapshot
- [x] 7.3 Implement startup model loading that fails if the configured version is missing; verify a test that exits non-zero
- [x] 7.4 Implement the health endpoint and structured logging without payload values; verify log records contain no demand or temperature values
- [x] 7.5 Verify determinism by comparing two identical requests; document the API in `docs/api.md` and verify the examples run against a local server

## 8. Monitoring

- [x] 8.1 Implement daily realised error (MAE, MAPE, bias) with partial-day marking; verify complete and partial fixtures
- [x] 8.2 Implement the seven-day MAE ratio against the recorded backtest MAE (1,244.7 MW for the main model); verify the ratio equals the hand-computed value on a fixture
- [x] 8.3 Implement the input drift check on the 14-day window; verify a shifted-temperature fixture reports drift and an unshifted one reports none
- [x] 8.4 Implement alert generation and the JSON report; verify each alert type is produced by its fixture
- [x] 8.5 Implement `monitor` running from stored files without the API; document in `docs/monitoring.md`; verify it runs on the committed snapshot

## 9. Continuous integration

- [x] 9.1 Add a GitHub Actions workflow running ruff, pytest, and the smoke pipeline (prepare → smoke backtest → cost) on push and pull request; verify it passes on a pull request
- [x] 9.2 Upload the backtest results, monitoring report and cost output as artifacts; verify they are downloadable from a run
- [x] 9.3 Add a CI job that starts the service, calls health and forecast endpoints, and fails when the model version is removed; verify it passes and fails as expected

## 10. Report and README

- [x] 10.1 Write `README.md` with the problem framing, the data sources and their definitions, the run commands, and a pointer to REPORT.md; verify every command runs from a clean clone with the committed snapshot
- [x] 10.2 Re-run the full pipeline and check that the README and REPORT.md numbers match the regenerated result files; verify no number differs
- [x] 10.3 Check the REPORT findings (the Christmas over-forecast, the 2025 bias rise, the cold-day and peak bias, and the price link) against the segment and cost tables; verify each claim cites a result file

## Workflow follow-up

- Archive the change after the report and README are final and the CI pipeline passes.
- Verify the archived specs are merged into `openspec/specs/` with their Purpose sections filled in.
