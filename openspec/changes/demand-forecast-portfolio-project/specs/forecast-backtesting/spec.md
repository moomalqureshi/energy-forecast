# Spec Delta

## Purpose

Specifies how forecast candidates are evaluated over real history without look-ahead, so that reported accuracy reflects what was known at each issue time, and can be compared fairly against baselines and against cost.

## ADDED Requirements

### Requirement: Monthly rolling-origin evaluation
The backtest SHALL evaluate each candidate on every day of the test period, retraining at the start of each calendar month on target days strictly before that month, and SHALL issue each day's forecast at its day-ahead issue time.

#### Scenario: Test period 2024–2025
- **WHEN** the backtest runs on the 2024–2025 test period
- **THEN** it produces forecasts for 731 local days, 48 half-hours each except on transition days, and retrains 24 times

#### Scenario: No look-ahead in training
- **WHEN** a model is retrained for a month
- **THEN** no training row has a target day on or after the first day of that month

### Requirement: Error metrics
The backtest SHALL report MAE (MW), MAPE (percent), RMSE (MW) and bias (MW, positive meaning under-forecast) for each candidate over the test period.

#### Scenario: Bias sign
- **WHEN** actual demand exceeds the forecast on average
- **THEN** the reported bias is positive

### Requirement: Segmented error analysis
The backtest SHALL report the same metrics by half-hour of day, peak window (16:00–20:00 local), day type (weekday, weekend, bank holiday), season, temperature regime (cold below 5°C, mild 5–15°C, warm above 15°C on the day-mean forecast), and system-price regime (negative, 0–100 GBP/MWh, above 100 GBP/MWh).

#### Scenario: Negative price bin
- **WHEN** a half-hour has a system buy price below zero
- **THEN** it is counted in the negative-price segment and not in the 0–100 segment

#### Scenario: Empty segment
- **WHEN** a segment has no half-hours
- **THEN** it is reported with a count of zero and no metric values

### Requirement: Baseline comparison
The backtest SHALL report each candidate's MAE reduction against the seasonal naive baseline overall and by segment, and its cost saving against the same baseline.

#### Scenario: Reduction against naive
- **WHEN** the candidate has lower overall MAE than the seasonal naive baseline
- **THEN** the overall reduction is positive

### Requirement: Dropped-row accounting
The backtest SHALL report how many half-hours were excluded because a baseline value was missing, and SHALL evaluate every candidate on the same set of half-hours.

#### Scenario: Shared evaluation set
- **WHEN** the backtest compares two candidates
- **THEN** both are scored on identical half-hours and the excluded count is stated

### Requirement: Reproducible results
Backtest results SHALL be written with the model versions, configuration hash, data range, cut-off and evaluation dates used.

#### Scenario: Results metadata
- **WHEN** a backtest completes
- **THEN** the results file contains the metadata needed to reproduce the run

### Requirement: Smoke backtest in CI
The project SHALL run a short backtest on the committed snapshot in continuous integration and fail the run if the candidate's overall MAE is worse than the seasonal naive baseline's on the smoke window.

#### Scenario: Candidate regresses
- **WHEN** a code change makes the candidate's smoke-window MAE exceed the baseline's
- **THEN** the CI job fails and reports both values
