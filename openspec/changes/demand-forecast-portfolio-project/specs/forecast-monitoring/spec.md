# Spec Delta

## Purpose

Defines how a deployed day-ahead forecast is watched after it goes live: realised error tracked daily against published demand, input distributions checked for drift against the training period, and alerts raised when thresholds are breached.

## ADDED Requirements

### Requirement: Daily realised error tracking
The monitor SHALL compare each local day's issued forecast with published INDO demand once the day's half-hours are available, and SHALL record daily MAE (MW), MAPE and bias.

#### Scenario: Complete day
- **WHEN** all 48 actuals for a forecast day are available
- **THEN** a complete daily error record is created

#### Scenario: Partial day
- **WHEN** only some of a day's actuals are available
- **THEN** the record is marked partial and states how many half-hours it covers

### Requirement: Rolling error baseline
The monitor SHALL compare the trailing seven-day MAE with the backtest MAE recorded for the deployed model version.

#### Scenario: Ratio computed
- **WHEN** seven complete days of errors exist
- **THEN** the monitor reports the ratio of trailing seven-day MAE to the recorded backtest MAE

### Requirement: Input drift check
The monitor SHALL compare the distribution of each weather input over the trailing 14 days with its distribution over the training period, and SHALL report inputs whose standardised mean shift exceeds a configured threshold.

#### Scenario: Temperature shift
- **WHEN** the trailing 14-day mean forecast temperature differs from the training mean by more than the configured threshold in standard deviations
- **THEN** temperature is reported as drifted with the measured shift

#### Scenario: No drift
- **WHEN** every shift is below its threshold
- **THEN** the monitor reports no drift

### Requirement: Threshold alerts
The monitor SHALL raise a warning when the seven-day MAE ratio exceeds a configured threshold or when any input is drifted, and an info alert when actuals are missing for two or more days. Each alert SHALL include severity, metric, value, threshold and date.

#### Scenario: Error ratio breach
- **WHEN** the seven-day ratio exceeds the threshold
- **THEN** a warning containing the ratio and threshold is written

#### Scenario: Missing actuals
- **WHEN** actuals for the last two days are missing
- **THEN** an info alert stating the gap is written

### Requirement: Machine-readable monitoring report
The monitor SHALL write a daily JSON report with `errors`, `drift` and `alerts` sections in a stable schema.

#### Scenario: Daily report
- **WHEN** a monitoring run completes
- **THEN** a JSON report with those three sections is written

### Requirement: Offline monitoring
The monitor SHALL run from stored forecasts and stored actuals and SHALL NOT require the inference service to be running.

#### Scenario: Offline run
- **WHEN** the monitor runs against stored files
- **THEN** it completes and writes its report
