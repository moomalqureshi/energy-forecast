# Spec Delta

## Purpose

Defines how day-ahead, half-hourly GB demand forecasts are produced: the issue time and information cut-off, the features derived from the aligned dataset, the baseline and gradient-boosted candidates, and how trained models are versioned so they can be served and audited.

## ADDED Requirements

### Requirement: Day-ahead issue time and cover
The models SHALL issue one forecast per day at 10:00 Europe/London on the previous day, covering the 48 half-hours of the target local day.

#### Scenario: Forecast for 2025-06-02
- **WHEN** the forecast for local day 2025-06-02 is issued
- **THEN** the issue time is 2025-06-01 10:00 Europe/London and the output contains 48 half-hourly rows for 2025-06-02

#### Scenario: Day with 46 or 50 periods
- **WHEN** the target local day is a daylight-saving transition day
- **THEN** the forecast contains only the periods that exist on that day and the count is reported

### Requirement: No information after issue time
Every feature used for a target day SHALL depend only on data available at the issue time. Demand history SHALL use local days D-2 and earlier. Weather SHALL be the forecast for the target day.

#### Scenario: Demand history cut-off
- **WHEN** features are built for target day D
- **THEN** no demand value from day D-1 or later is used

#### Scenario: Price not a feature
- **WHEN** features are built
- **THEN** no system price or APX price is used as an input

### Requirement: Feature set
The feature builder SHALL produce, for each half-hour: demand at the same clock time two days earlier (lag2), one week earlier (lag7), the mean of the same clock time over D-2 to D-8 (mean7), forecast temperature and wind, daily mean forecast temperature, heating and cooling degree terms, clock-time sine and cosine, day of week, month, weekend flag, bank-holiday flag, and days since the start of the data.

#### Scenario: Lag lookup by clock time
- **WHEN** a target is 2025-06-02 at 12:00 local
- **THEN** lag2 is the value at 2025-05-31 12:00 local and lag7 is the value at 2025-05-26 12:00 local

#### Scenario: Missing history
- **WHEN** a required lag falls before the start of the data
- **THEN** the feature is missing and is handled by the model, and the row is kept

### Requirement: Seasonal naive baseline
The project SHALL provide a seasonal naive baseline that forecasts each half-hour as the demand at the same clock time one week earlier.

#### Scenario: Baseline value
- **WHEN** lag7 is available for a target
- **THEN** the baseline forecast equals lag7

### Requirement: Mean-of-days baseline
The project SHALL provide a baseline that forecasts each half-hour as the mean of demand at the same clock time over D-2 to D-8.

#### Scenario: Mean baseline value
- **WHEN** at least one of the seven comparable days is available
- **THEN** the forecast is the mean of the available values

### Requirement: Gradient-boosted candidate
The project SHALL provide a gradient-boosted regression candidate using scikit-learn `HistGradientBoostingRegressor`, with hyperparameters loaded from a versioned configuration and missing feature values handled by the model.

#### Scenario: Training run
- **WHEN** training is invoked with a dataset and configuration
- **THEN** the model, feature list, configuration hash and training date range are produced together

### Requirement: Weather variants
The project SHALL train three gradient-boosted variants: without weather features, with forecast weather, and with observed weather. The observed-weather variant SHALL be reported only as an upper bound and SHALL NOT be the deployed model.

#### Scenario: Variant labels
- **WHEN** results are reported
- **THEN** each variant is labelled by its weather source and the observed variant is labelled as an upper bound

### Requirement: Versioned model artifacts
Each trained model used for serving SHALL be stored with a version identifier derived from its configuration hash and training end date, and SHALL NOT be overwritten by a later training run.

#### Scenario: Retrain with identical inputs
- **WHEN** training is run twice with the same configuration and data
- **THEN** both runs resolve to the same version identifier and the artifact is not duplicated

#### Scenario: Retrain with later data
- **WHEN** training is run on data with a later end date
- **THEN** a new version identifier is produced and the previous artifact remains available

### Requirement: Forecast output
A forecast SHALL contain, for each half-hour, the timestamp, the local clock time, the forecast MW, the model version and the issue time.

#### Scenario: Output row
- **WHEN** a forecast is generated
- **THEN** each row carries those five fields
