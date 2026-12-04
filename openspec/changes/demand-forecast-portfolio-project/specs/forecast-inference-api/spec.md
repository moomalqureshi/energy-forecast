# Spec Delta

## Purpose

Defines the HTTP contract for requesting day-ahead half-hourly demand forecasts from a trained model version, including the issue-time and information rules, input validation, error responses, and health information for confirming which model is serving.

## ADDED Requirements

### Requirement: Day-ahead forecast endpoint
The service SHALL accept a target local date and the demand and weather history available at issue time, and SHALL return the 48 half-hourly forecasts for that date, or the correct count on a transition day.

#### Scenario: Valid request
- **WHEN** a client submits a valid target date with sufficient history and forecast weather
- **THEN** the service responds with HTTP 200 and one row per half-hour of the target day

#### Scenario: Insufficient history
- **WHEN** the request lacks demand for D-2 or D-8 at a required clock time
- **THEN** the service responds with HTTP 422 naming the missing date and clock time

### Requirement: Information cut-off enforcement
The service SHALL reject any request that includes demand for the target day or the day before it.

#### Scenario: Demand after cut-off
- **WHEN** a request includes demand for D-1 or D
- **THEN** the service responds with HTTP 422 stating the cut-off rule

### Requirement: Input validation
The service SHALL reject timestamps without timezone information, target dates whose forecast weather is missing for any half-hour, and negative demand values, with a descriptive error.

#### Scenario: Naive timestamp
- **WHEN** a request contains a timestamp without timezone information
- **THEN** the service responds with HTTP 422 and states that timezone information is required

#### Scenario: Negative demand
- **WHEN** the submitted demand history contains a value below zero
- **THEN** the service responds with HTTP 422 and identifies the offending timestamp

### Requirement: Model selection
The service SHALL load the model version named in its configuration at startup and SHALL NOT fall back silently to a different version.

#### Scenario: Configured version missing
- **WHEN** the configured model version does not exist at startup
- **THEN** the service fails to start and logs the missing version

### Requirement: Health endpoint
The service SHALL expose a health endpoint reporting status, model version, configuration hash and load time.

#### Scenario: Healthy service
- **WHEN** a client requests health after successful startup
- **THEN** the response reports status `ok` and the loaded model version

### Requirement: Deterministic responses
Identical requests against the same model version SHALL return identical forecast values.

#### Scenario: Repeated request
- **WHEN** the same request is sent twice to the same service
- **THEN** both responses contain identical values

### Requirement: Request logging without payload values
The service SHALL log each request's time, endpoint, status, latency and model version, and SHALL NOT log demand or weather values.

#### Scenario: Log content
- **WHEN** a forecast request completes
- **THEN** one log entry is written with those fields and no payload values
