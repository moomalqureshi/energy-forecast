# Spec Delta

## Purpose

Downloads, caches, aligns and validates public GB half-hourly demand, system prices and weather into one clean dataset, with an auditable record of every row removed or kept. Forecasting and cost analysis rely on it being complete, aligned on UTC half-hours, and traceable to its source.

## ADDED Requirements

### Requirement: Source acquisition without credentials
The pipeline SHALL download demand (Elexon INDO), system prices (Elexon DISEBSP), APX day-ahead prices (Elexon MID), forecast weather (Open-Meteo historical forecast API) and observed weather (Open-Meteo archive) from public endpoints that need no credentials, in weekly or daily chunks, and SHALL cache each source locally.

#### Scenario: First download
- **WHEN** the fetch step runs and no cache exists for a source
- **THEN** the source is downloaded for the configured date range and written to the cache

#### Scenario: Cached run
- **WHEN** the fetch step runs and a cache exists for every source
- **THEN** no network request is made

#### Scenario: Chunk failure
- **WHEN** a request fails after retries
- **THEN** the fetch step stops with an error naming the source and chunk, and no partial cache file is written

### Requirement: Chunk overlap handling
The pipeline SHALL remove duplicate rows created by overlapping chunk boundaries, SHALL count them in the data-quality report, and SHALL fail the run if any duplicate timestamp carries conflicting values.

#### Scenario: Identical overlap
- **WHEN** two demand rows share a UTC half-hour and have identical values
- **THEN** one row is kept and the removal is counted as an identical duplicate

#### Scenario: Conflicting overlap
- **WHEN** two demand rows share a UTC half-hour and have different values
- **THEN** the run fails and names the timestamp

### Requirement: Aligned half-hourly dataset
The pipeline SHALL produce one table with one row per UTC half-hour, joining demand, system prices, APX price and hourly weather. Hourly weather SHALL be applied to each half-hour in that hour.

#### Scenario: Hourly weather on half-hours
- **WHEN** an hour has weather values
- **THEN** both half-hours in that hour carry those values

#### Scenario: Missing source row
- **WHEN** a half-hour has demand but no system price
- **THEN** the row is retained with the price marked missing and the gap is counted in the report

### Requirement: Daylight-saving alignment
The pipeline SHALL align days by local clock time (HH:MM, Europe/London), not by a fixed index of 48 periods, and SHALL count and drop duplicate local clock rows that occur on the autumn transition.

#### Scenario: Autumn transition
- **WHEN** local clock 01:00 occurs twice on the transition day
- **THEN** the first occurrence is kept for lookups, the second is counted as a DST duplicate, and the removal is reported

#### Scenario: Spring transition
- **WHEN** a local clock time does not exist on the transition day
- **THEN** lookups for that clock time return missing rather than another period's value

### Requirement: Validation and plausibility checks
The pipeline SHALL flag demand values that are zero or negative, temperatures outside -30 to 45 degrees Celsius, and missing values, and SHALL keep negative system prices as valid data.

#### Scenario: Non-positive demand
- **WHEN** a demand value is zero or negative
- **THEN** the count is reported as a plausibility failure and the row is excluded from training and evaluation

#### Scenario: Negative system price
- **WHEN** a system buy price is below zero
- **THEN** the row is kept and the hour is counted in the negative-price total

### Requirement: Data-quality report
The pipeline SHALL write a machine-readable report with raw row counts, duplicates removed by kind, missing values by column, expected and actual half-hour counts, the date range, and the share of half-hours where buy and sell prices are equal.

#### Scenario: Row accounting
- **WHEN** the pipeline completes
- **THEN** raw rows minus removed duplicates and DST duplicates equals the final row count, and the missing half-hours in source equal the expected count minus the final count

### Requirement: Reproducible output
The pipeline SHALL produce the same processed dataset from the same cache and configuration.

#### Scenario: Re-run on unchanged cache
- **WHEN** the prepare step runs twice on the same cache
- **THEN** the two processed datasets have identical content

### Requirement: Offline execution from snapshot
The pipeline SHALL run prepare, forecast, backtest and cost steps from a committed raw snapshot without network access.

#### Scenario: Offline run
- **WHEN** the pipeline runs with no network connection and the committed snapshot
- **THEN** it completes and writes the same report as a networked run on the same snapshot
