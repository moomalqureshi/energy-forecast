# Spec Delta

## Purpose

Translates forecast error into an estimated imbalance cost at published system prices, so forecast quality can be discussed with traders and portfolio managers in money and in the direction of error, not only in MW accuracy. Results describe a hypothetical book covering all GB demand.

## ADDED Requirements

### Requirement: Half-hourly imbalance cost
The analysis SHALL compute, for each half-hour, the energy error as actual minus forecast (MWh = MW × 0.5), and SHALL price it at the system buy price when the error is positive and at the system sell price when the error is negative. Cost is the error multiplied by that price, signed so that a positive value is a cost.

#### Scenario: Under-forecast
- **WHEN** actual demand exceeds the forecast in a half-hour
- **THEN** the error is priced at the system buy price and a positive error with a positive price gives a positive cost

#### Scenario: Over-forecast
- **WHEN** the forecast exceeds actual demand in a half-hour
- **THEN** the error is priced at the system sell price and the cost sign follows the price

### Requirement: Settlement assumption stated
Every cost output SHALL state the settlement assumption: system buy and sell prices from the cache, position equal to the forecast, the hypothetical book covering all GB demand, and the share of half-hours in which buy and sell prices are equal.

#### Scenario: Output header
- **WHEN** a cost output is produced
- **THEN** it includes those statements as metadata

### Requirement: Gross and net cost
The analysis SHALL report both net cost (sum of signed costs) and gross cost (sum of absolute costs), and SHALL use gross cost as the headline measure of exposure.

#### Scenario: Cancelling errors
- **WHEN** over- and under-forecasts in a period offset each other
- **THEN** net cost is small while gross cost remains large, and both are reported

### Requirement: Attribution by error direction
The analysis SHALL report the share of gross cost from under-forecast half-hours and from over-forecast half-hours, summing to 100 percent.

#### Scenario: Mixed-direction period
- **WHEN** a period contains both directions
- **THEN** the two shares sum to 100 percent

### Requirement: Concentration of cost
The analysis SHALL report the share of gross cost carried by the top one percent of half-hours by absolute cost, and the share of cost and of half-hours with negative system prices.

#### Scenario: Concentration figures
- **WHEN** the analysis completes
- **THEN** the top-one-percent share and the negative-price shares are reported

### Requirement: Cost by segment
The analysis SHALL report gross cost and MAE for each segment used in backtesting, so segments with high cost can be distinguished from segments that are only inaccurate.

#### Scenario: Cheap but inaccurate segment
- **WHEN** a segment has high MAE but low gross cost per MWh
- **THEN** the report shows both values so the difference is visible

### Requirement: Candidate comparison in cost terms
The analysis SHALL compare each candidate with the seasonal naive baseline by gross cost saving in pounds and as a percentage.

#### Scenario: Candidate cheaper than baseline
- **WHEN** a candidate's gross cost is below the baseline's over the same half-hours
- **THEN** the saving is reported in pounds and as a percentage

### Requirement: Price-error association
The analysis SHALL report the correlation between forecast error and system buy price over the test period.

#### Scenario: Correlation reported
- **WHEN** the analysis completes
- **THEN** the correlation coefficient is reported with the number of half-hours it is based on

### Requirement: No trading recommendation
The analysis SHALL report cost and error only and SHALL NOT produce bids, position changes or trading instructions.

#### Scenario: Output scope
- **WHEN** a cost output is produced
- **THEN** it contains no bid, position or trading fields
