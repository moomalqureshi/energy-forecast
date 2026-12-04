# Short-term demand forecasting on real GB data: error analysis and imbalance cost

## Summary

On 731 days of real GB half-hourly demand (2024–2025), a gradient-boosted model using calendar, recent demand history and a weather forecast cuts mean absolute error by **40.5%** against a seasonal naive baseline (1,245 MW vs 2,093 MW). Almost all of the remaining error is systematic, not random:

1. **The model under-forecasts on average** (+238 MW), and the gap widened in 2025 (+146 MW in 2024, +330 MW in 2025).
2. **Special days are the largest single failures.** Christmas Day and Boxing Day are over-forecast by 2.4–4.5 GW.
3. **High system prices carry the most cost.** Half-hours above £100/MWh are 28% of the time but 46% of the main model's gross cost (`cost.json`, `segments.csv`). Cold days are under-forecast by 574 MW on average, and the 16:00–20:00 window by +403 MW of bias.
4. **Forecast error is linked to price.** Under-forecasts coincide with high system prices, which is where they cost the most.

## Data

| Input | Source | Use |
|---|---|---|
| Initial national demand (INDO), half-hourly | Elexon BMRS | Target |
| System buy/sell prices and net imbalance volume | Elexon BMRS (DISEBSP) | Imbalance cost |
| Temperature and wind, 4-city population-weighted | Open-Meteo Historical Forecast API | Weather inputs |
| Observed temperature and wind (ERA5) | Open-Meteo archive | Upper bound only |
| APX day-ahead price | Elexon BMRS (MID) | Context, not used in the cost |

Period: 1 Jan 2023 to 31 Dec 2025. Models train on 2023 and are tested on 2024–2025.

**Data quality** (`results/data_quality.json`): 52,763 raw demand rows. 156 were exact duplicates at weekly download boundaries, and all had identical values. One further row falls outside the 2023–2025 window. Of the 52,608 expected half-hours, 2 are absent from the source. 6 clock-change duplicates (autumn, local 01:00–01:59 repeated) are dropped, leaving 52,600 rows. The identity 52,763 − 156 − 1 − 6 − 0 = 52,600 holds. No demand values were zero or negative. 3,043 half-hours (5.8%) have a negative system price.

## Method

- **Setup:** day-ahead. Each forecast is issued at 10:00 London time on day D-1 and covers the 48 half-hours of day D.
- **No look-ahead:** the newest demand used is from day D-2, because day D-1 is not complete at issue time. Weather inputs are the forecasts that existed at the time, not reanalysis.
- **Retraining:** monthly, expanding window, using only days before the month being forecast.
- **Models:**
  - Seasonal naive: the same time last week.
  - Mean of the last 7 comparable days.
  - Gradient boosting (scikit-learn `HistGradientBoostingRegressor`), in three variants: no weather, weather forecast, observed weather.
- **Imbalance cost:** a position equal to the forecast. Each half-hour's error is priced at the system buy price when short and the system sell price when long. Costs are for a hypothetical book covering all GB demand, so read them as relative comparisons, not P&L.

## Results

### Accuracy (test set, 35,079 half-hours)

| Model | MAE (MW) | MAPE | Bias (MW, + = under) | MAE vs naive |
|---|---|---|---|---|
| Seasonal naive | 2,093 | 8.06% | −34 | — |
| Mean of last 7 days | 2,088 | 8.18% | −27 | −0.2% |
| GBM, no weather | 1,713 | 6.54% | +472 | −18.2% |
| **GBM + weather forecast** | **1,245** | **4.83%** | **+238** | **−40.5%** |
| GBM + observed weather | 1,246 | 4.83% | +226 | −40.5% |

Weather is worth about 470 MW of MAE. Using observed weather instead of forecasts changes almost nothing (1 MW). The temperature forecast is accurate: its average error against observed temperature is 0.9°C, so weather forecast error is not the limiting factor here. Demand history and calendar are.

### Where the error sits (GBM + weather forecast)

| Segment | MAE (MW) | Bias (MW) | Reduction vs naive |
|---|---|---|---|
| Cold days (<5°C) | 1,487 | **+574** | 50% |
| Mild days (5–15°C) | 1,258 | +214 | 42% |
| Warm days (>15°C) | 1,129 | +165 | 31% |
| Winter | 1,440 | **+397** | 49% |
| Summer | 1,086 | +65 | 30% |
| Evening peak 16:00–20:00 | 1,280 | **+403** | 41% |
| Bank holidays (12 days) | 2,148 | **−761** | 39% |
| Negative-price half-hours | 1,427 | **−815** | 38% |
| Prices above £100/MWh | 1,248 | **+619** | 42.5% |

Bias by clock hour peaks at the morning ramp (08:00–09:59, about +410 MW) and the evening peak (17:00–19:59, about +440 to +465 MW). Overnight is closer to zero.

**Trend.** Mean bias rose from +146 MW in 2024 to +330 MW in 2025, while mean actual demand fell slightly (26,253 → 26,122 MW). The model's mean forecast fell faster than demand (26,107 → 25,792 MW). A likely cause is that tree models cannot extrapolate a trend, so a shift in level shows up as persistent under-forecasting. This is not tested here.

**Special days.** Errors on the largest holiday days:

| Day | Actual (MW, mean) | Forecast (MW, mean) | Error (MW) |
|---|---|---|---|
| 25 Dec 2024 | 24,470 | 27,550 | −3,080 |
| 26 Dec 2024 | 25,172 | 27,554 | −2,382 |
| 25 Dec 2025 | 25,292 | 29,776 | −4,483 |
| 26 Dec 2025 | 25,976 | 28,440 | −2,463 |

The model treats Christmas as an ordinary weekend-like day. The holiday flag is shared with other bank holidays and does not separate the Christmas period. Spring and summer bank holidays are not consistently over-forecast, which points to a holiday-type effect rather than a single fixed bias.

### Imbalance cost (hypothetical book covering all GB demand)

| Forecast | Gross exposure (£m) | Saving vs naive | Net cost (£m) | Share of gross cost from under-forecasting |
|---|---|---|---|---|
| Seasonal naive | 3,040 | — | 678 | 60% |
| Mean of last 7 days | 2,930 | 3.6% | 724 | 61% |
| GBM, no weather | 2,500 | 17.8% | 1,187 | 73% |
| **GBM + weather forecast** | **1,749** | **42.5%** | 648 | 67% |
| GBM + observed weather | 1,737 | 42.9% | 626 | 67% |

- **Gross exposure** is the sum of |cost|, the exposure a desk carries when errors do not cancel. It is the most useful figure here.
- **Net cost** is positive for every model, because under-forecasting is the dominant error and it is paid at the system price.
- **Concentration.** The top 1% of half-hours (350 periods) carry 9.5% of the cost of the main model. Cost is spread across many periods, but a small set of scarcity events matters.
- **Price link.** Error and system price are positively correlated (r = 0.18). Under-forecasts happen when prices are high, so the costliest periods are the ones the model misses.

## What this means for forecasting

1. **Fix the special-days calendar first.** Christmas Day and Boxing Day account for several GW of error in each year. A dedicated holiday-type feature (Christmas period, Easter, bank-holiday Monday, and days to or from them) is a low-effort fix.
2. **Handle the trend.** The 2025 bias suggests the model needs a level correction. Options are a linear trend feature, retraining on a shorter window, or modelling residuals from a seasonal baseline.
3. **Target the peaks and cold days.** Under-forecasts concentrate in cold, high-demand evening periods. Heating-related non-linear terms, or separate models for the morning and evening ramps, are the next candidates.
4. **Use the imbalance cost to rank improvements.** MAE alone does not show that a 1-point gain on cold days is worth more than on warm days. Here, half-hours above £100/MWh carry 46% of the cost against 28% of the time. Per half-hour, cold days cost about 1.8 times the average and those high-price periods about 1.6 times, against 1.3 times for the evening peak (`segments.csv`, gross cost columns). Cold and high-price periods are the priority.

## Limitations

- **Demand definition.** Elexon defines INDO as "the demand metered by the National Electricity Transmission System Operator (NETSO) taking into account transmission losses but not including station transformer load, pumped storage demand or Interconnector demand" (Elexon BSC glossary, "Initial National Demand Out-Turn", printed 5 December 2026, saved as `Initial National Demand Out-Turn - Elexon BSC.pdf` in the project root). The definition is based on the transmission company's operational metering, so INDO is transmission-level demand and not a single portfolio's load. The definition does not say whether embedded (distribution-connected) generation is included, and this report does not establish it. A secondary source says most embedded solar is excluded, which would be one plausible reason for midday summer error; that remains untested here.
- **Cost is hypothetical.** The position is the forecast, the book covers all GB demand, and there is no hedging, bidding or BM action. The figures compare forecasts, not profit.
- **Weather inputs.** The Open-Meteo historical forecast is the best available proxy for the forecast that existed at issue time, but it is not guaranteed to be the exact 10:00 run. The weather weights (London 40%, the other three cities 20% each) are a simple assumption.
- **Holiday calendar.** The `holidays` UK calendar is applied as is. It does not model regional differences or the bridging-day effect.
- **No tuning.** Hyperparameters were not searched. The model is a baseline for this analysis, not a tuned production model.
- **No uncertainty.** Point forecasts only.

## Reproducing

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/energy-forecast fetch           # downloads and caches raw data (needs network); skip if the snapshot is present
.venv/bin/energy-forecast pipeline        # prepare, backtest, analyse and train, about 5 minutes
```

Outputs: `analysis/results/` (`metrics.json`, `segments.csv`, `cost.json`, `data_quality.json`, `mae_by_halfhour.csv`, `figures/`).

## Where each number comes from

| Figure in this report | File under `analysis/results/` |
|---|---|
| Row counts, duplicates, window and clock-change removals, 2 half-hours absent | `data_quality.json` |
| Weather forecast vs observed temperature error (0.9 °C) | `data_quality.json` (`temp_forecast_vs_observed_MAE_C`) |
| MAE, MAPE, RMSE, bias for each candidate; 40.5% reduction; the 2024/2025 split | `metrics.json` (`models`, `metadata.by_year`) |
| Correlation of error with system price (r = 0.18) | `metrics.json` (`corr_error_vs_price`) |
| Segment MAE and bias (cold, mild, warm, winter, summer, peak, bank holiday, price regime) | `segments.csv` |
| Bias by half-hour of day (morning ramp, evening peak) | `bias_by_halfhour.csv` |
| Christmas and other bank-holiday errors | `bank_holidays.csv` |
| Gross and net cost, share from under-forecasting, savings | `cost.json` |
| Gross cost by segment and share of cost in each price band | `segments.csv` (`gross_cost_GBP_m` columns) |
| Top 1% of half-hours carry 9.5% of cost; negative prices 6.25% of half-hours | `cost.json` (`concentration`, `negative_price_periods`) |
| MAE by half-hour of day (figure) | `mae_by_halfhour.csv`, `figures/mae_by_time_of_day.png` |

Figures are in `figures/`. The smoke gate result is in `smoke.json`. The monitoring report is in `monitoring/`.
