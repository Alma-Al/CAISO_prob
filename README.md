# CAISO_prob

Does better day-ahead price forecasting lead to better battery schedules? Each test day, every model forecasts SP15 hourly prices from past data only. The optimizer plans a battery schedule on the forecast, and the schedule is scored at actual prices against the best possible schedule (regret).

## Setup

- **Data:** CAISO day-ahead LMP, SP15, 2024 (hourly, via GridStatus).
- **Battery:** 100 MWh / 25 MW, 85% round-trip efficiency (`src/battery_config.py`).
- **Daily rules:** start and end each day at 50% charge, at most 1 cycle per day, no charging and discharging in the same hour.
- **Test period:** Feb 1 – Dec 31, 2024 (333 days; DST days skipped).
- **Regret** = perfect-foresight revenue − revenue from the forecast-based schedule at actual prices.

## Models

All models see the same 21 days of history unless noted.

| Model | Description |
|---|---|
| `flat_21d` | One average price for all 24 hours (no daily shape) |
| `naive_21d` | Each hour = that hour's average over the last 21 days |
| `naive_7d` | Same, over the last 7 days (reference) |
| `bayesian_ar_21d` | Bayesian linear regression on prices 1h, 24h, 168h earlier + hour of day |
| `gp_21d` | Gaussian process: daily shape + weekly shape + short-term drift + noise |
| `gp_daily_21d` | Gaussian process: daily shape + noise only |


## Results (2024)

| Model | MAE ($/MWh) | Regret ($/day) | Capture |
|---|---|---|---|
| `naive_7d` | 8.84 | **184** | **96.0%** |
| `bayesian_ar_21d` | **7.90** | 196 | 95.7% |
| `naive_21d` | 10.52 | 214 | 95.4% |
| `gp_21d` | 8.49 | 254 | 94.5% |
| `gp_daily_21d` | 10.21 | 455 | 90.1% |
| `flat_21d` | 18.73 | 4,607 | 0% |
| rule-based | — | 2,580 | 44.0% |

Capture = share of perfect-foresight revenue earned.

## Run

```
python src/main.py         # rule-based vs. perfect foresight on the full year
python src/evaluation.py   # forecasts + scores -> data/processed/forecast_eval_*.csv
python src/analysis.py     # summary table + plots -> data/processed/eval_*.html
```

`evaluation.py` resumes from its output files; delete `forecast_eval_daily.csv` and `forecast_eval_hourly.csv` to rerun from scratch.
