# CAISO demand forecasts and generator scheduling

We compare six demand forecasts and pass them through a common hypothetical three-generator simulator. We evaluate prediction accuracy, operating cost, emergency generation, and unmet energy.

## Data and forecast timing

- **Analysis history:** September 1, 2024 through December 31, 2025 (11,689 observed hourly intervals).
- **Evaluation:** every delivery day in January–December 2025 (365 days, 8,760 hours per forecast and scheduling policy).
- **Source:** publicly retrieved CAISO OASIS ACTUAL demand for CA ISO-TAC; the modeled quantity is gross demand, not net demand after renewable generation.
- **Forecast issue time:** 9 a.m. Pacific on the day before delivery. At that origin, the most recent usable observation covers 6–7 a.m., under the assumed two-hour delay after interval end.
- **Daylight saving:** the March 9 delivery day has 23 hours and November 2 has 25; both are included.

The configured end date `2026-01-01` is **exclusive**: no 2026 delivery demand is evaluated. Earlier downloaded files in `data/raw/` provide retrieval provenance but are not all part of the analysis. Contiguous analysis starts September 1, 2024 to avoid a confirmed missing earlier source hour; no evaluation demand is imputed.

## Forecasting models

| Model | Available history and method |
| --- | --- |
| 15-day rolling hourly average | Latest 360 available observations, averaged separately by Pacific clock hour |
| 15-day flat rolling average | Same 360 observations, averaged into one constant forecast |
| Weekly persistence | Corresponding local hour one week earlier, with logged fallbacks around DST |
| Bayesian AR: longer history | Up to six months of earlier training history; shorter initial warm-up |
| Bayesian AR: recent history | Latest 672 available training hours (28 days) |
| Gaussian process | 672-hour kernel-fitting window and rolling 672-hour daily conditioning window |

Both AR models use lagged demand, daily Fourier harmonics, and weekday indicators, with conjugate posterior inference and 2,000 recursive predictive trajectories. Their point forecasts are hourly trajectory averages. GP uses daily/weekly structure and short-term variation, fitting kernel hyperparameters by marginal likelihood and generating a conditional mean and joint predictive trajectories. Kernel hyperparameters are treated as fixed estimates. Rolling-baseline hour groups can contain 14 or 16 observations around DST rather than exactly 15.

## Monthly training, validation, and evaluation

For each evaluation month:

1. Fit model parameters using history available **before the first validation forecast**. The longer-history AR uses up to six months; recent-history AR and GP kernel fitting use 28 days. Initial longer-history fits have fewer than six months because the dataset starts in September 2024.
2. Replay **14 completed validation delivery days** using those fitted parameters and information available at each forecast origin.
3. Select uncertainty scales by CRPS and, separately, by operating cost plus a $10,000/MWh unmet-energy penalty. Select reserve margins using the same economic objective.
4. Leave a **conditioning-only gap day** between validation delivery days and evaluation delivery days. It supplies available forecast inputs but is not another validation target. All validation outcomes plus their assumed publication delay are available before the first evaluation forecast.
5. Freeze fitted parameters and selected scheduling settings for the evaluation month. Make a new day-ahead forecast and schedule each day, then replay hourly dispatch against observed demand.
6. Advance one month and repeat. Newly available observations update AR lag inputs, GP conditioning, and rolling baselines daily. Earlier evaluation months can legitimately become history for later months; future observations cannot influence an earlier forecast.

| Evaluation month | Validation delivery dates (inclusive) | Gap day / first evaluation forecast issued at 9 a.m. |
| --- | --- | --- |
| 2025-01 | 2024-12-17 to 2024-12-30 | 2024-12-31 |
| 2025-02 | 2025-01-17 to 2025-01-30 | 2025-01-31 |
| 2025-03 | 2025-02-14 to 2025-02-27 | 2025-02-28 |
| 2025-04 | 2025-03-17 to 2025-03-30 | 2025-03-31 |
| 2025-05 | 2025-04-16 to 2025-04-29 | 2025-04-30 |
| 2025-06 | 2025-05-17 to 2025-05-30 | 2025-05-31 |
| 2025-07 | 2025-06-16 to 2025-06-29 | 2025-06-30 |
| 2025-08 | 2025-07-17 to 2025-07-30 | 2025-07-31 |
| 2025-09 | 2025-08-17 to 2025-08-30 | 2025-08-31 |
| 2025-10 | 2025-09-16 to 2025-09-29 | 2025-09-30 |
| 2025-11 | 2025-10-17 to 2025-10-30 | 2025-10-31 |
| 2025-12 | 2025-11-16 to 2025-11-29 | 2025-11-30 |

The dates `validation_start`, `validation_end_exclusive`, and `test_start` in `config.json` describe the **initial January configuration**. They are not a single fixed split for the whole experiment: `src/run_annual.py::month_config` constructs the rolling dates above, and `data/processed/annual/protocol.json` records all twelve monthly configurations. `annual_spec.json` defines the full evaluation year and candidate grids.


## Start here: results corresponding to the report

Open [the annual results notebook](05_full_year_rolling_evaluation.ipynb), or browse the readable tables below. Their CSV counterparts preserve full precision.

| Table | Comparison |
| --- | --- |
| [Forecasts and mean-only schedules](tables/01_forecasts_and_mean_scheduling.md) | All six forecasts: RMSE, MAE, cost, emergency energy, unmet energy |
| [Predictive uncertainty](tables/02_predictive_uncertainty.md) | Both AR models and GP: CRPS, 80%/95% coverage, interval width |
| [Scheduling policies](tables/03_scheduling_policies.md) | Both AR models and GP across all five policies |
| [Scenarios versus reserve](tables/04_scenarios_vs_reserve_by_fleet.md) | All three declared fleet sizes; cost and service differences |

Headline operational results use the **reference fleet** (capacity/ramp multiplier 1.0). Cost and energy outcomes are average daily values over the year. **Operating cost excludes unmet-demand penalties**, while economic validation selection includes them. The deterministic baselines have no evaluated predictive distributions; their CRPS and interval coverage are not reported. See [the detailed rundown](ANNUAL_RUNDOWN.md) for the full methods and findings.

## Figures

- [Forecast RMSE and mean-only cost](figures/annual/annual_forecast_and_cost.png): all six forecasting models.
- [Predictive uncertainty](figures/annual/annual_uncertainty.png): CRPS and interval coverage, with nominal 80%/95% reference lines.
- [Scheduling policies](figures/annual/annual_policies.png): operating cost, emergency generation, and unmet energy for both AR models and GP.
- [Monthly scenario-versus-reserve differences](figures/annual/monthly_scenario_vs_reserve.png): operating cost excluding penalties; negative values favor scenarios.
- [Fleet sensitivity](figures/annual/fleet_sensitivity.png): economically selected scenarios versus tuned reserve for capacity/ramp multipliers 0.9, 1.0, and 1.1.

There are **three scheduling families**, with **five policies** for each probabilistic model:

1. Mean-only scheduling.
2. Predictive-scenario scheduling, with original, CRPS-selected, or economically selected uncertainty.
3. Mean-based scheduling with a validation-tuned reserve margin.

## Reproduce figures and tables without rerunning optimization

From this project directory, install the recorded dependencies in your Python environment and run:

```sh
python -m pip install -r requirements-lock.txt
python src/annual_report.py
```

The report generator reads saved numerical summaries and writes `tables/`, `figures/annual/`, the notebook, and the rundown. It does not retune models or change simulation outcomes. Detailed daily predictions and monthly choices remain available in the audit outputs.


## Run the numerical evaluation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/run_annual.py --workers 4
# If a fresh replay stops on October's statistical-score positivity guard:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/resume_scoring.py
python src/annual_report.py
```

The supplied experiment is already complete, so completed months are retained. A full fresh replay is computationally heavier than rebuilding plots. For replay, copy the project, move the existing `data/processed/annual/` results aside, and use the same frozen configuration/data/source. The second command applies the documented scoring-only correction and completes aggregation if needed. Source/config/data changes after protocol freeze are rejected; a genuinely different experiment needs its own output directory. `environment.json` records the original runtime.

## Code and data guide

| File or directory | Purpose |
| --- | --- |
| `src/run_annual.py` | Monthly splits, model fitting, validation selection, evaluation, and aggregation |
| `src/annual_baselines.py` | Rolling hourly/flat and weekly baselines; delivery-day timing |
| `src/bayesian_ar.py` | AR posterior inference, recursive predictive trajectories, empirical CRPS |
| `src/gaussian_process.py` | GP kernels, marginal-likelihood fitting, prediction, Gaussian CRPS |
| `src/scenario_scheduler.py` | Centered uncertainty scales and shared-commitment scenario optimization |
| `src/dispatch_optimizer.py` | Fleet specification and causal hourly redispatch |
| `src/policy_selection.py` | Validation selection and reserve targets |
| `src/data_loader.py`, `src/clean_demand.py` | Public CAISO retrieval and data cleaning |
| `src/annual_report.py` | Final tables, five figures, notebook, and rundown |
| `scripts/prepare_data.py` | Rebuild/verify the dataset from cached raw downloads |
| `scripts/resume_scoring.py` | Disclosed statistical-scoring correction, preserving frozen choices |
| `tests/` | Unit tests and independent annual-result/dispatch checks |
| `data/raw/` | Public inputs, retrieval metadata, and hashes |
| `data/processed/annual/months/` | Monthly frozen models/choices, validation records, forecasts, scenarios, and dispatch |
| `data/processed/annual/` | Full-precision annual/monthly/seasonal summaries and frozen protocol |
| `tables/` | Report-facing CSV and Markdown tables |
| `annual_spec.json`, `config.json` | Candidate grids, data timing, and evaluation settings |

