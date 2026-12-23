> **Annual expansion:** See `../caiso-demand-year/README.md` for the full 2025 evaluation, rolling hourly baseline, and corrected validation-to-first-forecast timing. The earlier experiment used the complete final validation day even though its first forecast was issued that morning; its selection freeze alone does not establish strict operational availability. Original numerical artifacts are preserved below.

# CAISO demand forecasting → generator scheduling

**Timing update:** The revised 9 a.m. forecast / assumed two-hour delay experiment is in the adjacent [caiso-demand-9am](../caiso-demand-9am/README.md) folder. This folder preserves the earlier noon experiment.

**Latest: Stage 4—uncertainty selection and a tuned reserve baseline.** Open `04_uncertainty_selection_and_reserves.ipynb` and `STAGE4_RUNDOWN.md`. Choices were frozen on validation, then evaluated on July 15–August 14, 2025. **The test is now scored.** Earlier Stage 1–3 notes saying it is unscored describe historical snapshots. Base-fleet test results show the tuned reserve baseline recovers nearly all gains over mean-only scheduling; economically selected scenarios do not consistently outperform it. See the full cost and energy-service comparisons before drawing conclusions.

**Latest: Stage 3 GP comparison.** Open `03_gaussian_process_comparison.ipynb` and `STAGE3_RUNDOWN.md` for the four-model A/B comparison and history-window sensitivity. Reproduce with `python src/run_stage3.py`. The held-out test remains unscored.

**Stage 2 is now available:** open `02_bayesian_forecasting_and_uncertainty.ipynb` and `STAGE2_RUNDOWN.md` for Bayesian autoregression, model checking, the A comparison, and the first B experiment. Run `python src/run_stage2.py` to reproduce. The sections below document the original Stage 1 snapshot; their “next” tasks are historical. New results live in separate `stage2/` folders.

Stage 1 of the course project: data preparation, naive forecasts, and a working scheduling experiment for Approach A. Approach B comes next, after fitting a probabilistic model.

This follows the earlier CAISO Battery project's procedure: download → clean → baseline → optimize → summarize → plot. Separate modules and raw/processed folders mirror that project. Demand replaces LMP prices; generator costs replace battery revenues. The original battery project was read for reference and was not modified.

## Start here

Open `01_data_baselines_and_scheduling.ipynb` for an annotated walkthrough with saved results. The scripts are the reusable implementation.

```sh
cd /path/to/caiso-demand
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/main.py
python -m unittest discover -s tests -v
```

Data and results are included, so the first run needs no download. To verify/download cached raw data again:

```sh
python src/main.py --download
```

`config.json` controls dates and the system area. Raw ZIPs are reused; requests have timeouts and bounded retries. Do not reuse caches for a different report/area without checking the cached query metadata. Current ZIPs contain all areas; filtering explicitly selects `CA ISO-TAC`, `ACTUAL`, and `SYS_FCST_ACT_MW`. Individual TAC areas must not be summed with the system total.

## Experiment definition

- Target: CAISO system hourly integrated demand, MW, not net demand or price.
- Source: CAISO OASIS `SLD_FCST`, `market_run_id=ACTUAL`, version 1. Query URLs, retrieval times, and SHA-256 file hashes are saved in `data/raw/manifest.json`.
- Training delivery dates: January 1–June 30, 2025.
- Validation: July 1–14, 2025 (14 days).
- Test: July 15–August 14, 2025 (31 days). Test targets are downloaded but not scored by default.
- Forecast origin: noon Pacific on the preceding day. A conservative **assumed**, not source-verified, two-hour publication delay is imposed after each observation's interval end.
- Historical mean is frozen using training observations available by the earliest validation origin's information cutoff. Fleet capacity scaling uses that same available training subset.
- Seasonal naive uses the same local hour seven calendar days earlier. Prior validation observations may enter later forecasts only after their assumed availability time.
- UTC provides unique ordered timestamps; Pacific time defines delivery dates and weekly seasonality. The spring DST day remains in training (23 hours). Non-24-hour evaluation days and ambiguous weekly lag hours are excluded and logged; they are not interpolated.
- Actuals are retrospectively retrieved, not historical data vintages. This does not verify what values were published at each forecast origin. Report this limitation.

## Simulated fleet and scheduling

Three aggregated hypothetical generators have capacities equal to 60%, 30%, and 25% of available training peak demand, and variable costs of $25, $65, and $160/MWh. Hourly ramp limits are 8%, 18%, and 25% of that peak. Startup and hourly no-load costs are explicit in `generator_fleet.csv`; startup coefficients have units dollars per MW of reference peak per startup, and no-load coefficients dollars per MW of reference peak per committed hour. These are illustrative assumptions, not estimated CAISO costs.

A mixed-integer optimization chooses the next day's hourly on/off commitments using forecast demand. Afterward, actual demand is revealed **one hour at a time**, and a linear program redispatches only committed generators with interhour ramp limits. It does not see later actual demand. Emergency energy costs $1,000/MWh and is limited to 8% of training peak each hour. Remaining shortage costs $10,000/MWh in the objective. Physical operating cost excludes shortage penalties; both are reported. Free spill allows energy balance when ramp limits prevent reducing generation fast enough; fuel is still paid.

All generators reset off at each delivery day, and full-capacity startup/shutdown transitions are allowed. Ramp limits apply between consecutive on-hours. This is a simplified daily experiment: no network constraints, minimum stable output, minimum up/down times, storage, renewables, imports, or cross-day state. The scheduler anticipates a whole forecast day; realized recourse is myopic. Neither costs nor shortages describe actual CAISO operation.

## Outputs

- `data_audit.json`: coverage, duplicates, and split sizes.
- `demand_hourly.csv`: cleaned demand, local calendar columns, split labels.
- `baseline_predictions.csv`: origin, delivery timestamp, model, forecast, and actual.
- `forecast_metrics.csv`: MAE, RMSE, and signed bias (prediction minus actual).
- `generator_fleet.csv`: exact illustrative generator assumptions.
- `hourly_dispatch.csv`: generation, emergency energy, spill, unmet energy, and costs.
- `daily_scheduling_metrics.csv`: daily totals.
- `scheduling_summary.csv`: average daily totals for each model.
- `figures/`: demand/splits, a validation forecast day, and redispatch example.

## Next: Approaches A and B

A: Add Bayesian autoregression and a fixed-kernel GP with the same forecast origins and target days. First compare all point forecasts through this identical scheduler. Use paired daily differences; inspect peak and ramp errors. Use validation for model and fleet sensitivity choices.

B: Generate joint 24-hour posterior predictive trajectories from a fitted model. Implement a scenario scheduler with shared day-ahead commitments and an explicitly stated recourse information structure. Compare mean-only, original uncertainty, and deviations scaled by 0.5 and 1.5 around an unchanged mean. Reuse scenario draws across scales. This stage is **not implemented**: error bars or independent hourly samples would not substitute for a joint predictive model.

The current shortage levels are a diagnostic to inspect before freezing the simulated fleet. Tune sensitivity assumptions using validation only, and report them transparently. Do not select a fleet because it produces the desired model ranking.

When all model choices are frozen, unlock the held-out evaluation explicitly:

```sh
python src/main.py --include-test
```

That replaces the result tables with validation plus test outputs. Until then, the included results are validation evidence only.

## Sources and AI use

Official query definitions and data-source distinctions: [CAISO OASIS FAQ](https://www.caiso.com/documents/oasis-frequently-asked-questions.pdf).
Related decision-focused work: [Donti, Amos, and Kolter (2017)](https://arxiv.org/abs/1703.04529).
GP extension: [Saad et al. (2023)](https://arxiv.org/abs/2307.09607).

AI assistance was used to inspect the earlier project structure, implement this starter pipeline and verification checks, download public data, and draft documentation. 
