# Stage 4 rundown: statistical versus economic uncertainty and a reserve baseline

Start with `04_uncertainty_selection_and_reserves.ipynb`. This stage adds both requested experiments and evaluates their frozen choices on the previously unscored test period. Earlier stage results remain historical validation-only snapshots.

## What was added

1. Select uncertainty scale by validation CRPS (statistical quality).
2. Separately select uncertainty scale by validation operating cost **plus the fixed shortage penalty** (economic quality).
3. Add a deterministic mean-plus-reserve forecast-uplift baseline, selecting its margin by that same economic objective.
4. Freeze all selections and fitted models, then evaluate on July 15–August 14, 2025 (31 days / 744 hourly targets per forecaster).
5. Repeat under capacity/ramp multipliers 0.9, 1.0, and 1.1; report all settings instead of selecting a fleet after test evaluation.

Original AR, the stronger 28-day AR, and GP are all included. No model parameters were re-estimated on test targets. Forecasts can condition on earlier test observations once they become available at a later origin; that is the declared rolling forecasting policy, not test-based model selection.

## Protocol fixed before test scoring

`stage4_spec.json` sets uncertainty scales [0.5, 0.75, 1.0, 1.25, 1.5, 2.0] and reserve fractions [0%, 2.5%, 5%, 7.5%, 10%, 15%, 20%]. Each day has 2,000 predictive draws and 24 planning scenarios. Emergency energy costs $1,000/MWh and is capped at 8% of the original training peak. Unmet demand incurs a fixed $10,000/MWh penalty in economic selection and planning.

Statistical selection minimizes mean hourly CRPS. Economic selection minimizes mean daily fuel/startup/no-load/emergency cost plus the shortage penalty. Values within $1/day of the economic minimum are treated as ties, choosing the smaller intervention. Statistical ties use a 1e-9 MW tolerance and choose the smaller scale.

The reserve heuristic schedules against `(1 + reserve_fraction) * predicted_mean`, then replays actual demand using the same generators and causal dispatch. It is a forecast-uplift safety-margin baseline, not a model of a separate CAISO ancillary-service market. Its uplift is not counted as a new, more accurate demand forecast.

The three fleet sizes are sensitivities, with capacity and ramp limits scaled together while cost coefficients and emergency capacity stay fixed. CRPS-selected scale is shared across fleet sizes; economically selected scale and reserve margin are chosen separately for each known fleet setting.

Before the first test score, the code wrote `frozen_protocol.json` containing the choices, source/data/spec/config hashes, and fitted-model hash. Test evaluation verifies them and loads frozen model fits. It does not refit the GP or AR, retune choices, select a winning fleet, or scan alternative test policies after seeing outcomes. A completed run is retained rather than silently rerun with new selections.

## Selected settings: base fleet

| Model | CRPS-selected scale | Cost-selected scale | Tuned reserve fraction |
|---|---:|---:|---:|
| Original AR | 2 | 1.25 | 15% |
| 28-day AR | 1.25 | 1 | 7.5% |
| GP | 1 | 1.25 | 15% |

These are selections over the declared finite grids, not globally optimal scales. A boundary choice (such as scale 2.0) does not establish that larger values would be worse. The selected scales are validation choices, not the best scales found retrospectively on test. Different selections support a question about statistical versus operational objectives; identical selections are also a valid outcome.

## Held-out test outcomes: base fleet

Operating cost excludes the separately reported shortage penalty. Energy columns are means of daily totals; shortage hours are totals across all 744 test hours. Energy-served percentage is weighted by demand energy, not an unweighted average of daily percentages.

| Model | Policy | Operating cost/day | Unmet MWh/day | Emergency MWh/day | Shortage hours | Energy served |
|---|---|---:|---:|---:|---:|---:|
| Original AR | mean_only | $30,201,707 | 542.4 | 3,835.4 | 16 | 99.923% |
| Original AR | original_uncertainty | $27,474,502 | 0.0 | 476.9 | 0 | 100.000% |
| Original AR | crps_selected_uncertainty | $27,081,381 | 0.0 | 0.0 | 0 | 100.000% |
| Original AR | cost_selected_uncertainty | $27,148,860 | 0.0 | 86.6 | 0 | 100.000% |
| Original AR | tuned_reserve | $27,081,357 | 0.0 | 0.0 | 0 | 100.000% |
| 28-day AR | mean_only | $28,316,771 | 146.1 | 1,510.1 | 6 | 99.979% |
| 28-day AR | original_uncertainty | $27,078,173 | 0.0 | 0.0 | 0 | 100.000% |
| 28-day AR | crps_selected_uncertainty | $27,079,695 | 0.0 | 0.0 | 0 | 100.000% |
| 28-day AR | cost_selected_uncertainty | $27,078,173 | 0.0 | 0.0 | 0 | 100.000% |
| 28-day AR | tuned_reserve | $27,116,231 | 0.0 | 46.1 | 0 | 100.000% |
| GP | mean_only | $30,875,410 | 661.8 | 4,664.0 | 19 | 99.906% |
| GP | original_uncertainty | $27,086,793 | 0.0 | 11.6 | 0 | 100.000% |
| GP | crps_selected_uncertainty | $27,086,793 | 0.0 | 11.6 | 0 | 100.000% |
| GP | cost_selected_uncertainty | $27,079,180 | 0.0 | 0.0 | 0 | 100.000% |
| GP | tuned_reserve | $27,078,852 | 0.0 | 0.0 | 0 | 100.000% |

## Compare scenarios with the stronger reserve baseline

Negative differences favor economically selected scenarios; positive differences favor the reserve heuristic. Both policies were tuned on validation using the same penalized objective.

| Model | Scenario operating cost minus reserve/day | Scenario unmet energy minus reserve/day | Scenario penalized cost minus reserve/day |
|---|---:|---:|---:|
| Original AR | $67,502 | 0.0 MWh | $67,502 |
| 28-day AR | $-38,058 | 0.0 MWh | $-38,058 |
| GP | $328 | 0.0 MWh | $328 |

Do not infer that predictive scenarios are necessary just because they beat mean-only scheduling. The reserve baseline tests whether a simpler safety margin recovers those benefits. Nor should the best test policy be used to retroactively change the frozen validation selection. These are descriptive paired outcomes, not significance tests.

The statistical experiment compares the same model means at different uncertainty scales, so point MAE/RMSE is unchanged across its uncertainty policies. Reserve uplift is a planning heuristic, not a point-forecast accuracy improvement. CRPS and interval scores are reported for probability distributions, not for a deterministic reserve margin.

## What the held-out experiment shows

For the base fleet, cost-selected scenarios and the tuned reserve baseline both have zero observed unmet energy over 31 days. Their mean operating costs differ by less than 0.25% for every forecaster: scenarios cost about $67,502/day more for original AR, $38,058/day less for recent-history AR, and $328/day more for GP. These are descriptive differences, not evidence of statistical equivalence.

The reserve baseline therefore recovers nearly all the base-fleet benefit over mean-only scheduling. This weakens a broad claim that rich predictive scenarios are necessary in this simplified fleet, and strengthens the empirical contribution by exposing the role of a missing safety-margin baseline. Scenario benefits beyond reserve are small and model/fleet dependent here.

CRPS-selected scales produce lower test CRPS than cost-selected scales for each of the three models, while test operating-cost comparisons are mixed. In particular, the original AR's CRPS-selected policy is cheaper than its cost-selected policy on test. A validation-economic optimum does not guarantee a held-out-economic optimum.

GP has the lowest test point-forecast RMSE (about 2,055 MW), compared with 2,326 MW for original AR and 2,380 MW for recent-history AR, yet GP mean-only scheduling has the highest operating cost of these three. The forecast-ranking versus schedule-ranking distinction therefore remains visible on this held-out period.

The 28-day AR's validation accuracy advantage did not persist on test. It remains included rather than being removed after observing that reversal.

## Energy-service interpretation and physical adequacy

Unmet energy and emergency energy measure whether the fleet serves demand with planned resources. They do not measure improved thermodynamic generator efficiency. No fuel burn or emissions model has been introduced.

The held-out period may exceed the reference fleet's total available supply even if every unit is on. `test_hourly_dispatch.csv` retains fleet-capacity, offline-capacity, and ramp-limited shortage attribution. This separates forecasting/commitment failures from a physical supply-capacity floor that no uncertainty scale can remove.

## Remaining limitations

- This is a hypothetical single-bus fleet with daily reset, no renewable uncertainty/network/minimum up-down constraints, and illustrative prices.
- The planning recourse sees each entire scenario after shared commitment; it is a two-stage perfect-information approximation. Realized replay is causal hourly dispatch.
- GP is empirical Bayes with frozen hyperparameters; AR posteriors are frozen before validation. History-window and preprocessing differences are retained and disclosed.
- One fixed predictive RNG schedule and 24 planning scenarios are used. Earlier stages checked 12 scenarios; additional seeds and larger scenario sets would strengthen evidence.
- Selection used only 14 validation days; validation had already been explored during development. The candidate grid was frozen before this first test scoring, but there is no preregistered or wholly independent confirmatory study.
- The two-hour publication lag is assumed, and the actual data were retrospectively retrieved.
- No significance or universal-best-model claim is supported by this one 31-day test period.

**The test is now scored.** Further model/parameter selection requires a new evaluation period if it is to have an untouched test assessment. Historical Stage 1–3 notes saying “test unscored” describe those earlier snapshots.

## Reproduce / inspect

From the project directory:

```sh
python src/run_stage4.py select
python src/run_stage4.py evaluate
python src/stage4_report.py
python -m unittest discover -s tests -v
```

For a completed packaged run, `select` refuses reselection after test scoring, and `evaluate` retains the existing result. To inspect the finished experiment, run the report script or open the notebook. For a from-scratch numerical reproduction, use a fresh directory containing the same `src/`, `config.json`, `stage4_spec.json`, `requirements.txt`, and `data/processed/demand_hourly.csv`, without the generated `data/processed/stage4/` folder. Run selection and evaluation there. This reproduces the same already-used test; it does not create a new independent assessment.

Files: `validation_distribution_scores.csv`, `validation_candidate_daily_metrics.csv`, `selection_choices.csv`, `frozen_protocol.json`, `model_fits.json`, `test_daily_policy_metrics.csv`, `test_policy_summary.csv`, `test_selected_distribution_scores.csv`, `test_paired_vs_reserve.csv`, hourly dispatch, solver diagnostics, forecast metrics, and the test-evaluation manifest.

Seven policy-selection/protocol tests were added, bringing the project to 24 tests. Tests cover validation-only selection, shortage-penalized objectives, ties, reserve construction, freeze checks, posterior serialization, and energy-weighted service reporting.

AI assisted implementation, experiments, verification, and documentation. Review assumptions and update the AI disclosure; write the submitted abstract in your own words.
