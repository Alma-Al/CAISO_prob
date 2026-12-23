# Tables corresponding to the report

CSV files retain full precision; Markdown files round values for reading.
All results evaluate January–December 2025. Tables 1–3 use the reference fleet.
Operating cost excludes the unmet-demand penalty; validation economic selection includes it.
Energy and cost outcomes are average daily values, while RMSE and coverage use all 8,760 hours.

1. `01_forecasts_and_mean_scheduling`: all six forecasts under the same mean-only scheduler.
2. `02_predictive_uncertainty`: three probabilistic models and three uncertainty settings. Lower CRPS is better. Coverage targets are 80% and 95%; coverage alone does not establish sharpness. Deterministic baseline CRPS/interval coverage were not evaluated.
3. `03_scheduling_policies`: three model families across all five policies. Mean-only, predictive scenarios, and mean plus reserve are the three scheduling families; scenario uncertainty has three variants.
4. `04_scenarios_vs_reserve_by_fleet`: economically selected scenarios minus tuned reserve across all declared fleet cases. Negative cost differences favor scenarios. Inspect unmet energy alongside cost. Sensitivity cases are not independent replications.

The source records, monthly outcomes, and validation choices remain in `data/processed/annual/`.
