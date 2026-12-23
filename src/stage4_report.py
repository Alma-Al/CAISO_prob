"""Generate read-only documentation/notebook/figures after frozen test evaluation."""
from pathlib import Path
import base64,contextlib,io,json,os
import pandas as pd
import numpy as np
from stage4_visualization import save_stage4_figures,MODELS,NAMES,POLICIES

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'data/processed/stage4'


def report():
    manifest=json.loads((P/'test_evaluation_manifest.json').read_text())
    if manifest['status']!='complete':raise ValueError('Complete frozen test evaluation first')
    save_stage4_figures(ROOT)
    choices=pd.read_csv(P/'selection_choices.csv');summary=pd.read_csv(P/'test_policy_summary.csv')
    scores=pd.read_csv(P/'test_selected_distribution_scores.csv');forecast=pd.read_csv(P/'test_forecast_metrics.csv')
    base=summary[summary.capacity_scale==1].set_index(['model','policy'])
    text='''# Stage 4 rundown: statistical versus economic uncertainty and a reserve baseline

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
'''
    for row in choices[choices.capacity_scale==1].itertuples():
        text+=f'| {NAMES[row.model]} | {row.crps_selected_alpha:g} | {row.cost_selected_alpha:g} | {100*row.reserve_fraction:g}% |\n'
    text+='''
These are selections over the declared finite grids, not globally optimal scales. A boundary choice (such as scale 2.0) does not establish that larger values would be worse. The selected scales are validation choices, not the best scales found retrospectively on test. Different selections support a question about statistical versus operational objectives; identical selections are also a valid outcome.

## Held-out test outcomes: base fleet

Operating cost excludes the separately reported shortage penalty. Energy columns are means of daily totals; shortage hours are totals across all 744 test hours. Energy-served percentage is weighted by demand energy, not an unweighted average of daily percentages.

| Model | Policy | Operating cost/day | Unmet MWh/day | Emergency MWh/day | Shortage hours | Energy served |
|---|---|---:|---:|---:|---:|---:|
'''
    for model in MODELS:
        for policy in POLICIES:
            d=base.loc[(model,policy)]
            text+=f'| {NAMES[model]} | {policy} | ${d.operating_cost:,.0f} | {d.unmet_mwh:,.1f} | {d.emergency_mwh:,.1f} | {int(d.total_shortage_hours)} | {d.energy_served_percent:.3f}% |\n'
    text+='''
## Compare scenarios with the stronger reserve baseline

Negative differences favor economically selected scenarios; positive differences favor the reserve heuristic. Both policies were tuned on validation using the same penalized objective.

| Model | Scenario operating cost minus reserve/day | Scenario unmet energy minus reserve/day | Scenario penalized cost minus reserve/day |
|---|---:|---:|---:|
'''
    for model in MODELS:
        economic=base.loc[(model,'cost_selected_uncertainty')];reserve=base.loc[(model,'tuned_reserve')]
        text+=f'| {NAMES[model]} | ${economic.operating_cost-reserve.operating_cost:,.0f} | {economic.unmet_mwh-reserve.unmet_mwh:,.1f} MWh | ${economic.total_objective-reserve.total_objective:,.0f} |\n'
    text+='''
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
'''
    (ROOT/'STAGE4_RUNDOWN.md').write_text(text)
    notebook()


def notebook():
    cells=[];ns={};counter=0
    def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
    def code(s):
        nonlocal counter
        counter+=1;buf=io.StringIO()
        with contextlib.redirect_stdout(buf):exec(compile(s,'stage4_notebook','exec'),ns)
        outputs=[]
        if buf.getvalue():outputs.append(dict(output_type='stream',name='stdout',text=buf.getvalue().splitlines(True)))
        cells.append(dict(cell_type='code',metadata={},execution_count=counter,source=s.splitlines(True),outputs=outputs))
    def pic(name):
        nonlocal counter
        counter+=1;s=f"from IPython.display import Image, display\ndisplay(Image(filename=str(ROOT / 'figures/stage4/{name}')))"
        cells.append(dict(cell_type='code',metadata={},execution_count=counter,source=s.splitlines(True),outputs=[dict(output_type='display_data',metadata={},data={'image/png':base64.b64encode((ROOT/'figures/stage4'/name).read_bytes()).decode()})]))
    original_cwd=Path.cwd();os.chdir(ROOT)
    md('''# Statistical uncertainty, decision uncertainty, and a reserve baseline

This adds the two targeted extensions: choose an uncertainty scale by CRPS versus scheduling cost, and compare both with a validation-tuned mean-plus-reserve baseline.

All settings and fitted models were frozen before the first test evaluation. Test dates are July 15–August 14, 2025 (31 days, 744 targets per model). **The test is now scored.** Earlier notebooks are historical validation-only snapshots.

We include original AR, 28-day AR, and GP under three known fleet settings. These results concern a simulated scheduling system, not actual CAISO production costs or generator efficiency.''')
    code(r'''from pathlib import Path
import json
import numpy as np
import pandas as pd
candidates=[Path.cwd(),Path.cwd()/'outputs/caiso-demand',Path.cwd()/'caiso-demand']
ROOT=next((p for p in candidates if (p/'stage4_spec.json').exists()),None)
if ROOT is None:
    raise RuntimeError('Start in the caiso-demand project directory.')
RESULTS=ROOT/'data/processed/stage4'
frozen=json.loads((RESULTS/'frozen_protocol.json').read_text())
manifest=json.loads((RESULTS/'test_evaluation_manifest.json').read_text())
print('Selection split:',frozen['selection_split'])
print('Test scoring after freeze:',manifest['selection_frozen_before_test'])
print('Test days:',manifest['n_days'])
print('Test hours per model:',manifest['n_hours_per_forecaster'])
print('Uncertainty candidates:',frozen['specification']['uncertainty_scales'])
print('Reserve candidates:',frozen['specification']['reserve_fractions'])''')
    md(r'''## 1. Define the comparisons before scoring test

For each model choose $\alpha_{stat}$ by minimum validation CRPS. Separately choose $\alpha_{cost}$ by minimum validation mean daily operating cost plus $10{,}000$/MWh of unmet energy. Use the same penalized objective to select a reserve uplift $r$.

Scenario interventions preserve the forecast mean:
$$D_{\alpha}^{(s)}=\mu+\alpha(D^{(s)}-\overline D).$$

The reserve heuristic instead plans against $(1+r)\mu$ as one deterministic curve. It is not a new demand model or a representation of an ancillary-service market. Actual demand and realized redispatch are the same for every policy.

Choices are made independently for each forecaster and known fleet setting. CRPS scale does not depend on fleet size. No test candidate grid is searched.''')
    code(r'''choices=pd.read_csv(RESULTS/'selection_choices.csv')
print(choices.to_string(index=False))
print('\nFrozen economic criterion:',frozen['specification']['economic_selection'])''')
    pic('selected_uncertainty_scales.png')
    pic('validation_scale_tradeoff.png')
    md('''## 2. Evaluate only the frozen test policies

Compare mean-only, original uncertainty, CRPS-selected uncertainty, cost-selected uncertainty, and tuned reserve. Three fleet settings are reported as sensitivities; none is selected using test performance.

Operating cost excludes shortage penalties, which are included in the separately saved `total_objective`. Unmet and emergency energy are shown explicitly. The energy-served percentage below is weighted by demand energy.''')
    code(r'''summary=pd.read_csv(RESULTS/'test_policy_summary.csv')
base=summary[summary.capacity_scale==1].copy()
print(base[['model','policy','operating_cost','unmet_mwh','emergency_mwh','total_shortage_hours','energy_served_percent']].to_string(index=False))
print('\nPoint-forecast scores (common means across uncertainty variants):')
print(pd.read_csv(RESULTS/'test_forecast_metrics.csv').to_string(index=False))''')
    pic('test_cost_and_unmet_energy.png')
    pic('test_cost_reliability.png')
    md('''## 3. Do scenarios add value beyond a simple reserve?

Compare paired daily outcomes against the tuned reserve baseline. Negative differences favor the scenario policy; positive differences favor reserve. Show shortage outcomes as well as cost, and retain cases where a simpler reserve rule performs well.

Neither policy is retuned after these results. The winner on test is not used to replace the frozen validation choice.''')
    code(r'''paired=pd.read_csv(RESULTS/'test_paired_vs_reserve.csv')
selection=paired[(paired.capacity_scale==1)&(paired.policy.isin(['crps_selected_uncertainty','cost_selected_uncertainty']))]
print(selection.to_string(index=False))
print('\nSelected probability-distribution scores on test:')
distributions=pd.read_csv(RESULTS/'test_selected_distribution_scores.csv')
print(distributions[distributions.capacity_scale==1].groupby(['model','policy'])[['crps_mw','coverage_80','coverage_95','width_95_mw']].mean().to_string())''')
    pic('test_sensitivity_vs_reserve.png')
    md('''## Main held-out finding

At the base fleet size, economically selected scenarios and the tuned reserve rule both have zero observed unmet energy, and their operating costs differ by less than 0.25% for each model. The reserve rule recovers nearly all the improvement over mean-only scheduling here. That does not prove equivalence or rule out scenario benefits in other fleets.

CRPS-selected scales have better test CRPS for all three forecasters, but economically selected scales do not consistently win on test operating cost. Keep the mixed result instead of choosing new settings after seeing it.

GP has the best test RMSE among the three models but the highest mean-only schedule cost. The recent-history AR validation ranking also changes on test.

These findings support a careful empirical story about how forecast quality, uncertainty selection, safety margins, and generator constraints interact.
''')
    md('''## 4. Separate forecasting failures from physical capacity limits

The fleet may be unable to serve some test-hour demand even with all generators on. That component cannot be fixed by choosing a better uncertainty scale. Offline-capacity and ramp-limit contributions are reported separately.''')
    code(r'''hourly=pd.read_csv(RESULTS/'test_hourly_dispatch.csv')
base_hourly=hourly[hourly.capacity_scale==1]
columns=['fleet_capacity_shortage_mwh','offline_capacity_shortage_mwh','ramp_shortage_mwh','unmet_mwh']
print('Mean daily shortage attribution (MWh):')
print((base_hourly.groupby(['model','policy'])[columns].sum()/manifest['n_days']).to_string())''')
    md('''## 5. How to interpret this extension

The two questions are whether statistical and economic selection prefer the same uncertainty, and whether scenario scheduling offers benefits beyond a simple safety margin. Report the actual held-out comparisons, including ties and cases where reserve wins. A scale selected on validation is not automatically optimal on test.

This remains a small empirical extension, not a new forecasting or optimization algorithm. Its evidence is the controlled selection protocol, the stronger reserve baseline, and held-out cost and energy-service outcomes.

**Limits:** selection used only 14 already-explored validation days; one RNG schedule and 24 planning scenarios; hypothetical daily-reset single-bus fleet; illustrative prices; no network, renewable, or minimum up/down constraints; retrospective actuals and an assumed availability lag; GP empirical-Bayes hyperparameters; perfect-information scenario planning followed by causal actual replay.

**The test has now been used.** New model selection would need a fresh evaluation period for an untouched test assessment. Do not optimize further settings against this test and present them as independently selected.

AI assisted implementation, tests, experiment execution, and documentation. Review assumptions and write the submitted abstract in your own words.''')
    value=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version=platform_version())),nbformat=4,nbformat_minor=4)
    (ROOT/'04_uncertainty_selection_and_reserves.ipynb').write_text(json.dumps(value,indent=1))
    os.chdir(original_cwd)


def platform_version():
    import platform
    return platform.python_version()

if __name__=='__main__':report()
