"""Check every exported report-table value against its scientific source."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'src'))
from annual_report import NAMES,POLICY_NAMES
p=r/'data/processed/annual';t=r/'tables'
f=pd.read_csv(p/'annual_forecast_metrics.csv').set_index('model')
s=pd.read_csv(p/'annual_policy_summary.csv');u=pd.read_csv(p/'annual_distribution_scores.csv')
inverse={v:k for k,v in NAMES.items()};pinverse={v:k for k,v in POLICY_NAMES.items()}
a=pd.read_csv(t/'01_forecasts_and_mean_scheduling.csv');assert len(a)==6
for _,row in a.iterrows():
 model=inverse[row['Model']];source=s[(s.model==model)&(s.capacity_scale==1)&(s.policy=='mean_only')].iloc[0]
 for col,key in [('RMSE (MW)','rmse_mw'),('MAE (MW)','mae_mw')]:np.testing.assert_allclose(row[col],f.loc[model,key],rtol=1e-13)
 for col,key,scale in [('Operating cost ($million/day)','operating_cost',1e6),('Emergency energy (MWh/day)','emergency_mwh',1),('Unmet energy (MWh/day)','unmet_mwh',1)]:np.testing.assert_allclose(row[col],source[key]/scale,rtol=1e-13)
a=pd.read_csv(t/'02_predictive_uncertainty.csv');assert len(a)==9
for _,row in a.iterrows():
 model=inverse[row['Model']];policy=pinverse['Scenarios: '+row['Uncertainty']]
 group=u[(u.model==model)&(u.policy==policy)&(u.capacity_scale==1)]
 for col,key,scale in [('CRPS (MW)','crps_mw',1),('80% coverage (%)','coverage_80',100),('95% coverage (%)','coverage_95',100),('95% interval width (MW)','width_95_mw',1)]:np.testing.assert_allclose(row[col],np.average(group[key],weights=group.n_hours)*scale,rtol=1e-13)
a=pd.read_csv(t/'03_scheduling_policies.csv');assert len(a)==15
for _,row in a.iterrows():
 source=s[(s.model==inverse[row['Model']])&(s.policy==pinverse[row['Scheduling policy']])&(s.capacity_scale==1)].iloc[0]
 for col,key,scale in [('Operating cost ($million/day)','operating_cost',1e6),('Emergency energy (MWh/day)','emergency_mwh',1),('Unmet energy (MWh/day)','unmet_mwh',1)]:np.testing.assert_allclose(row[col],source[key]/scale,rtol=1e-13)
a=pd.read_csv(t/'04_scenarios_vs_reserve_by_fleet.csv');assert len(a)==9
for _,row in a.iterrows():
 source=s[(s.model==inverse[row['Model']])&(s.capacity_scale==row['Capacity and ramp multiplier'])].set_index('policy');x=source.loc['cost_selected_uncertainty'];y=source.loc['tuned_reserve']
 for col,key in [('Scenario minus reserve cost ($/day)','operating_cost'),('Scenario minus reserve emergency (MWh/day)','emergency_mwh'),('Scenario minus reserve unmet (MWh/day)','unmet_mwh')]:np.testing.assert_allclose(row[col],x[key]-y[key],rtol=1e-12,atol=1e-8)
 np.testing.assert_allclose(row['Scenario minus reserve cost (%)'],100*(x.operating_cost/y.operating_cost-1),rtol=1e-12)
nb=json.loads((r/'05_full_year_rolling_evaluation.ipynb').read_text())
assert sum('image/png' in out.get('data',{}) for c in nb['cells'] for out in c.get('outputs',[]))==5
for c in nb['cells']:
 if c['cell_type']=='code':compile(''.join(c['source']),'notebook','exec')
for name in ['monthly_selected_scales.png','rolling_average_example.png']:assert not (r/'figures/annual'/name).exists()
print('Verified all values in four report tables against full-precision scientific results; 6 forecasts, 9 uncertainty rows, 15 scheduling rows, 9 fleet comparisons, and five embedded notebook figures. Scientific-source/data/config fingerprints are checked separately by verify_results.py.')
