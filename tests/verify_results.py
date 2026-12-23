from pathlib import Path
import json,sys
import pandas as pd
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'src'))
import run_annual as a
p=r/'data/processed/annual';protocol=json.loads((p/'protocol.json').read_text())
assert protocol['fingerprints']==a.fingerprints()
for folder in sorted((p/'months').iterdir()):
 complete=json.loads((folder/'complete.json').read_text());frozen=json.loads((folder/'frozen_selection.json').read_text());c=frozen['config'];zone=c['timezone']
 assert frozen['protocol_sha256']==a.digest(p/'protocol.json')
 assert frozen['models_sha256']==a.digest(folder/'model_fits.json')
 assert frozen['choices_sha256']==a.digest(folder/'selection_choices.csv')
 first_origin=pd.Timestamp(c['test_start'],tz=zone)-pd.DateOffset(days=1)+pd.Timedelta(hours=9)
 val_end=pd.Timestamp(c['validation_end_exclusive'],tz=zone)
 assert val_end+pd.Timedelta(hours=2)<=first_origin
 diagnostics=json.loads((folder/'validation_forecast_diagnostics.json').read_text());assert len(set(x['delivery_date'] for x in diagnostics))==14
 fits=json.loads((folder/'model_fits.json').read_text());first_val=pd.Timestamp(c['validation_start'],tz=zone)-pd.DateOffset(days=1)+pd.Timedelta(hours=7)
 for name,fit in fits.items():
  end=fit['hyperparameter_fit_last_end'] if name=='gaussian_process' else fit['training_last_interval_end']
  assert pd.Timestamp(end)<=first_val
 diagnostics=json.loads((folder/'evaluation_forecast_diagnostics.json').read_text())
 for diag in diagnostics:
  cutoff=pd.Timestamp(diag['forecast_origin'])-pd.Timedelta(hours=2)
  assert pd.Timestamp(diag['information_cutoff'])==cutoff
  if diag['model']=='baselines':assert pd.Timestamp(diag['window_last_end'])<=cutoff
  else:assert pd.Timestamp(diag['last_observed_interval_start'])+pd.Timedelta(hours=1)<=cutoff
  if 'simulated_bridge_hours' in diag:assert diag['simulated_bridge_hours']==17
 hourly=pd.read_csv(folder/'evaluation_hourly_dispatch.csv.gz')
 import numpy as np
 np.testing.assert_allclose(hourly.generation_mw+hourly.emergency_mwh+hourly.unmet_mwh-hourly.spill_mwh,hourly.demand_mw,atol=1e-6,rtol=1e-12)
 np.testing.assert_allclose(hourly.operating_cost,hourly.fuel_cost+hourly.startup_cost+hourly.no_load_cost+hourly.emergency_cost,atol=1e-5)
 assert not hourly.duplicated(['model','policy','capacity_scale','timestamp']).any()
 predictions=pd.read_csv(folder/'evaluation_predictions.csv');origin=pd.to_datetime(predictions.forecast_origin,utc=True).dt.tz_convert(zone)
 assert (origin.dt.hour==9).all()
 for date,o in zip(predictions.delivery_date,origin):assert (o+pd.DateOffset(days=1)).date()==pd.Timestamp(date).date()
 for file in ['validation_solver_diagnostics.csv','evaluation_solver_diagnostics.csv']:
  solvers=pd.read_csv(folder/file);assert solvers.mip_gap.max()<=1.0001e-5
 assert complete['evaluation_days']==pd.Period(folder.name).days_in_month
summary=pd.read_csv(p/'annual_policy_summary.csv');assert len(summary)==54
assert (summary.n_days==365).all() and (summary.n_hours==8760).all()
daily=pd.read_csv(p/'annual_daily_metrics.csv');assert len(daily)==19710
pred=pd.read_csv(p/'annual_predictions.csv');assert len(pred)==52560
for date,count in [('2025-03-09',23),('2025-11-02',25)]:assert (daily[daily.delivery_date==date].n_hours==count).all()
assert len(pd.read_csv(p/'monthly_selection_choices.csv'))==108
assert len(pd.read_csv(p/'monthly_policy_summary.csv'))==648
nb=json.loads((r/'05_full_year_rolling_evaluation.ipynb').read_text())
for cell in nb['cells']:
 if cell['cell_type']=='code':compile(''.join(cell['source']),'annual_notebook','exec')
print('Verified source/data/config protocol; 12 monthly fit/choice freezes; selection availability; 9am origins; solver gaps; all 365 days / 8760 hours including DST; 54 policy summaries; notebook compilation.')
