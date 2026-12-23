"""Independent checks of every saved hourly evaluation dispatch."""
from pathlib import Path
import numpy as np
import pandas as pd
r=Path(__file__).resolve().parents[1];p=r/'data/processed/annual'
fleet=pd.read_csv(p/'generator_fleet.csv');checked=0
for folder in sorted((p/'months').iterdir()):
 if not (folder/'complete.json').exists():raise ValueError('Incomplete '+folder.name)
 h=pd.read_csv(folder/'evaluation_hourly_dispatch.csv.gz').sort_values(['model','policy','capacity_scale','delivery_date','hour_index'])
 keys=['model','policy','capacity_scale','delivery_date'];groups=h.groupby(keys,sort=False)
 fuel=np.zeros(len(h));startup=fuel.copy();no_load=fuel.copy();generation=fuel.copy()
 for f in fleet.itertuples(index=False):
  on=h[f.name+'_on'].to_numpy();power=h[f.name+'_mw'].to_numpy();scale=h.capacity_scale.to_numpy()
  assert np.isin(on,[0,1]).all();assert (power>=-1e-6).all()
  assert (power<=on*f.capacity_mw*scale+1e-6).all()
  prev_on=groups[f.name+'_on'].shift().fillna(0).to_numpy();prev_power=groups[f.name+'_mw'].shift().fillna(0).to_numpy()
  continuing=(on==1)&(prev_on==1)
  assert (np.abs(power[continuing]-prev_power[continuing])<=f.ramp_mw*scale[continuing]+1e-6).all()
  fuel+=power*f.variable_cost;startup+=np.maximum(on-prev_on,0)*f.startup_cost;no_load+=on*f.no_load_cost;generation+=power
 for name,value in [('fuel_cost',fuel),('startup_cost',startup),('no_load_cost',no_load),('generation_mw',generation)]:np.testing.assert_allclose(h[name],value,atol=1e-5,rtol=1e-12)
 for name in ['emergency_mwh','unmet_mwh','spill_mwh']:assert (h[name]>=-1e-6).all()
 assert (h.emergency_mwh<=3820.72+1e-6).all()
 np.testing.assert_allclose(h.emergency_cost,h.emergency_mwh*1000,atol=1e-5)
 np.testing.assert_allclose(h.shortage_penalty,h.unmet_mwh*10000,atol=1e-5)
 np.testing.assert_allclose(h.total_objective,h.operating_cost+h.shortage_penalty,atol=1e-5)
 checked+=len(h)
assert checked==473040
print(f'Verified all {checked:,} hourly dispatch rows: binary commitments, per-unit capacities, continuing-unit ramps, daily startup reset, nonnegative service quantities, emergency capacity, and cost coefficients.')
