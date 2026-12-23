import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from annual_baselines import baseline_vectors,delivery_days
from run_annual import month_config,slice_month,snapshot,restore
from bayesian_ar import fit_bayesian_ar,sample_delivery_day,training_cutoff
from gaussian_process import FittedGP,predict_gp_day
from scenario_scheduler import centered_scenarios,commit_scenarios
from dispatch_optimizer import make_fleet,redispatch_day
from policy_selection import choose_candidate
ZONE='America/Los_Angeles'
def times_for(date):
 t=pd.Timestamp(date,tz=ZONE);return pd.date_range(t,t+pd.DateOffset(days=1),freq='h',inclusive='left').tz_convert('UTC')
class AnnualTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  times=pd.date_range('2024-06-01','2026-01-01',tz=ZONE,freq='h',inclusive='left').tz_convert('UTC')
  h=times.tz_convert(ZONE).hour.to_numpy();days=np.arange(len(times))/24
  cls.d=pd.DataFrame({'demand_mw':24000+3000*np.sin(2*np.pi*h/24)+500*np.cos(2*np.pi*days/7)},index=times);cls.d['split']='test'
  cls.c=dict(start='2024-06-01',validation_start='2024-12-18',test_start='2025-01-01',end='2026-01-01',timezone=ZONE,forecast_origin_hour=9,publication_lag_hours=2)
 def test_rolling_hourly_and_flat_match_manual_means(self):
  origin=pd.Timestamp('2025-07-01 09:00',tz=ZONE);times=times_for('2025-07-02');v,diag=baseline_vectors(self.d,self.c,times,origin)
  recent=self.d.loc[self.d.index+pd.Timedelta(hours=1)<=origin-pd.Timedelta(hours=2),'demand_mw'].iloc[-360:]
  expected=recent.groupby(recent.index.tz_convert(ZONE).hour).mean().loc[times.tz_convert(ZONE).hour].to_numpy()
  np.testing.assert_allclose(v['rolling_15d_hourly'],expected);np.testing.assert_allclose(v['rolling_15d_flat'],recent.mean())
  self.assertEqual(diag['window_hours'],360);self.assertEqual(set(diag['hourly_counts'].values()),{15})
 def test_unavailable_actuals_cannot_change_baselines(self):
  origin=pd.Timestamp('2025-07-01 09:00',tz=ZONE);times=times_for('2025-07-02');a,_=baseline_vectors(self.d,self.c,times,origin)
  changed=self.d.copy();changed.loc[changed.index+pd.Timedelta(hours=1)>origin-pd.Timedelta(hours=2),'demand_mw']+=99999
  b,_=baseline_vectors(changed,self.c,times,origin)
  for name in a:np.testing.assert_array_equal(a[name],b[name])
 def test_nine_am_cutoff_last_interval_is_six_to_seven(self):
  _,diag=baseline_vectors(self.d,self.c,times_for('2025-07-02'),pd.Timestamp('2025-07-01 09:00',tz=ZONE))
  self.assertEqual(pd.Timestamp(diag['window_last_end']).tz_convert(ZONE),pd.Timestamp('2025-07-01 07:00',tz=ZONE))
 def test_full_year_retains_dst_and_8760_hours(self):
  d=self.d.loc[self.d.index>=pd.Timestamp('2025-01-01',tz=ZONE)].copy();days=list(delivery_days(d,self.c,'test'))
  self.assertEqual(len(days),365);self.assertEqual(sum(len(t) for _,t,_ in days),8760)
  self.assertTrue(all(origin.tz_convert(ZONE).hour==9 for _,_,origin in days))
  lengths={date:len(t) for date,t,_ in days};self.assertEqual(lengths['2025-03-09'],23);self.assertEqual(lengths['2025-11-02'],25)
 def test_weekly_dst_fallback_is_explicit(self):
  for date in ['2025-03-16','2025-11-09']:
   t=times_for(date);origin=t[0].tz_convert(ZONE)-pd.DateOffset(days=1)+pd.Timedelta(hours=9)
   v,diag=baseline_vectors(self.d,self.c,t,origin);self.assertGreater(diag['weekly_dst_fallback_hours'],0);self.assertTrue(np.isfinite(v['seasonal_naive']).all())
 def test_monthly_splits_and_training_cutoff(self):
  c=month_config('2025-04-01',self.c,dict(validation_days=14,training_months=6));d=slice_month(self.d,c)
  self.assertEqual(c['validation_start'],'2025-03-17');self.assertEqual(c['start'],'2024-09-17')
  self.assertTrue((d[d.split=='validation'].index<pd.Timestamp('2025-04-01',tz=ZONE)).all())
  self.assertEqual(len(set(d.loc[d.split=='validation'].index.tz_convert(ZONE).date)),14)
  self.assertTrue((d.loc[d.split=='validation'].index+pd.Timedelta(hours=3)<=pd.Timestamp('2025-03-31 09:00',tz=ZONE)).all())
  self.assertEqual(training_cutoff(c).tz_convert(ZONE),pd.Timestamp('2025-03-16 07:00',tz=ZONE))
 def test_training_cutoff_on_dst_origin_days(self):
  for validation_start,origin_date in [('2025-03-10','2025-03-09'),('2025-11-03','2025-11-02')]:
   c=dict(self.c,validation_start=validation_start)
   self.assertEqual(training_cutoff(c).tz_convert(ZONE),pd.Timestamp(origin_date+' 07:00',tz=ZONE))
 def test_ar_variable_length_days_and_serialization(self):
  for date in ['2025-03-09','2025-11-02']:
   c=month_config(date[:7]+'-01',self.c,dict(validation_days=14,training_months=6));d=slice_month(self.d,c);p=fit_bayesian_ar(d,c)
   t=times_for(date);origin=t[0].tz_convert(ZONE)-pd.DateOffset(days=1)+pd.Timedelta(hours=9)
   samples,diag=sample_delivery_day(d,c,p,t,origin,n_draws=20,seed=1);self.assertEqual(samples.shape,(20,len(t)))
   restored=restore(snapshot({'bayesian_ar':p}))['bayesian_ar'];other,_=sample_delivery_day(d,c,restored,t,origin,n_draws=20,seed=1)
   np.testing.assert_array_equal(samples,other)
   changed=d.copy();changed.loc[changed.index+pd.Timedelta(hours=1)>origin-pd.Timedelta(hours=2),'demand_mw']+=99999
   future_changed,_=sample_delivery_day(changed,c,p,t,origin,n_draws=20,seed=1)
   np.testing.assert_array_equal(samples,future_changed)
 def test_gp_variable_length_days_and_no_future_leak(self):
  for date in ['2025-03-09','2025-11-02']:
   t=times_for(date);origin=t[0].tz_convert(ZONE)-pd.DateOffset(days=1)+pd.Timedelta(hours=9)
   p=FittedGP(np.log([1.,.8,.7,.7,.8,48.,.2]),24000.,3000.,self.d.index[0],168,'2024-12-01 00:00:00+00:00',[],0.,str(self.d.index[0]))
   mean,cov,samples,_=predict_gp_day(self.d,self.c,p,t,origin,n_draws=20,seed=1);self.assertEqual(samples.shape,(20,len(t)))
   changed=self.d.copy();changed.loc[changed.index+pd.Timedelta(hours=1)>origin-pd.Timedelta(hours=2),'demand_mw']+=99999
   m,c,s,_=predict_gp_day(changed,self.c,p,t,origin,n_draws=20,seed=1);np.testing.assert_array_equal(mean,m);np.testing.assert_array_equal(samples,s)
 def test_scenario_mean_and_energy_balance_on_dst_days(self):
  rng=np.random.default_rng(12)
  for n in [23,25]:
   mean=np.repeat(85.,n);paths=mean+rng.normal(size=(24,n))*4;s=centered_scenarios(paths,mean,1.5,24);np.testing.assert_allclose(s.mean(axis=0),mean)
   f=make_fleet(100);on,_=commit_scenarios(s,f,8);r=redispatch_day(np.repeat(110.,n),on,f,8)
   np.testing.assert_allclose(r.generation_mw+r.emergency_mwh+r.unmet_mwh-r.spill_mwh,r.demand_mw,atol=1e-7)
 def test_selector_rejects_eval_and_uses_tie_rule(self):
  d=pd.DataFrame(dict(split=['validation']*3,alpha=[.5,1.,1.5],cost=[12.,10.5,10.]))
  self.assertEqual(choose_candidate(d,'cost','alpha',1.)['value'],1.);d.loc[0,'split']='evaluation'
  with self.assertRaises(ValueError):choose_candidate(d,'cost','alpha')
if __name__=='__main__':unittest.main()

class MeritEquivalenceTests(unittest.TestCase):
 def test_merit_dispatch_matches_reference_lp_randomized(self):
  from scipy.optimize import linprog
  from dispatch_optimizer import merit_dispatch
  rng=np.random.default_rng(42)
  for trial in range(150):
   upper=rng.uniform(0,100,3);lower=upper*rng.uniform(0,1,3);cost=rng.uniform(5,200,3)
   demand=rng.uniform(0,400);emergency=rng.uniform(0,40)
   p,e,s,spill=merit_dispatch(demand,lower,upper,cost,emergency)
   reference=linprog(np.r_[cost,1000.,10000.,0.],A_eq=[np.r_[np.ones(3),1,1,-1]],b_eq=[demand],bounds=list(zip(lower,upper))+[(0,emergency),(0,None),(0,None)],method='highs')
   self.assertTrue(reference.success)
   self.assertAlmostEqual(float(p@cost+e*1000+s*10000),float(reference.fun),places=6)
   self.assertAlmostEqual(float(p.sum()+e+s-spill),demand,places=7)
