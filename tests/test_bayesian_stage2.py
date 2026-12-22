import json,sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bayesian_ar import fit_bayesian_ar,sample_delivery_day,empirical_crps
from dispatch_optimizer import make_fleet,redispatch_day
from scenario_scheduler import centered_scenarios,commit_scenarios

class BayesianStage2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=json.loads((ROOT/'config.json').read_text())
        d=pd.read_csv(ROOT/'data/processed/demand_hourly.csv');d['timestamp']=pd.to_datetime(d.timestamp,utc=True)
        cls.clean=d.set_index('timestamp');cls.posterior=fit_bayesian_ar(cls.clean,cls.config)
        cls.origin=pd.Timestamp('2025-06-30 12:00',tz=cls.config['timezone']).tz_convert('UTC')
        cls.times=pd.date_range('2025-07-01',periods=24,freq='h',tz=cls.config['timezone']).tz_convert('UTC')

    def test_future_actuals_do_not_change_paths_or_posterior(self):
        altered=self.clean.copy();cutoff=self.origin-pd.Timedelta(hours=2)
        altered.loc[altered.index>=cutoff,'demand_mw']+=100000
        a,diag=sample_delivery_day(self.clean,self.config,self.posterior,self.times,self.origin,64,17)
        other=fit_bayesian_ar(altered,self.config)
        b,_=sample_delivery_day(altered,self.config,other,self.times,self.origin,64,17)
        np.testing.assert_array_equal(self.posterior.mean,other.mean);np.testing.assert_array_equal(a,b)
        self.assertEqual(diag['simulated_bridge_hours'],14);self.assertEqual(diag['simulated_total_hours'],38)

    def test_recursive_bridge_uses_simulated_lags(self):
        coefficients=np.zeros((8,len(self.posterior.mean)))
        coefficients[:,self.posterior.feature_names.index('lag_1')]=1.
        cutoff=self.origin-pd.Timedelta(hours=2)
        last=self.clean.loc[self.clean.index+pd.Timedelta(hours=1)<=cutoff,'demand_mw'].iloc[-1]
        with patch.object(self.posterior,'draw',return_value=(coefficients,np.zeros(8))):
            samples,_=sample_delivery_day(self.clean,self.config,self.posterior,self.times,self.origin,8,13)
        np.testing.assert_allclose(samples,last)

    def test_posterior_sampler_has_correct_marginal_moments(self):
        coefficients,sigma=self.posterior.draw(40000,np.random.default_rng(19))
        expected_variance=self.posterior.beta/(self.posterior.alpha-1)
        self.assertAlmostEqual(float(np.mean(sigma**2))/expected_variance,1.,delta=.01)
        theory=np.diag(self.posterior.covariance_factor)*expected_variance
        np.testing.assert_allclose(coefficients.var(axis=0)/theory,np.ones(len(theory)),rtol=.04)
        se=np.sqrt(theory/len(coefficients))
        self.assertTrue((np.abs(coefficients.mean(axis=0)-self.posterior.mean)<5*se).all())

    def test_crps_known_degenerate_and_two_point_cases(self):
        np.testing.assert_allclose(empirical_crps(np.array([[1.,2.],[1.,2.]]),np.array([3.,2.])),[2.,0.])
        np.testing.assert_allclose(empirical_crps(np.array([[0.],[2.]]),np.array([1.])),[.5])

    def test_uncertainty_scaling_holds_mean_fixed(self):
        rng=np.random.default_rng(1);samples=100+rng.normal(size=(100,24))*10;mean=np.repeat(105.,24)
        a=centered_scenarios(samples,mean,.5,24);b=centered_scenarios(samples,mean,1.5,24)
        np.testing.assert_allclose(a.mean(axis=0),mean,atol=1e-10)
        np.testing.assert_allclose(b.mean(axis=0),mean,atol=1e-10)
        np.testing.assert_allclose(b-mean,3*(a-mean),atol=1e-10)

    def test_identical_scenarios_reduce_to_deterministic_problem(self):
        fleet=make_fleet(100.);demand=np.array([65.,70.,90.,85.])
        a,ma=commit_scenarios(demand[None,:],fleet,8.)
        b,mb=commit_scenarios(np.tile(demand,(4,1)),fleet,8.)
        self.assertAlmostEqual(ma['planning_objective'],mb['planning_objective'],places=4)
        ra=redispatch_day(demand,a,fleet,8.);rb=redispatch_day(demand,b,fleet,8.)
        self.assertAlmostEqual(ra.total_objective.sum(),rb.total_objective.sum(),places=4)

    def test_causal_redispatch_and_shortage_decomposition(self):
        fleet=make_fleet(100.);on=np.tile([1,1,0],(24,1));actual=np.linspace(60,140,24)
        a=redispatch_day(actual,on,fleet,8.);altered=actual.copy();altered[12:]+=50
        b=redispatch_day(altered,on,fleet,8.)
        np.testing.assert_allclose(a.iloc[:12].to_numpy(),b.iloc[:12].to_numpy())
        np.testing.assert_allclose(a.unmet_mwh,a.fleet_capacity_shortage_mwh+a.offline_capacity_shortage_mwh+a.ramp_shortage_mwh,atol=1e-7)

if __name__=='__main__':unittest.main()
