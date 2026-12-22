import json,sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from gaussian_process import kernel,marginal_objective,gp_conditional,fit_gp,predict_gp_day,gaussian_crps

class GaussianProcessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parameters=np.log([1.,.7,.5,.8,.6,48.,.2])
        cls.config=json.loads((ROOT/'config.json').read_text())
        d=pd.read_csv(ROOT/'data/processed/demand_hourly.csv');d['timestamp']=pd.to_datetime(d.timestamp,utc=True);cls.clean=d.set_index('timestamp')
        # Small exact fit is sufficient for invariants; production uses 672 hours.
        cls.fitted=fit_gp(cls.clean,cls.config,window_hours=168)
        cls.origin=pd.Timestamp('2025-06-30 12:00',tz=cls.config['timezone']).tz_convert('UTC')
        cls.times=pd.date_range('2025-07-01',periods=24,freq='h',tz=cls.config['timezone']).tz_convert('UTC')

    def test_marginal_likelihood_gradient_matches_finite_differences(self):
        x=np.arange(0.,72.,3.);y=np.sin(x/24*2*np.pi)+.2*np.cos(x/11)
        _,gradient=marginal_objective(self.parameters,x,y)
        steps=np.eye(len(self.parameters))*1e-5
        finite=np.array([(marginal_objective(self.parameters+h,x,y)[0]-marginal_objective(self.parameters-h,x,y)[0])/(2e-5) for h in steps])
        np.testing.assert_allclose(gradient,finite,rtol=3e-5,atol=2e-6)

    def test_conditional_matches_direct_joint_gaussian_and_adds_noise(self):
        x=np.array([0.,12.,24.,36.]);y=np.array([.2,-.4,.3,-.1]);target=np.array([48.,60.])
        mean,covariance=gp_conditional(x,y,target,self.parameters,False)
        K=kernel(x,x,self.parameters)+np.eye(len(x))*(.2**2+1e-8);cross=kernel(x,target,self.parameters)
        np.testing.assert_allclose(mean,cross.T@np.linalg.solve(K,y),atol=1e-10)
        np.testing.assert_allclose(covariance,kernel(target,target,self.parameters)-cross.T@np.linalg.solve(K,cross),atol=1e-10)
        _,noisy=gp_conditional(x,y,target,self.parameters,True)
        np.testing.assert_allclose(noisy-covariance,np.eye(len(target))*.2**2,atol=1e-12)

    def test_kernel_is_positive_semidefinite(self):
        x=np.sort(np.random.default_rng(42).uniform(0,1000,80));K=kernel(x,x,self.parameters)
        np.testing.assert_allclose(K,K.T,atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(K).min(),-1e-10)

    def test_future_actuals_do_not_change_gp_fit_or_forecasts(self):
        cutoff=self.origin-pd.Timedelta(hours=2);altered=self.clean.copy();altered.loc[altered.index>=cutoff,'demand_mw']+=100000
        fit=fit_gp(altered,self.config,window_hours=168)
        np.testing.assert_array_equal(fit.log_parameters,self.fitted.log_parameters)
        a,cov,paths,diag=predict_gp_day(self.clean,self.config,self.fitted,self.times,self.origin,32,19)
        b,cov_b,paths_b,_=predict_gp_day(altered,self.config,fit,self.times,self.origin,32,19)
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(cov,cov_b);np.testing.assert_array_equal(paths,paths_b)
        self.assertLessEqual(pd.Timestamp(diag['last_observed_interval_start'])+pd.Timedelta(hours=1),cutoff)

    def test_joint_samples_reproduce_offdiagonal_predictive_covariance(self):
        mean,cov,paths,_=predict_gp_day(self.clean,self.config,self.fitted,self.times,self.origin,40000,29)
        se=np.sqrt(np.diag(cov)/len(paths));self.assertTrue((np.abs(paths.mean(axis=0)-mean)<5*se).all())
        empirical=np.cov(paths,rowvar=False,bias=True)
        np.testing.assert_allclose(np.diag(empirical)/np.diag(cov),np.ones(24),rtol=.04)
        # Adjacent-hour covariance must be preserved, not independently sampled away.
        self.assertGreater(cov[0,1],0)
        self.assertAlmostEqual(empirical[0,1]/cov[0,1],1.,delta=.06)

    def test_observation_crps_known_value(self):
        result=gaussian_crps(np.array([0.]),np.array([1.]),np.array([0.]))
        np.testing.assert_allclose(result,[(np.sqrt(2)-1)/np.sqrt(np.pi)],atol=1e-12)

if __name__=='__main__':unittest.main()
