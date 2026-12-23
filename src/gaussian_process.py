"""Fixed-structure GP: daily quasi-periodic + weekly periodic + Matern-3/2.

Hyperparameters maximize training-only marginal likelihood (empirical Bayes).
Conditional GP inference is exact, but kernel/hyperparameter uncertainty is not
integrated out. Condition on a rolling window of available actuals at each origin.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.optimize import minimize
from scipy.stats import norm
from bayesian_ar import available_training,training_cutoff

PARAMETERS=['daily_amplitude','daily_length','weekly_amplitude','weekly_length',
            'smooth_amplitude','smooth_length_hours','observation_noise_sd']
BOUNDS=np.log(np.array([[.03,4.],[.1,3.],[.03,4.],[.1,3.],[.03,4.],[6.,336.],[.02,1.]]))
JITTER=1e-8
DAILY_DECAY_HOURS=14*24.


def kernel(x,y,log_parameters,gradients=False):
    """Latent covariance; amplitudes are SDs in standardized demand units."""
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    ad,ld,aw,lw,am,lm,noise=np.exp(log_parameters)
    delta=x[:,None]-y[None,:];distance=np.abs(delta)
    daily_sine=np.sin(np.pi*delta/24.)**2
    weekly_sine=np.sin(np.pi*delta/168.)**2
    daily=ad**2*np.exp(-2*daily_sine/ld**2-.5*(delta/DAILY_DECAY_HOURS)**2)
    weekly=aw**2*np.exp(-2*weekly_sine/lw**2)
    r=np.sqrt(3)*distance/lm;exp_r=np.exp(-r)
    smooth=am**2*(1+r)*exp_r
    K=daily+weekly+smooth
    if not gradients:return K
    return K,[2*daily,4*daily_sine/ld**2*daily,2*weekly,4*weekly_sine/lw**2*weekly,
              2*smooth,am**2*r*r*exp_r,np.zeros_like(K)]


def marginal_objective(log_parameters,x,y):
    K,derivatives=kernel(x,x,log_parameters,gradients=True)
    noise_variance=np.exp(2*log_parameters[-1]);diagonal=np.diag_indices_from(K)
    K[diagonal]+=noise_variance+JITTER;derivatives[-1][diagonal]=2*noise_variance
    L=cho_factor(K,lower=True,check_finite=False)
    alpha=cho_solve(L,y,check_finite=False)
    nll=.5*y@alpha+np.log(np.diag(L[0])).sum()+len(y)/2*np.log(2*np.pi)
    weight=cho_solve(L,np.eye(len(y)),check_finite=False)-np.outer(alpha,alpha)
    gradient=np.array([.5*np.einsum('ij,ij->',weight,dK) for dK in derivatives])
    return float(nll),gradient


def relative_hours(times,anchor):
    return np.asarray((pd.DatetimeIndex(times)-anchor)/pd.Timedelta(hours=1),dtype=float)


def gp_conditional(x,y,target,log_parameters,include_observation_noise=True):
    K=kernel(x,x,log_parameters)
    K[np.diag_indices_from(K)]+=np.exp(2*log_parameters[-1])+JITTER
    cross=kernel(x,target,log_parameters)
    factor=cho_factor(K,lower=True,check_finite=False)
    mean=cross.T@cho_solve(factor,y,check_finite=False)
    projected=solve_triangular(factor[0],cross,lower=True,check_finite=False)
    covariance=kernel(target,target,log_parameters)-projected.T@projected
    covariance=(covariance+covariance.T)/2
    if include_observation_noise:covariance[np.diag_indices_from(covariance)]+=np.exp(2*log_parameters[-1])
    return mean,covariance


@dataclass
class FittedGP:
    log_parameters:np.ndarray
    center:float
    scale:float
    anchor:pd.Timestamp
    window_hours:int
    hyperparameter_fit_last_end:str
    fit_diagnostics:list
    training_nll:float
    fit_first_timestamp:str


def fit_gp(clean,config,window_hours=672,maxiter=100):
    if window_hours<168:raise ValueError('GP window must contain at least a week')
    observed=available_training(clean,config)
    if len(observed)<window_hours:raise ValueError('Insufficient available training data for GP window')
    center=float(observed.mean());scale=float(observed.std(ddof=0))
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid training standardization')
    observed=observed.iloc[-window_hours:]
    anchor=observed.index[0];x=relative_hours(observed.index,anchor);y=(observed.to_numpy()-center)/scale
    starts=[np.log([1.,.8,.7,.7,.8,48.,.2]),np.log([.7,1.3,1.,.4,1.,96.,.1]),np.log([1.5,.4,.3,1.2,.5,24.,.3])]
    results=[];diagnostics=[]
    for number,start in enumerate(starts):
        result=minimize(marginal_objective,start,args=(x,y),jac=True,method='L-BFGS-B',bounds=BOUNDS,
                        options=dict(maxiter=maxiter,ftol=1e-9,gtol=1e-5))
        diagnostics.append(dict(start=number,success=bool(result.success),message=str(result.message),
            negative_log_marginal_likelihood=float(result.fun),iterations=int(result.nit),
            gradient_inf_norm=float(np.max(np.abs(result.jac))),parameters=dict(zip(PARAMETERS,np.exp(result.x).tolist()))))
        if result.success and np.isfinite(result.fun):results.append(result)
    if not results:raise RuntimeError('No converged GP hyperparameter fit: '+str(diagnostics))
    best=min(results,key=lambda r:r.fun)
    return FittedGP(best.x,center,scale,anchor,window_hours,str(observed.index[-1]+pd.Timedelta(hours=1)),
                    diagnostics,float(best.fun),str(observed.index[0]))


def predict_gp_day(clean,config,fitted,times,origin,n_draws=2000,seed=20261222):
    times=pd.DatetimeIndex(times)
    if len(times) not in (23,24,25) or not (times[1:]-times[:-1]==pd.Timedelta(hours=1)).all():
        raise ValueError('Expected a complete 23-, 24-, or 25-hour delivery day')
    cutoff=pd.Timestamp(origin).tz_convert('UTC')-pd.Timedelta(hours=config['publication_lag_hours'])
    if pd.Timestamp(fitted.hyperparameter_fit_last_end)>cutoff:raise ValueError('Future data in GP hyperparameter fit')
    # Select by availability before reading demand values.
    available=clean.loc[clean.index+pd.Timedelta(hours=1)<=cutoff,'demand_mw'].iloc[-fitted.window_hours:]
    if len(available)!=fitted.window_hours:raise ValueError('Incomplete GP conditioning window')
    if not (available.index.to_series().diff().dropna()==pd.Timedelta(hours=1)).all():raise ValueError('Missing GP conditioning hours')
    if times[0]<cutoff:raise ValueError('Delivery targets precede information cutoff')
    x=relative_hours(available.index,fitted.anchor);target=relative_hours(times,fitted.anchor)
    z=(available.to_numpy()-fitted.center)/fitted.scale
    mean,covariance=gp_conditional(x,z,target,fitted.log_parameters,True)
    mean=mean*fitted.scale+fitted.center;covariance=covariance*fitted.scale**2
    # Observation-noise variance makes predictive covariance PD; jitter is numerical only.
    chol=np.linalg.cholesky(covariance+JITTER*fitted.scale**2*np.eye(len(times)))
    rng=np.random.default_rng(seed);samples=mean[None,:]+rng.standard_normal((n_draws,len(times)))@chol.T
    if not np.isfinite(samples).all() or (samples<=0).any():raise ValueError('Invalid GP demand samples; no silent clipping')
    return mean,covariance,samples,dict(information_cutoff=str(cutoff),first_conditioning_timestamp=str(available.index[0]),
        last_observed_interval_start=str(available.index[-1]),conditioning_hours=len(available),
        minimum_predictive_covariance_eigenvalue_mw2=float(np.linalg.eigvalsh(covariance).min()),
        minimum_sample_mw=float(samples.min()))


def gaussian_crps(mean,sd,actual):
    z=(actual-mean)/sd
    return sd*(z*(2*norm.cdf(z)-1)+2*norm.pdf(z)-1/np.sqrt(np.pi))


def forecast_gp(clean,config,reference_predictions,n_draws=2000,window_hours=672,seed=20261222):
    fitted=fit_gp(clean,config,window_hours)
    reference=reference_predictions[reference_predictions.model=='seasonal_naive']
    records=[];samples_by_day={};covariances={};diagnostics=[]
    for number,(date,day) in enumerate(reference.groupby('delivery_date',sort=True)):
        day=day.sort_values('timestamp');times=pd.DatetimeIndex(day.timestamp)
        mean,covariance,samples,diag=predict_gp_day(clean,config,fitted,times,day.forecast_origin.iloc[0],n_draws,seed+number)
        sd=np.sqrt(np.diag(covariance));actual=day.actual_mw.to_numpy();crps=gaussian_crps(mean,sd,actual)
        for j,row in enumerate(day.itertuples()):
            records.append(dict(timestamp=row.timestamp,forecast_origin=row.forecast_origin,delivery_date=date,
                split=row.split,model='gaussian_process',actual_mw=row.actual_mw,predicted_mw=mean[j],
                lower_95_mw=mean[j]+norm.ppf(.025)*sd[j],upper_95_mw=mean[j]+norm.ppf(.975)*sd[j],
                lower_80_mw=mean[j]+norm.ppf(.1)*sd[j],upper_80_mw=mean[j]+norm.ppf(.9)*sd[j],crps_mw=crps[j]))
        samples_by_day[date]=samples;covariances[date]=covariance;diagnostics.append(dict(delivery_date=date,**diag))
    return fitted,pd.DataFrame(records),samples_by_day,covariances,diagnostics
