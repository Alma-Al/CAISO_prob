"""Conjugate Bayesian AR regression with exact Normal–inverse-gamma inference.

Posterior coefficients are frozen before validation. At each origin only the
observed lag state is updated. Unknown bridge hours and delivery hours are
simulated recursively, with one coefficient/noise draw held fixed per path.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import invgamma, t as student_t

LAGS = (1, 24, 168)  # elapsed hours; calendar regressors use local Pacific time


def training_cutoff(config):
    first = pd.Timestamp(config['validation_start'], tz=config['timezone'])
    origin=(first.tz_localize(None)-pd.DateOffset(days=1)+pd.Timedelta(hours=config['forecast_origin_hour'])).tz_localize(config['timezone'])
    return origin.tz_convert('UTC')-pd.Timedelta(hours=config['publication_lag_hours'])


def available_training(clean, config):
    cutoff = training_cutoff(config)
    mask = (clean['split'] == 'train') & (clean.index + pd.Timedelta(hours=1) <= cutoff)
    return clean.loc[mask, 'demand_mw'].copy()


def calendar_features(times, timezone):
    local = pd.DatetimeIndex(times).tz_convert(timezone)
    h = local.hour.to_numpy()
    cols = [np.ones(len(local))]
    names = ['intercept']
    for k in (1, 2, 3):
        cols.extend([np.sin(2*np.pi*k*h/24), np.cos(2*np.pi*k*h/24)])
        names.extend([f'hour_sin_{k}', f'hour_cos_{k}'])
    for day in range(1, 7):
        cols.append((local.dayofweek == day).astype(float))
        names.append(f'weekday_{day}')
    return np.column_stack(cols), names


@dataclass
class Posterior:
    mean: np.ndarray
    covariance_factor: np.ndarray  # V_n, not marginal coefficient covariance
    alpha: float
    beta: float
    center: float
    scale: float
    feature_names: list
    training_last_interval_end: str
    n_observations: int
    fitted_residuals: np.ndarray

    def draw(self, n, rng):
        variance = invgamma.rvs(self.alpha, scale=self.beta, size=n, random_state=rng)
        noise = rng.standard_normal((n, len(self.mean)))
        coefficients = self.mean + (noise @ np.linalg.cholesky(self.covariance_factor).T) * np.sqrt(variance[:, None])
        return coefficients, np.sqrt(variance)

    def coefficient_summary(self):
        se = np.sqrt(self.beta/self.alpha*np.diag(self.covariance_factor))
        quantile = student_t.ppf(.975, 2*self.alpha)
        return pd.DataFrame(dict(feature=self.feature_names, posterior_mean=self.mean,
                                 lower_95=self.mean-quantile*se, upper_95=self.mean+quantile*se))


def fit_bayesian_ar(clean, config):
    observed = available_training(clean, config)
    if len(observed) <= max(LAGS)+30:
        raise ValueError('Insufficient training history')
    if not (observed.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError('AR training data must be contiguous hourly observations')
    center, scale = float(observed.mean()), float(observed.std(ddof=0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Training demand must have positive finite variance')
    z = (observed.to_numpy()-center)/scale
    calendar, names = calendar_features(observed.index, config['timezone'])
    start = max(LAGS)
    X = np.column_stack([calendar[start:]] + [z[start-lag:len(z)-lag] for lag in LAGS])
    y = z[start:]
    names += [f'lag_{lag}' for lag in LAGS]
    # sigma^2 ~ InvGamma(a0=2,b0=.04); beta|sigma^2 ~ N(0,sigma^2 V0).
    # V0 diagonal: intercept=100; other coefficients=25. No stationarity truncation.
    prior_variance = np.repeat(25., X.shape[1]); prior_variance[0] = 100.
    prior_precision = np.diag(1/prior_variance)
    factor = cho_factor(X.T@X + prior_precision, lower=True)
    V = cho_solve(factor, np.eye(X.shape[1]))
    V = (V + V.T)/2
    mean = cho_solve(factor, X.T@y)
    alpha = 2. + len(y)/2
    # Positive expression avoids cancellation in y'y - m'Lambda m.
    residuals = y-X@mean
    beta = .04 + .5*(residuals@residuals + mean@prior_precision@mean)
    return Posterior(mean,V,float(alpha),float(beta),center,scale,names,
                     str(observed.index[-1]+pd.Timedelta(hours=1)),len(y),residuals)


def sample_delivery_day(clean, config, posterior, delivery_times, origin, n_draws=2000, seed=20261221):
    times = pd.DatetimeIndex(delivery_times)
    if len(times) not in (23,24,25) or not (times[1:]-times[:-1] == pd.Timedelta(hours=1)).all():
        raise ValueError('Delivery day must contain 23, 24, or 25 consecutive hours')
    cutoff = pd.Timestamp(origin).tz_convert('UTC')-pd.Timedelta(hours=config['publication_lag_hours'])
    if pd.Timestamp(posterior.training_last_interval_end) > cutoff:
        raise ValueError('Posterior includes observations unavailable at forecast origin')
    # Filter before reading values. Future actuals cannot enter lag initialization.
    available = clean.loc[clean.index+pd.Timedelta(hours=1) <= cutoff, 'demand_mw']
    if available.empty:
        raise ValueError('No observed history at forecast origin')
    future = pd.date_range(available.index[-1]+pd.Timedelta(hours=1), times[-1], freq='h')
    if len(future)==0 or times[0] < future[0]:
        raise ValueError('Targets must follow the information cutoff')
    observed_times = pd.date_range(future[0]-pd.Timedelta(hours=max(LAGS)), available.index[-1], freq='h')
    if not observed_times.isin(available.index).all():
        raise ValueError('Missing lag history')
    history = (available.loc[observed_times].to_numpy()-posterior.center)/posterior.scale
    rng = np.random.default_rng(seed)
    coefficients, sigma = posterior.draw(n_draws, rng)
    paths = np.empty((n_draws,len(history)+len(future)))
    paths[:,:len(history)] = history[None,:]
    calendar,_ = calendar_features(future,config['timezone'])
    n_calendar = calendar.shape[1]
    for j in range(len(future)):
        position = len(history)+j
        mu = coefficients[:,:n_calendar]@calendar[j]
        for k,lag in enumerate(LAGS):
            mu += coefficients[:,n_calendar+k]*paths[:,position-lag]
        paths[:,position] = mu + sigma*rng.standard_normal(n_draws)
    positions = future.get_indexer(times)
    if (positions<0).any():
        raise ValueError('Delivery timestamp absent from recursive forecast')
    samples = paths[:,len(history)+positions]*posterior.scale+posterior.center
    if not np.isfinite(samples).all() or (samples<=0).any():
        raise ValueError('Gaussian model generated invalid demand; inspect model, do not silently clip')
    return samples, dict(last_observed_interval_start=str(available.index[-1]),
                         information_cutoff=str(cutoff), simulated_bridge_hours=int(positions[0]),
                         simulated_total_hours=len(future), minimum_sample_mw=float(samples.min()))


def empirical_crps(samples, actual):
    """CRPS of an equally weighted empirical predictive distribution, hourwise."""
    n = samples.shape[0]
    ordered = np.sort(samples,axis=0)
    weights = (2*np.arange(1,n+1)-n-1)[:,None]
    return np.abs(samples-actual[None,:]).mean(axis=0)-(weights*ordered).sum(axis=0)/(n*n)


def forecast_bayesian_ar(clean, config, reference_predictions, n_draws=2000, seed=20261221):
    posterior = fit_bayesian_ar(clean,config)
    records=[]; scenario_days={}; diagnostics=[]
    reference = reference_predictions.loc[reference_predictions.model=='seasonal_naive']
    for number,(date,day) in enumerate(reference.groupby('delivery_date',sort=True)):
        day=day.sort_values('timestamp')
        times=pd.DatetimeIndex(day.timestamp)
        samples,diag=sample_delivery_day(clean,config,posterior,times,day.forecast_origin.iloc[0],n_draws,seed+number)
        q=np.quantile(samples,[.025,.1,.9,.975],axis=0)
        crps=empirical_crps(samples,day.actual_mw.to_numpy())
        for j,row in enumerate(day.itertuples()):
            records.append(dict(timestamp=row.timestamp,forecast_origin=row.forecast_origin,delivery_date=date,
                split=row.split,model='bayesian_ar',actual_mw=row.actual_mw,predicted_mw=samples[:,j].mean(),
                lower_95_mw=q[0,j],lower_80_mw=q[1,j],upper_80_mw=q[2,j],upper_95_mw=q[3,j],crps_mw=crps[j]))
        scenario_days[date]=samples
        diagnostics.append(dict(delivery_date=date,**diag))
    return posterior,pd.DataFrame(records),scenario_days,diagnostics


def uncertainty_metrics(predictions):
    rows=[]
    for split,d in predictions.groupby('split'):
        y=d.actual_mw
        rows.append(dict(split=split,model='bayesian_ar',n_hours=len(d),crps_mw=d.crps_mw.mean(),
            coverage_80=((y>=d.lower_80_mw)&(y<=d.upper_80_mw)).mean(),
            coverage_95=((y>=d.lower_95_mw)&(y<=d.upper_95_mw)).mean(),
            width_80_mw=(d.upper_80_mw-d.lower_80_mw).mean(),width_95_mw=(d.upper_95_mw-d.lower_95_mw).mean()))
    return pd.DataFrame(rows)
