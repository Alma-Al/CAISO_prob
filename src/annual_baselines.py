"""Availability-aware baselines and variable-length local delivery days."""
import numpy as np
import pandas as pd


def delivery_days(clean,config,split):
    zone=config['timezone'];target=clean.loc[clean['split']==split]
    for date in sorted(set(target.index.tz_convert(zone).date)):
        midnight=pd.Timestamp(date).tz_localize(zone)
        times=pd.date_range(midnight,midnight+pd.DateOffset(days=1),freq='h',inclusive='left').tz_convert('UTC')
        if not times.isin(target.index).all():raise ValueError('Incomplete delivery day: '+str(date))
        origin=((midnight.tz_localize(None)-pd.DateOffset(days=1))+pd.Timedelta(hours=config['forecast_origin_hour'])).tz_localize(zone)
        yield str(date),times,origin.tz_convert('UTC')


def baseline_vectors(clean,config,times,origin):
    cutoff=pd.Timestamp(origin).tz_convert('UTC')-pd.Timedelta(hours=config['publication_lag_hours'])
    available=clean.loc[clean.index+pd.Timedelta(hours=1)<=cutoff,'demand_mw']
    # Last 360 completed, available hourly intervals: precisely 15 elapsed days.
    recent=available.iloc[-360:]
    if len(recent)!=360 or not (recent.index.to_series().diff().dropna()==pd.Timedelta(hours=1)).all():
        raise ValueError('Need 360 contiguous available hours for rolling baseline')
    zone=config['timezone'];hours=recent.index.tz_convert(zone).hour
    hourly=recent.groupby(hours).mean()
    target_hours=pd.DatetimeIndex(times).tz_convert(zone).hour
    rolling=hourly.loc[target_hours].to_numpy()
    # Local-calendar weekly lag when unambiguous; elapsed 168h only for DST mismatches.
    local=pd.DatetimeIndex(times).tz_convert(zone).tz_localize(None)-pd.DateOffset(weeks=1)
    lag=local.tz_localize(zone,ambiguous='NaT',nonexistent='NaT').tz_convert('UTC')
    fallback=lag.isna();lag=pd.DatetimeIndex([t-pd.Timedelta(hours=168) if bad else l for t,l,bad in zip(times,lag,fallback)])
    if not lag.isin(available.index).all():raise ValueError('Unavailable weekly baseline lag')
    return dict(rolling_15d_hourly=rolling,rolling_15d_flat=np.repeat(recent.mean(),len(times)),
                seasonal_naive=available.loc[lag].to_numpy()),dict(
                    information_cutoff=str(cutoff),window_first_start=str(recent.index[0]),
                    window_last_end=str(recent.index[-1]+pd.Timedelta(hours=1)),window_hours=360,
                    hourly_counts={str(k):int(v) for k,v in recent.groupby(hours).size().items()},
                    weekly_dst_fallback_hours=int(fallback.sum()))
