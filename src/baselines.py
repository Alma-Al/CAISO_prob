import numpy as np
import pandas as pd

def forecast_baselines(clean, config, split='validation'):
    """Issue at local 12:00 on the preceding day. Assume two-hour publication lag.
    Weekly lag uses local calendar time; ambiguous/nonexistent lag hours are excluded.
    Skip 23/25-hour delivery dates for this initial fixed-24-hour experiment.
    """
    zone = config['timezone']; train = clean.loc[clean.split == 'train', 'demand_mw']
    # Freeze the constant at the earliest validation forecast information cutoff.
    fit_cutoff = (pd.Timestamp(config['validation_start'], tz=zone) - pd.DateOffset(days=1) + pd.Timedelta(hours=12-config['publication_lag_hours'])).tz_convert('UTC')
    train = train.loc[train.index + pd.Timedelta(hours=1) <= fit_cutoff]
    if train.empty: raise ValueError('No training observations available before first forecast')
    records, exclusions = [], []
    target = clean.loc[clean.split == split]
    for date in sorted(set(target.index.tz_convert(zone).date)):
        midnight = pd.Timestamp(date).tz_localize(zone)
        times = pd.date_range(midnight, midnight + pd.DateOffset(days=1), freq='h', inclusive='left').tz_convert('UTC')
        if len(times) != 24 or not times.isin(target.index).all():
            exclusions.append(dict(date=str(date), reason='Non-24-hour or incomplete delivery day')); continue
        origin = (midnight - pd.DateOffset(days=1)) + pd.Timedelta(hours=12)
        cutoff = origin.tz_convert('UTC') - pd.Timedelta(hours=config['publication_lag_hours'])
        assert train.index.max() + pd.Timedelta(hours=1) <= cutoff
        lag_times = (times.tz_convert(zone).tz_localize(None) - pd.DateOffset(weeks=1)).tz_localize(zone, ambiguous='NaT', nonexistent='NaT').tz_convert('UTC')
        if lag_times.isna().any() or not lag_times.isin(clean.index).all():
            exclusions.append(dict(date=str(date), reason='Unavailable or ambiguous weekly lag')); continue
        assert (lag_times + pd.Timedelta(hours=1) <= cutoff).all()
        predictions = {'historical_average': np.repeat(train.mean(),24), 'seasonal_naive':clean.loc[lag_times,'demand_mw'].to_numpy()}
        for model, pred in predictions.items():
            for t, y, p in zip(times, clean.loc[times,'demand_mw'],pred):
                records.append(dict(timestamp=t, forecast_origin=origin.tz_convert('UTC'), delivery_date=str(date), model=model, actual_mw=y, predicted_mw=p, split=split))
    if not records: raise ValueError('No eligible forecast days')
    return pd.DataFrame(records), exclusions

def metrics(predictions):
    rows=[]
    for (split, model), d in predictions.groupby(['split','model']):
        error=d.predicted_mw-d.actual_mw
        rows.append(dict(split=split,model=model,n_hours=len(d),mae_mw=error.abs().mean(),rmse_mw=np.sqrt((error**2).mean()),bias_mw=error.mean()))
    return pd.DataFrame(rows)
