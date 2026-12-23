import pandas as pd

def clean_caiso_demand(raw, config):
    selected = raw.loc[(raw.TAC_AREA_NAME == config['area']) & (raw.MARKET_RUN_ID == 'ACTUAL') & (raw.XML_DATA_ITEM == 'SYS_FCST_ACT_MW')].copy()
    if selected.empty: raise ValueError('No matching CAISO system actual demand rows')
    selected['timestamp'] = pd.to_datetime(selected.INTERVALSTARTTIME_GMT, utc=True)
    selected['interval_end'] = pd.to_datetime(selected.INTERVALENDTIME_GMT, utc=True)
    selected['demand_mw'] = pd.to_numeric(selected.MW, errors='raise')
    start, end = [pd.Timestamp(config[k], tz=config['timezone']).tz_convert('UTC') for k in ['start','end']]
    selected = selected.loc[(selected.timestamp >= start) & (selected.timestamp < end)]
    if selected.groupby('timestamp').demand_mw.nunique().gt(1).any(): raise ValueError('Conflicting duplicate demand values')
    duplicates = int(selected.duplicated('timestamp').sum())
    clean = selected.drop_duplicates('timestamp').sort_values('timestamp').set_index('timestamp')[['demand_mw','interval_end']]
    expected = pd.date_range(start, end, freq='h', inclusive='left')
    missing = expected.difference(clean.index)
    if len(missing): raise ValueError(f'Missing {len(missing)} hours; first: {missing[:5]}. No interpolation performed.')
    if not clean.index.equals(expected): raise ValueError('Unexpected or non-hourly timestamps')
    if not ((clean.interval_end-clean.index) == pd.Timedelta(hours=1)).all(): raise ValueError('Intervals must be hourly')
    if not clean.demand_mw.gt(0).all(): raise ValueError('Nonpositive or missing demand')
    local = clean.index.tz_convert(config['timezone'])
    clean['local_timestamp'] = local.astype(str)
    clean['hour'] = local.hour; clean['weekday'] = local.dayofweek
    clean['split'] = 'train'
    for key, label in [('validation_start','validation'),('test_start','test')]:
        clean.loc[clean.index >= pd.Timestamp(config[key], tz=config['timezone']).tz_convert('UTC'),'split'] = label
    if 'validation_end_exclusive' in config:
        end_val=pd.Timestamp(config['validation_end_exclusive'],tz=config['timezone']).tz_convert('UTC')
        clean.loc[(clean.index>=end_val)&(clean['split']=='validation'),'split']='conditioning_only'
    audit = dict(rows=len(clean), missing_hours=0, identical_duplicates_removed=duplicates, area=config['area'],
                 split_counts=clean['split'].value_counts().to_dict(), start_utc=str(clean.index[0]), end_exclusive_utc=str(end))
    return clean, audit
