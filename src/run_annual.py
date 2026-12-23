"""Monthly rolling validation and full-calendar-year scheduling evaluation.

python src/run_annual.py [--workers 4]
No alternative grid is inspected on evaluation outcomes. All monthly fits/choices
are frozen before replay; earlier months may become later training/validation.
"""
import argparse,hashlib,json,os,platform,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from scipy.stats import norm
from annual_baselines import delivery_days,baseline_vectors
from bayesian_ar import Posterior,available_training,fit_bayesian_ar,sample_delivery_day,empirical_crps
from gaussian_process import FittedGP,fit_gp,predict_gp_day,gaussian_crps
from scenario_scheduler import centered_scenarios,commit_scenarios
from dispatch_optimizer import make_fleet,redispatch_day
from policy_selection import choose_candidate,reserve_target

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'data/processed/annual'
TOTALS=['operating_cost','fuel_cost','startup_cost','no_load_cost','emergency_cost','shortage_penalty','total_objective','emergency_mwh','unmet_mwh','spill_mwh','startups']
POLICIES=['mean_only','original_uncertainty','crps_selected_uncertainty','cost_selected_uncertainty','tuned_reserve']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,obj):Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False))
def read_data():
    d=pd.read_csv(ROOT/'data/processed/demand_hourly.csv');d['timestamp']=pd.to_datetime(d.timestamp,utc=True)
    return d.set_index('timestamp')
def read_config():return json.loads((ROOT/'config.json').read_text()),json.loads((ROOT/'annual_spec.json').read_text())

def fingerprints():
    return dict(config=digest(ROOT/'config.json'),spec=digest(ROOT/'annual_spec.json'),
        data=digest(ROOT/'data/processed/demand_hourly.csv'),
        sources={p.name:digest(p) for p in sorted((ROOT/'src').glob('*.py')) if p.name!='annual_report.py'})

def month_config(month,config,spec):
    first=pd.Timestamp(month);val=first-pd.DateOffset(days=spec['validation_days']+1)
    c=config.copy();c.update(start=str(max(pd.Timestamp(config['start']),val-pd.DateOffset(months=spec['training_months'])).date()),
        validation_start=str(val.date()),validation_end_exclusive=str((first-pd.DateOffset(days=1)).date()),test_start=str(first.date()),end=str((first+pd.DateOffset(months=1)).date()))
    return c

def slice_month(clean,c):
    zone=c['timezone'];d=clean.loc[(clean.index>=pd.Timestamp(c['start'],tz=zone).tz_convert('UTC'))&(clean.index<pd.Timestamp(c['end'],tz=zone).tz_convert('UTC'))].copy()
    d['split']='train'
    val_start=pd.Timestamp(c['validation_start'],tz=zone).tz_convert('UTC')
    val_end=pd.Timestamp(c['validation_end_exclusive'],tz=zone).tz_convert('UTC')
    test_start=pd.Timestamp(c['test_start'],tz=zone).tz_convert('UTC')
    d.loc[d.index>=val_start,'split']='conditioning_only'
    d.loc[(d.index>=val_start)&(d.index<val_end),'split']='validation'
    d.loc[d.index>=test_start,'split']='test'
    return d

def snapshot(models):
    out={}
    for name,p in models.items():
        if name=='gaussian_process':
            out[name]=dict(kind='gp',log_parameters=p.log_parameters.tolist(),center=p.center,scale=p.scale,
                anchor=str(p.anchor),window_hours=p.window_hours,hyperparameter_fit_last_end=p.hyperparameter_fit_last_end,
                fit_diagnostics=p.fit_diagnostics,training_nll=p.training_nll,fit_first_timestamp=p.fit_first_timestamp)
        else:
            out[name]=dict(kind='ar',mean=p.mean.tolist(),covariance_factor=p.covariance_factor.tolist(),alpha=p.alpha,beta=p.beta,
                center=p.center,scale=p.scale,feature_names=p.feature_names,training_last_interval_end=p.training_last_interval_end,
                n_observations=p.n_observations)
    return out

def restore(records):
    models={}
    for name,record in records.items():
        d=record.copy();kind=d.pop('kind')
        if kind=='gp':d['log_parameters']=np.array(d['log_parameters']);d['anchor']=pd.Timestamp(d['anchor']);models[name]=FittedGP(**d)
        else:d['mean']=np.array(d['mean']);d['covariance_factor']=np.array(d['covariance_factor']);d['fitted_residuals']=np.array([]);models[name]=Posterior(**d)
    return models

def fit_models(d,c,spec):
    models={'bayesian_ar':fit_bayesian_ar(d,c)}
    training=available_training(d,c);short=d.copy()
    short.loc[(short['split']=='train')&~short.index.isin(training.index[-spec['gp_window_hours']:]),'split']='excluded_training'
    models['bayesian_ar_28d']=fit_bayesian_ar(short,c)
    models['gaussian_process']=fit_gp(d,c,spec['gp_window_hours'])
    return models

def forecast(d,c,spec,models,name,times,origin):
    offset=int((times[0].tz_convert(c['timezone']).tz_localize(None).normalize()-pd.Timestamp('2024-01-01')).days)
    p=models[name]
    if name=='gaussian_process':
        mean,cov,paths,diag=predict_gp_day(d,c,p,times,origin,spec['predictive_draws'],spec['gp_seed']+offset)
    else:
        paths,diag=sample_delivery_day(d,c,p,times,origin,spec['predictive_draws'],spec['ar_seed']+offset)
        mean=paths.mean(axis=0);cov=None
    return mean,paths,cov,diag

def distribution_score(mean,paths,cov,actual,alpha):
    if cov is None:
        scaled=centered_scenarios(paths,mean,alpha,len(paths));q=np.quantile(scaled,[.025,.1,.9,.975],axis=0)
        crps=empirical_crps(scaled,actual)
    else:
        sd=np.sqrt(np.diag(cov))*alpha;q=np.array([mean+norm.ppf(p)*sd for p in [.025,.1,.9,.975]])
        crps=gaussian_crps(mean,sd,actual)
    return dict(crps_mw=float(crps.mean()),coverage_80=float(((actual>=q[1])&(actual<=q[2])).mean()),
        coverage_95=float(((actual>=q[0])&(actual<=q[3])).mean()),width_95_mw=float((q[3]-q[0]).mean()),n_hours=len(actual))

def scaled_fleet(f,capacity):
    f=f.copy();f['capacity_mw']*=capacity;f['ramp_mw']*=capacity;return f

def dispatch(mean,paths,actual,fleet,emergency,family,value,spec):
    scenarios=reserve_target(mean,value)[None,:] if family=='reserve' else centered_scenarios(paths,mean,value,spec['planning_scenarios'])
    on,meta=commit_scenarios(scenarios,fleet,emergency,spec['emergency_cost_per_mwh'],spec['shortage_penalty_per_mwh'])
    result=redispatch_day(actual,on,fleet,emergency,spec['emergency_cost_per_mwh'],spec['shortage_penalty_per_mwh'])
    return result,meta

def outcome(r):
    demand=float(r.demand_mw.sum());unmet=float(r.unmet_mwh.sum())
    return dict(**{x:float(r[x].sum()) for x in TOTALS},demand_mwh=demand,served_mwh=demand-unmet,
        n_hours=len(r),shortage_hours=int((r.unmet_mwh>1e-6).sum()),maximum_shortfall_mw=float(r.unmet_mwh.max()))

def select_month(d,c,spec,models,fleet,emergency,folder):
    # No evaluation targets or outcomes are visible to this function.
    if set(d['split'])-{'train','validation'}:raise ValueError('Validation selection must exclude evaluation rows')
    candidates=[];calibration=[];diagnostics=[];solver=[]
    for date,times,origin in delivery_days(d,c,'validation'):
        actual=d.loc[times,'demand_mw'].to_numpy()
        for name in spec['models']:
            mean,paths,cov,diag=forecast(d,c,spec,models,name,times,origin)
            diagnostics.append(dict(model=name,delivery_date=date,forecast_origin=str(origin),**diag))
            for alpha in spec['uncertainty_scales']:
                calibration.append(dict(split='validation',model=name,delivery_date=date,alpha=alpha,
                    **distribution_score(mean,paths,cov,actual,alpha)))
            for capacity in spec['capacity_scales']:
                f=scaled_fleet(fleet,capacity)
                for family,grid in [('uncertainty',spec['uncertainty_scales']),('reserve',spec['reserve_fractions'])]:
                    for value in grid:
                        r,meta=dispatch(mean,paths,actual,f,emergency,family,value,spec)
                        key=dict(split='validation',model=name,delivery_date=date,capacity_scale=capacity,family=family,value=value)
                        candidates.append(dict(**key,**outcome(r)));solver.append(dict(**key,**meta))
        print(c['test_start'][:7],'validation',date,flush=True)
    candidates=pd.DataFrame(candidates);calibration=pd.DataFrame(calibration);choices=[]
    for name in spec['models']:
        # Validation windows here contain 24-hour days except where DST occurs.
        # Hour-weighted CRPS avoids overweighting 23-hour days.
        stats=calibration[calibration.model==name].copy();stats['weighted_crps']=stats.crps_mw*stats.n_hours
        score=stats.groupby('alpha').apply(lambda x:x.weighted_crps.sum()/x.n_hours.sum()).rename('crps_mw').reset_index();score['split']='validation'
        statistical=choose_candidate(score,'crps_mw','alpha',spec['statistical_tie_tolerance_mw'])
        for capacity in spec['capacity_scales']:
            sub=candidates[(candidates.model==name)&(candidates.capacity_scale==capacity)]
            econ=choose_candidate(sub[sub.family=='uncertainty'],'total_objective','value',spec['economic_tie_tolerance_dollars_per_day'])
            reserve=choose_candidate(sub[sub.family=='reserve'],'total_objective','value',spec['economic_tie_tolerance_dollars_per_day'])
            choices.append(dict(model=name,capacity_scale=capacity,crps_selected_alpha=statistical['value'],cost_selected_alpha=econ['value'],
                reserve_fraction=reserve['value'],validation_crps=statistical['validation_score'],
                validation_economic_objective=econ['validation_score'],validation_reserve_objective=reserve['validation_score']))
    candidates.to_csv(folder/'validation_candidates.csv',index=False);calibration.to_csv(folder/'validation_distribution_scores.csv',index=False)
    pd.DataFrame(solver).to_csv(folder/'validation_solver_diagnostics.csv',index=False);write_json(folder/'validation_forecast_diagnostics.json',diagnostics)
    choices=pd.DataFrame(choices);choices.to_csv(folder/'selection_choices.csv',index=False)
    return choices

def evaluate_month(d,c,spec,models,choices,fleet,emergency,folder):
    daily=[];predictions=[];hourly=[];scores=[];diagnostics=[];solvers=[];saved_scenarios={}
    for date,times,origin in delivery_days(d,c,'test'):
        actual=d.loc[times,'demand_mw'].to_numpy()
        vectors,diag=baseline_vectors(d,c,times,origin)
        diagnostics.append(dict(model='baselines',delivery_date=date,forecast_origin=str(origin),**diag))
        for name,mean in vectors.items():
            for j,t in enumerate(times):predictions.append(dict(model=name,delivery_date=date,timestamp=t,forecast_origin=origin,actual_mw=actual[j],predicted_mw=mean[j]))
            for capacity in spec['capacity_scales']:
                r,meta=dispatch(mean,None,actual,scaled_fleet(fleet,capacity),emergency,'reserve',0.,spec)
                key=dict(model=name,capacity_scale=capacity,policy='mean_only',delivery_date=date)
                daily.append(dict(**key,**outcome(r)));solvers.append(dict(**key,**meta))
                h=r.copy();h['timestamp']=times
                for k,v in key.items():h[k]=v
                hourly.append(h)
        for name in spec['models']:
            mean,paths,cov,diag=forecast(d,c,spec,models,name,times,origin)
            diagnostics.append(dict(model=name,delivery_date=date,forecast_origin=str(origin),**diag))
            for j,t in enumerate(times):predictions.append(dict(model=name,delivery_date=date,timestamp=t,forecast_origin=origin,actual_mw=actual[j],predicted_mw=mean[j]))
            saved_scenarios[name+'_'+date]=centered_scenarios(paths,mean,1.,spec['planning_scenarios'])
            for choice in choices[choices.model==name].itertuples():
                policies=[('mean_only','reserve',0.),('original_uncertainty','uncertainty',1.),
                    ('crps_selected_uncertainty','uncertainty',choice.crps_selected_alpha),
                    ('cost_selected_uncertainty','uncertainty',choice.cost_selected_alpha),('tuned_reserve','reserve',choice.reserve_fraction)]
                cache={};f=scaled_fleet(fleet,choice.capacity_scale)
                for policy,family,value in policies:
                    if (family,value) not in cache:cache[(family,value)]=dispatch(mean,paths,actual,f,emergency,family,value,spec)
                    r,meta=cache[(family,value)];key=dict(model=name,capacity_scale=choice.capacity_scale,policy=policy,delivery_date=date)
                    daily.append(dict(**key,**outcome(r)));solvers.append(dict(**key,**meta))
                    h=r.copy();h['timestamp']=times
                    for k,v in key.items():h[k]=v
                    hourly.append(h)
                    if family=='uncertainty':scores.append(dict(**key,alpha=value,**distribution_score(mean,paths,cov,actual,value)))
        print(c['test_start'][:7],'evaluation',date,flush=True)
    pd.DataFrame(daily).to_csv(folder/'evaluation_daily_metrics.csv',index=False)
    pd.concat(hourly,ignore_index=True).to_csv(folder/'evaluation_hourly_dispatch.csv.gz',index=False,compression='gzip')
    pd.DataFrame(predictions).to_csv(folder/'evaluation_predictions.csv',index=False)
    pd.DataFrame(scores).to_csv(folder/'evaluation_distribution_scores.csv',index=False)
    pd.DataFrame(solvers).to_csv(folder/'evaluation_solver_diagnostics.csv',index=False)
    write_json(folder/'evaluation_forecast_diagnostics.json',diagnostics)
    np.savez_compressed(folder/'planning_scenarios.npz',**saved_scenarios)
    write_json(folder/'complete.json',dict(status='complete',evaluation_days=len(set(x['delivery_date'] for x in daily)),
        evaluation_hours=int(pd.DataFrame(predictions).groupby('model').size().iloc[0]),
        frozen_choices_sha256=digest(folder/'selection_choices.csv'),fitted_models_sha256=digest(folder/'model_fits.json')))

def run_month(month):
    config,spec=read_config();protocol=json.loads((OUT/'protocol.json').read_text())
    if fingerprints()!=protocol['fingerprints']:raise ValueError('Protocol changed after freeze')
    c=month_config(month,config,spec);folder=OUT/'months'/month[:7];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():print('Retaining completed month',month,flush=True);return month
    d=slice_month(read_data(),c);peak=protocol['training_peak_mw'];fleet=make_fleet(peak);emergency=peak*spec['emergency_capacity_fraction']
    if not (folder/'frozen_selection.json').exists():
        cutoff=pd.Timestamp(c['validation_end_exclusive'],tz=c['timezone']).tz_convert('UTC');past=d.loc[d.index<cutoff].copy()
        first_origin=(pd.Timestamp(c['test_start'])-pd.DateOffset(days=1)+pd.Timedelta(hours=c['forecast_origin_hour'])).tz_localize(c['timezone'])
        if cutoff+pd.Timedelta(hours=c['publication_lag_hours'])>first_origin:raise ValueError('Validation outcomes unavailable at first evaluation origin')
        models=fit_models(past,c,spec);write_json(folder/'model_fits.json',snapshot(models))
        choices=select_month(past,c,spec,models,fleet,emergency,folder)
        write_json(folder/'frozen_selection.json',dict(status='frozen_before_month_evaluation',config=c,
            protocol_sha256=digest(OUT/'protocol.json'),models_sha256=digest(folder/'model_fits.json'),choices_sha256=digest(folder/'selection_choices.csv')))
    frozen=json.loads((folder/'frozen_selection.json').read_text())
    if frozen['protocol_sha256']!=digest(OUT/'protocol.json') or frozen['models_sha256']!=digest(folder/'model_fits.json') or frozen['choices_sha256']!=digest(folder/'selection_choices.csv'):
        raise ValueError('Monthly frozen inputs changed')
    models=restore(json.loads((folder/'model_fits.json').read_text()));choices=pd.read_csv(folder/'selection_choices.csv')
    evaluate_month(d,c,spec,models,choices,fleet,emergency,folder)
    print('COMPLETED MONTH',month,flush=True);return month

def initialize():
    config,spec=read_config();OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        if json.loads((OUT/'protocol.json').read_text())['fingerprints']!=fingerprints():raise ValueError('Existing protocol changed; use a new experiment folder')
        return
    months=pd.date_range(spec['evaluation_start'],spec['evaluation_end_exclusive'],freq='MS',inclusive='left')
    first=month_config(str(months[0].date()),config,spec);peak=float(available_training(slice_month(read_data(),first),first).max())
    make_fleet(peak).to_csv(OUT/'generator_fleet.csv',index=False)
    write_json(OUT/'protocol.json',dict(status='frozen_before_annual_replay',fingerprints=fingerprints(),specification=spec,
        monthly_configs=[month_config(str(m.date()),config,spec) for m in months],training_peak_mw=peak,
        evaluation_status=spec['evaluation_status'],python=platform.python_version()))

def aggregate():
    config,spec=read_config();parts=[];pred=[];choices=[];scores=[]
    for month in pd.date_range(spec['evaluation_start'],spec['evaluation_end_exclusive'],freq='MS',inclusive='left'):
        folder=OUT/'months'/month.strftime('%Y-%m')
        if not (folder/'complete.json').exists():raise ValueError('Incomplete month: '+str(month))
        for name,target in [('evaluation_daily_metrics.csv',parts),('evaluation_predictions.csv',pred),('selection_choices.csv',choices),('evaluation_distribution_scores.csv',scores)]:
            d=pd.read_csv(folder/name);d['month']=month.strftime('%Y-%m');target.append(d)
    daily=pd.concat(parts,ignore_index=True);pred=pd.concat(pred,ignore_index=True)
    daily['split']='evaluation';daily.to_csv(OUT/'annual_daily_metrics.csv',index=False);pred.to_csv(OUT/'annual_predictions.csv',index=False)
    pd.concat(choices,ignore_index=True).to_csv(OUT/'monthly_selection_choices.csv',index=False)
    pd.concat(scores,ignore_index=True).to_csv(OUT/'annual_distribution_scores.csv',index=False)
    def summarize(d,keys):
        s=d.groupby(keys)[TOTALS+['demand_mwh','served_mwh']].mean().reset_index()
        sums=d.groupby(keys).agg(n_days=('delivery_date','nunique'),n_hours=('n_hours','sum'),total_unmet_mwh=('unmet_mwh','sum'),
            total_demand_mwh=('demand_mwh','sum'),total_shortage_hours=('shortage_hours','sum')).reset_index()
        s=s.merge(sums,on=keys);s['energy_served_percent']=100*(1-s.total_unmet_mwh/s.total_demand_mwh);return s
    summarize(daily,['model','capacity_scale','policy']).to_csv(OUT/'annual_policy_summary.csv',index=False)
    summarize(daily,['month','model','capacity_scale','policy']).to_csv(OUT/'monthly_policy_summary.csv',index=False)
    months=pd.to_datetime(daily.delivery_date).dt.month
    daily['season']=months.map({12:'DJF',1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON'})
    summarize(daily,['season','model','capacity_scale','policy']).to_csv(OUT/'seasonal_policy_summary.csv',index=False)
    errors=pred.assign(error=pred.predicted_mw-pred.actual_mw);errors['squared_error']=errors.error**2;errors['absolute_error']=errors.error.abs()
    for keys,file in [(['model'],'annual_forecast_metrics.csv'),(['month','model'],'monthly_forecast_metrics.csv')]:
        m=errors.groupby(keys).agg(n_hours=('error','size'),mae_mw=('absolute_error','mean'),mse=('squared_error','mean'),bias_mw=('error','mean')).reset_index()
        m['rmse_mw']=np.sqrt(m.pop('mse'));m.to_csv(OUT/file,index=False)
    checks=daily.groupby(['model','capacity_scale','policy']).agg(days=('delivery_date','nunique'),hours=('n_hours','sum'))
    if not ((checks.days==365)&(checks.hours==8760)).all():raise ValueError('Annual coverage is not 365 days and 8760 hours')
    write_json(OUT/'complete.json',dict(status='complete',evaluation_days=365,evaluation_hours_per_policy=8760,
        months=12,summary_rows=len(checks),protocol_sha256=digest(OUT/'protocol.json'),evaluation_status=spec['evaluation_status']))
    print('ANNUAL EVALUATION COMPLETE',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--month');args=p.parse_args()
    initialize();config,spec=read_config()
    if args.month:run_month(args.month);return
    months=[str(x.date()) for x in pd.date_range(spec['evaluation_start'],spec['evaluation_end_exclusive'],freq='MS',inclusive='left')]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_month,m):m for m in months}
        for f in as_completed(futures):print('FINISHED',f.result(),flush=True)
    aggregate()

if __name__=='__main__':main()
