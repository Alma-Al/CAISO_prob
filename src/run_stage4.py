"""Validation selection, explicit freeze, then held-out evaluation.

Run `python src/run_stage4.py select` BEFORE `python src/run_stage4.py evaluate`.
Selection never reads test targets into a model/evaluation. Evaluation uses frozen
fits/choices and refuses changed scientific code, config, data, or specification.
"""
import argparse,hashlib,json,platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm
from baselines import forecast_baselines,metrics
from bayesian_ar import (Posterior,available_training,fit_bayesian_ar,sample_delivery_day,empirical_crps)
from gaussian_process import (FittedGP,fit_gp,predict_gp_day,gaussian_crps)
from scenario_scheduler import centered_scenarios,commit_scenarios
from dispatch_optimizer import make_fleet,redispatch_day
from policy_selection import reserve_target,choose_candidate

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/processed/stage4'
SCIENTIFIC_FILES=['run_stage4.py','policy_selection.py','bayesian_ar.py','gaussian_process.py',
                  'baselines.py','scenario_scheduler.py','dispatch_optimizer.py']
TOTALS=['operating_cost','fuel_cost','startup_cost','no_load_cost','emergency_cost','shortage_penalty',
        'total_objective','emergency_mwh','unmet_mwh','spill_mwh','startups']


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False))

def fingerprints():
    return dict(data=digest(ROOT/'data/processed/demand_hourly.csv'),config=digest(ROOT/'config.json'),
                specification=digest(ROOT/'stage4_spec.json'),scientific_sources={n:digest(ROOT/'src'/n) for n in SCIENTIFIC_FILES})


def check_frozen(frozen):
    if frozen['fingerprints']!=fingerprints():
        raise ValueError('Scientific code, data, config, or specification changed after validation freeze')
    if digest(OUT/'model_fits.json')!=frozen['model_fits_sha256']:
        raise ValueError('Frozen fitted models changed')
    if digest(OUT/'selection_choices.csv')!=frozen['selection_choices_sha256']:
        raise ValueError('Frozen validation selections changed')


def read_inputs():
    config=json.loads((ROOT/'config.json').read_text());spec=json.loads((ROOT/'stage4_spec.json').read_text())
    raw=pd.read_csv(ROOT/'data/processed/demand_hourly.csv');raw['timestamp']=pd.to_datetime(raw.timestamp,utc=True)
    return config,spec,raw.set_index('timestamp')


def snapshot_ar(p):
    return dict(kind='ar',mean=p.mean.tolist(),covariance_factor=p.covariance_factor.tolist(),alpha=p.alpha,beta=p.beta,
                center=p.center,scale=p.scale,feature_names=p.feature_names,
                training_last_interval_end=p.training_last_interval_end,n_observations=p.n_observations)


def fit_and_save_models(clean,config,spec):
    models={'bayesian_ar':fit_bayesian_ar(clean,config)}
    training=available_training(clean,config);short=clean.copy()
    short.loc[(short['split']=='train') & ~short.index.isin(training.index[-spec['gp_window_hours']:]),'split']='excluded_training'
    models['bayesian_ar_28d']=fit_bayesian_ar(short,config)
    models['gaussian_process']=fit_gp(clean,config,spec['gp_window_hours'])
    snapshots={name:snapshot_ar(p) for name,p in models.items() if name!='gaussian_process'}
    gp=models['gaussian_process']
    snapshots['gaussian_process']=dict(kind='gp',log_parameters=gp.log_parameters.tolist(),center=gp.center,scale=gp.scale,
        anchor=str(gp.anchor),window_hours=gp.window_hours,hyperparameter_fit_last_end=gp.hyperparameter_fit_last_end,
        fit_diagnostics=gp.fit_diagnostics,training_nll=gp.training_nll,fit_first_timestamp=gp.fit_first_timestamp)
    write_json(OUT/'model_fits.json',snapshots)
    return models


def load_models():
    snapshots=json.loads((OUT/'model_fits.json').read_text());models={}
    for name,record in snapshots.items():
        d=record.copy();kind=d.pop('kind')
        if kind=='ar':
            d['mean']=np.array(d['mean']);d['covariance_factor']=np.array(d['covariance_factor']);d['fitted_residuals']=np.array([])
            models[name]=Posterior(**d)
        else:
            d['log_parameters']=np.array(d['log_parameters']);d['anchor']=pd.Timestamp(d['anchor']);models[name]=FittedGP(**d)
    return models


def generate_forecasts(clean,config,spec,models,split):
    reference,excluded=forecast_baselines(clean,config,split)
    reference=reference[reference.model=='seasonal_naive']
    records=[];samples_by_model={};covariances={};diagnostics=[]
    first_date=pd.Timestamp(config['validation_start']).date()
    for name,p in models.items():
        samples_by_model[name]={};covariances[name]={}
        for date,day in reference.groupby('delivery_date',sort=True):
            day=day.sort_values('timestamp');times=pd.DatetimeIndex(day.timestamp);origin=day.forecast_origin.iloc[0]
            seed_offset=(pd.Timestamp(date).date()-first_date).days
            if name=='gaussian_process':
                mean,cov,samples,diag=predict_gp_day(clean,config,p,times,origin,spec['predictive_draws'],spec['gp_seed']+seed_offset)
                sd=np.sqrt(np.diag(cov));covariances[name][date]=cov
                q=np.array([mean+norm.ppf(prob)*sd for prob in [.025,.1,.9,.975]])
                crps=gaussian_crps(mean,sd,day.actual_mw.to_numpy())
            else:
                samples,diag=sample_delivery_day(clean,config,p,times,origin,spec['predictive_draws'],spec['ar_seed']+seed_offset)
                mean=samples.mean(axis=0);q=np.quantile(samples,[.025,.1,.9,.975],axis=0)
                crps=empirical_crps(samples,day.actual_mw.to_numpy())
            samples_by_model[name][date]=samples
            for j,row in enumerate(day.itertuples()):
                records.append(dict(split=split,model=name,delivery_date=date,timestamp=row.timestamp,forecast_origin=origin,
                    actual_mw=row.actual_mw,predicted_mw=mean[j],lower_95_mw=q[0,j],lower_80_mw=q[1,j],
                    upper_80_mw=q[2,j],upper_95_mw=q[3,j],crps_mw=crps[j]))
            diagnostics.append(dict(split=split,model=name,delivery_date=date,**diag))
    predictions=pd.DataFrame(records)
    predictions.to_csv(OUT/f'{split}_predictions.csv',index=False)
    metrics(predictions).to_csv(OUT/f'{split}_forecast_metrics.csv',index=False)
    write_json(OUT/f'{split}_forecast_diagnostics.json',dict(excluded_days=excluded,forecasts=diagnostics))
    for name,days in samples_by_model.items():
        dates=sorted(days)
        np.savez_compressed(OUT/f'{split}_{name}_scenarios.npz',delivery_dates=np.array(dates),samples_mw=np.stack([days[d] for d in dates]))
    return predictions,samples_by_model,covariances


def score_scaled_distribution(name,mean,samples,covariance,actual,scale):
    if name=='gaussian_process':
        sd=np.sqrt(np.diag(covariance))*scale
        q=np.array([mean+norm.ppf(p)*sd for p in [.025,.1,.9,.975]])
        crps=float(gaussian_crps(mean,sd,actual).mean())
    else:
        full=centered_scenarios(samples,mean,scale,len(samples));q=np.quantile(full,[.025,.1,.9,.975],axis=0)
        crps=float(empirical_crps(full,actual).mean())
    return dict(crps_mw=crps,coverage_80=float(((actual>=q[1])&(actual<=q[2])).mean()),
        coverage_95=float(((actual>=q[0])&(actual<=q[3])).mean()),width_95_mw=float((q[3]-q[0]).mean()))


def dispatch_candidate(mean,samples,actual,fleet,emergency_capacity,family,value,spec):
    if family=='uncertainty':
        scenarios=centered_scenarios(samples,mean,value,spec['planning_scenarios'])
    elif family=='reserve':scenarios=reserve_target(mean,value)[None,:]
    else:raise ValueError('Unknown policy family')
    on,meta=commit_scenarios(scenarios,fleet,emergency_capacity,spec['emergency_cost_per_mwh'],spec['shortage_penalty_per_mwh'])
    result=redispatch_day(actual,on,fleet,emergency_capacity,spec['emergency_cost_per_mwh'],spec['shortage_penalty_per_mwh'])
    return result,meta


def daily_outcome(result):
    demand=float(result.demand_mw.sum());unmet=float(result.unmet_mwh.sum())
    return dict(**{col:float(result[col].sum()) for col in TOTALS},demand_mwh=demand,
        served_mwh=demand-unmet,shortage_hours=int((result.unmet_mwh>1e-6).sum()),
        maximum_shortfall_mw=float(result.unmet_mwh.max()),served_percent=100*(1-unmet/demand))


def scaled_fleet(fleet,scale):
    result=fleet.copy();result['capacity_mw']*=scale;result['ramp_mw']*=scale
    return result


def select():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'test_evaluation_manifest.json').exists():raise ValueError('Held-out test already evaluated; do not reselect on this test period')
    if (OUT/'frozen_protocol.json').exists():
        frozen=json.loads((OUT/'frozen_protocol.json').read_text());check_frozen(frozen)
        print('Validation choices already frozen and unchanged; use evaluate.',flush=True);return
    config,spec,clean=read_inputs()
    # Remove all test targets before fitting, generating scenarios, or selecting.
    test_start=pd.Timestamp(config['test_start'],tz=config['timezone']).tz_convert('UTC')
    clean=clean.loc[clean.index<test_start].copy()
    print('Fitting models; validation selection cannot access test targets...',flush=True)
    models=fit_and_save_models(clean,config,spec)
    predictions,samples,covs=generate_forecasts(clean,config,spec,models,'validation')
    peak=float(available_training(clean,config).max());fleet=make_fleet(peak);fleet.to_csv(OUT/'generator_fleet.csv',index=False)
    calibration=[];candidate_rows=[];solver_rows=[]
    for name,prob in predictions.groupby('model'):
        for date,day in prob.groupby('delivery_date',sort=True):
            day=day.sort_values('timestamp');mean=day.predicted_mw.to_numpy();actual=day.actual_mw.to_numpy();paths=samples[name][date]
            covariance=covs[name].get(date)
            for alpha in spec['uncertainty_scales']:
                calibration.append(dict(split='validation',model=name,delivery_date=date,alpha=alpha,
                    **score_scaled_distribution(name,mean,paths,covariance,actual,alpha)))
            for capacity in spec['capacity_scales']:
                f=scaled_fleet(fleet,capacity);emergency=spec['emergency_capacity_fraction']*peak
                for family,grid in [('uncertainty',spec['uncertainty_scales']),('reserve',spec['reserve_fractions'])]:
                    for value in grid:
                        result,meta=dispatch_candidate(mean,paths,actual,f,emergency,family,value,spec)
                        candidate_rows.append(dict(split='validation',model=name,delivery_date=date,capacity_scale=capacity,
                            family=family,value=value,**daily_outcome(result)))
                        solver_rows.append(dict(split='validation',model=name,delivery_date=date,capacity_scale=capacity,family=family,value=value,**meta))
            print(' Validation candidates completed:',name,date,flush=True)
    calibration=pd.DataFrame(calibration);candidates=pd.DataFrame(candidate_rows)
    calibration.to_csv(OUT/'validation_distribution_scores.csv',index=False)
    candidates.to_csv(OUT/'validation_candidate_daily_metrics.csv',index=False)
    pd.DataFrame(solver_rows).to_csv(OUT/'validation_solver_diagnostics.csv',index=False)
    choices=[]
    for name in spec['models']:
        statistical=choose_candidate(calibration[calibration.model==name],'crps_mw','alpha',spec['statistical_tie_tolerance_mw'])
        for capacity in spec['capacity_scales']:
            subset=candidates[(candidates.model==name)&(candidates.capacity_scale==capacity)]
            economic=choose_candidate(subset[subset.family=='uncertainty'],'total_objective','value',spec['economic_tie_tolerance_dollars_per_day'])
            reserve=choose_candidate(subset[subset.family=='reserve'],'total_objective','value',spec['economic_tie_tolerance_dollars_per_day'])
            choices.append(dict(model=name,capacity_scale=capacity,crps_selected_alpha=statistical['value'],
                cost_selected_alpha=economic['value'],reserve_fraction=reserve['value'],validation_crps=statistical['validation_score'],
                validation_economic_objective=economic['validation_score'],validation_reserve_objective=reserve['validation_score']))
    choices=pd.DataFrame(choices);choices.to_csv(OUT/'selection_choices.csv',index=False)
    # Freeze all decisions BEFORE any test score is computed. Selection never reads
    # a test result, and every capacity setting remains a reported sensitivity.
    frozen=dict(status='frozen_before_test_evaluation',selection_split='validation',test_scored=False,
        fingerprints=fingerprints(),specification=spec,selection_choices=choices.to_dict('records'),
        model_fits_sha256=digest(OUT/'model_fits.json'),selection_choices_sha256=digest(OUT/'selection_choices.csv'),
        validation_candidates_sha256=digest(OUT/'validation_candidate_daily_metrics.csv'),training_peak_mw=peak,
        selection_tie_rules='Smallest candidate within declared objective tolerance of minimum',
        validation_dates=sorted(predictions.delivery_date.unique().tolist()),
        test_dates=dict(start_inclusive=config['test_start'],end_exclusive=config['end']))
    write_json(OUT/'frozen_protocol.json',frozen)
    print('FROZEN VALIDATION CHOICES (test still unscored):',flush=True);print(choices.to_string(index=False),flush=True)


def summarize_policies(daily):
    groups=['split','model','capacity_scale','policy']
    mean_columns=TOTALS+['demand_mwh','served_mwh','shortage_hours','served_percent']
    summary=daily.groupby(groups)[mean_columns].mean().reset_index()
    extra=daily.groupby(groups).agg(n_days=('delivery_date','nunique'),total_unmet_mwh=('unmet_mwh','sum'),
        total_demand_mwh=('demand_mwh','sum'),total_shortage_hours=('shortage_hours','sum'),
        maximum_shortfall_mw=('maximum_shortfall_mw','max')).reset_index()
    summary=summary.merge(extra,on=groups)
    summary['energy_served_percent']=100*(1-summary.total_unmet_mwh/summary.total_demand_mwh)
    return summary


def evaluate():
    if not (OUT/'frozen_protocol.json').exists():raise ValueError('Run select and freeze validation choices first')
    frozen=json.loads((OUT/'frozen_protocol.json').read_text());check_frozen(frozen)
    if (OUT/'test_evaluation_manifest.json').exists():
        print('Test evaluation already completed; results retained. No reselection performed.',flush=True);return
    config,spec,clean=read_inputs();models=load_models()
    print('Frozen choices verified. Starting held-out evaluation; no retuning...',flush=True)
    predictions,samples,covs=generate_forecasts(clean,config,spec,models,'test')
    peak=frozen['training_peak_mw'];fleet=make_fleet(peak)
    choices=pd.read_csv(OUT/'selection_choices.csv');daily=[];hourly=[];forecast_scores=[];solvers=[]
    for choice in choices.itertuples():
        name=choice.model;capacity=choice.capacity_scale;f=scaled_fleet(fleet,capacity)
        policies=[('mean_only','reserve',0.),('original_uncertainty','uncertainty',1.),
            ('crps_selected_uncertainty','uncertainty',choice.crps_selected_alpha),
            ('cost_selected_uncertainty','uncertainty',choice.cost_selected_alpha),
            ('tuned_reserve','reserve',choice.reserve_fraction)]
        prob=predictions[predictions.model==name]
        for date,day in prob.groupby('delivery_date',sort=True):
            day=day.sort_values('timestamp');mean=day.predicted_mw.to_numpy();actual=day.actual_mw.to_numpy();paths=samples[name][date];cache={}
            for policy,family,value in policies:
                key=(family,float(value))
                if key not in cache:cache[key]=dispatch_candidate(mean,paths,actual,f,spec['emergency_capacity_fraction']*peak,family,value,spec)
                result,meta=cache[key]
                daily.append(dict(split='test',model=name,capacity_scale=capacity,delivery_date=date,policy=policy,
                    family=family,selected_value=value,**daily_outcome(result)))
                h=result.copy();h['timestamp']=day.timestamp.to_numpy();h['split']='test';h['model']=name;h['capacity_scale']=capacity
                h['delivery_date']=date;h['policy']=policy;hourly.append(h)
                solvers.append(dict(model=name,capacity_scale=capacity,delivery_date=date,policy=policy,**meta))
                if family=='uncertainty':
                    forecast_scores.append(dict(split='test',model=name,capacity_scale=capacity,delivery_date=date,policy=policy,alpha=value,
                        **score_scaled_distribution(name,mean,paths,covs[name].get(date),actual,value)))
        print(' Test policies completed:',name,'capacity',capacity,flush=True)
    daily=pd.DataFrame(daily);daily.to_csv(OUT/'test_daily_policy_metrics.csv',index=False)
    pd.concat(hourly,ignore_index=True).to_csv(OUT/'test_hourly_dispatch.csv',index=False)
    summary=summarize_policies(daily);summary.to_csv(OUT/'test_policy_summary.csv',index=False)
    pd.DataFrame(forecast_scores).to_csv(OUT/'test_selected_distribution_scores.csv',index=False)
    pd.DataFrame(solvers).to_csv(OUT/'test_solver_diagnostics.csv',index=False)
    differences=[]
    for (name,capacity),d in daily.groupby(['model','capacity_scale']):
        ref=d[d.policy=='tuned_reserve'].set_index('delivery_date')
        for policy,g in d.groupby('policy'):
            if policy=='tuned_reserve':continue
            g=g.set_index('delivery_date');common=g.index.intersection(ref.index)
            for metric in ['operating_cost','unmet_mwh','emergency_mwh','total_objective']:
                delta=g.loc[common,metric]-ref.loc[common,metric]
                differences.append(dict(model=name,capacity_scale=capacity,policy=policy,reference='tuned_reserve',metric=metric,
                    n_days=len(delta),mean_daily_difference=delta.mean(),median_daily_difference=delta.median(),days_lower=int((delta<-.001).sum())))
    pd.DataFrame(differences).to_csv(OUT/'test_paired_vs_reserve.csv',index=False)
    write_json(OUT/'test_evaluation_manifest.json',dict(status='complete',test_scored=True,selection_frozen_before_test=True,
        frozen_protocol_sha256=digest(OUT/'frozen_protocol.json'),fingerprints=fingerprints(),
        test_dates=sorted(predictions.delivery_date.unique().tolist()),n_days=predictions.delivery_date.nunique(),
        n_hours_per_forecaster=len(predictions)//len(spec['models']),
        software=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),
        warning='Test is now evaluated and cannot be reused as untouched data for further selection.'))
    print(summary[summary.capacity_scale==1][['model','policy','operating_cost','unmet_mwh','emergency_mwh','energy_served_percent']].to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['select','evaluate']);args=parser.parse_args()
    if args.phase=='select':select()
    else:evaluate()

if __name__=='__main__':main()
