"""Run A with Bayesian AR, shortage diagnostics, sensitivity, and B.

Default: validation only. No --include-test option is provided at this stage.
Usage: python src/run_stage2.py [--skip-b] [--draws 2000] [--scenarios 24]
"""
import argparse,json,hashlib,platform
import scipy
from pathlib import Path
import numpy as np
import pandas as pd
from baselines import forecast_baselines,metrics
from bayesian_ar import available_training,forecast_bayesian_ar,uncertainty_metrics,empirical_crps
from dispatch_optimizer import make_fleet,redispatch_day
from scenario_scheduler import centered_scenarios,commit_scenarios

ROOT=Path(__file__).resolve().parents[1]
TOTALS=['operating_cost','fuel_cost','startup_cost','no_load_cost','emergency_cost','shortage_penalty','total_objective',
        'emergency_mwh','unmet_mwh','spill_mwh','startups','fleet_capacity_shortage_mwh','offline_capacity_shortage_mwh','ramp_shortage_mwh']


def summarize(hourly):
    daily=hourly.groupby(['model','delivery_date'])[TOTALS].sum().reset_index()
    summary=daily.groupby('model')[TOTALS].mean().reset_index()
    return daily,summary


def evaluate_means(predictions,fleet,emergency_capacity,all_on=False):
    records=[]
    for (model,date),d in predictions.groupby(['model','delivery_date']):
        d=d.sort_values('timestamp')
        if all_on:on=np.ones((len(d),len(fleet)),dtype=int)
        else:on,_=commit_scenarios(d.predicted_mw.to_numpy()[None,:],fleet,emergency_capacity)
        result=redispatch_day(d.actual_mw.to_numpy(),on,fleet,emergency_capacity)
        result['timestamp']=d.timestamp.to_numpy();result['model']=model;result['delivery_date']=date
        records.append(result)
    return pd.concat(records,ignore_index=True)


def paired_daily(daily,reference='seasonal_naive'):
    """Descriptive paired differences; no independence-based significance claims."""
    out=[]
    baseline=daily[daily.model==reference].set_index('delivery_date')
    for model,d in daily.groupby('model'):
        if model==reference:continue
        d=d.set_index('delivery_date');common=d.index.intersection(baseline.index)
        for metric in ['operating_cost','unmet_mwh','emergency_mwh','total_objective']:
            delta=d.loc[common,metric]-baseline.loc[common,metric]
            out.append(dict(model=model,reference=reference,metric=metric,n_days=len(delta),
                mean_daily_difference=delta.mean(),median_daily_difference=delta.median(),days_lower=int((delta<0).sum())))
    return pd.DataFrame(out)


def run():
    parser=argparse.ArgumentParser();parser.add_argument('--draws',type=int,default=2000);parser.add_argument('--scenarios',type=int,default=24)
    parser.add_argument('--skip-b',action='store_true',help='Run only forecasting, A, and sensitivity')
    args=parser.parse_args()
    if args.draws<max(100,args.scenarios):parser.error('draws must be at least max(100, scenarios)')
    config=json.loads((ROOT/'config.json').read_text());folder=ROOT/'data/processed/stage2';folder.mkdir(exist_ok=True)
    clean=pd.read_csv(ROOT/'data/processed/demand_hourly.csv');clean['timestamp']=pd.to_datetime(clean.timestamp,utc=True);clean=clean.set_index('timestamp')
    baseline,excluded=forecast_baselines(clean,config,'validation')
    print('Fitting exact Bayesian AR and simulating recursive forecasts...',flush=True)
    posterior,bayes,samples,diagnostics=forecast_bayesian_ar(clean,config,baseline,n_draws=args.draws)
    predictions=pd.concat([baseline,bayes],ignore_index=True)
    predictions.to_csv(folder/'predictions.csv',index=False);bayes.to_csv(folder/'bayesian_predictions.csv',index=False)
    scores=metrics(predictions);scores.to_csv(folder/'forecast_metrics.csv',index=False)
    uncertainty=uncertainty_metrics(bayes);uncertainty.to_csv(folder/'uncertainty_metrics.csv',index=False)
    posterior.coefficient_summary().to_csv(folder/'posterior_coefficients.csv',index=False)
    r=posterior.fitted_residuals
    residual_acf={str(lag):float(np.corrcoef(r[lag:],r[:-lag])[0,1]) for lag in [1,24,168]}
    (folder/'posterior_summary.json').write_text(json.dumps(dict(inference='exact Normal-inverse-gamma conjugacy; iid posterior draws, no MCMC',
        training_observations=posterior.n_observations,training_last_interval_end=posterior.training_last_interval_end,
        demand_center_mw=posterior.center,demand_scale_mw=posterior.scale,alpha=posterior.alpha,beta=posterior.beta,
        posterior_innovation_rms_mw=float(np.sqrt(posterior.beta/(posterior.alpha-1))*posterior.scale),
        fitted_residual_acf=residual_acf,n_predictive_draws=args.draws,seed=20261221,
        assumptions=['linear Gaussian conditional model','constant innovation variance','frozen coefficients across validation','no stationarity truncation'],
        excluded_validation_days=excluded,forecast_diagnostics=diagnostics),indent=2))
    dates=sorted(samples)
    np.savez_compressed(folder/'posterior_predictive_scenarios.npz',delivery_dates=np.array(dates),samples_mw=np.stack([samples[d] for d in dates]))
    peak=available_training(clean,config).max();fleet=make_fleet(peak);fleet.to_csv(folder/'generator_fleet.csv',index=False)
    print('Running A: identical mean-based scheduler for all three models...',flush=True)
    hourly=evaluate_means(predictions,fleet,.08*peak);daily,summary=summarize(hourly)
    hourly.to_csv(folder/'a_hourly_dispatch.csv',index=False);daily.to_csv(folder/'a_daily_metrics.csv',index=False);summary.to_csv(folder/'a_summary.csv',index=False)
    paired_daily(daily).to_csv(folder/'a_paired_daily_differences.csv',index=False)
    diagnostic=[]
    for model,d in hourly.groupby('model'):
        diagnostic.append(dict(model=model,shortage_hours=int((d.unmet_mwh>1e-6).sum()),
            shortage_mwh=float(d.unmet_mwh.sum()),fleet_capacity_shortage_mwh=float(d.fleet_capacity_shortage_mwh.sum()),
            offline_capacity_shortage_mwh=float(d.offline_capacity_shortage_mwh.sum()),ramp_shortage_mwh=float(d.ramp_shortage_mwh.sum())))
    pd.DataFrame(diagnostic).to_csv(folder/'shortage_diagnostics.csv',index=False)
    # Physical feasibility diagnostic: keep all three generators committed, causal replay.
    all_on=evaluate_means(predictions[predictions.model=='seasonal_naive'],fleet,.08*peak,all_on=True)
    all_on.to_csv(folder/'all_on_feasibility_replay.csv',index=False)
    print('Checking capacity sensitivity (0.9, 1.0, 1.1) on validation only...',flush=True)
    sensitivities=[]
    for scale in [.9,1.,1.1]:
        f=fleet.copy();f['capacity_mw']*=scale;f['ramp_mw']*=scale
        h=hourly if scale==1 else evaluate_means(predictions,f,.08*peak)
        _,ss=summarize(h);ss['capacity_scale']=scale;sensitivities.append(ss)
    pd.concat(sensitivities,ignore_index=True).to_csv(folder/'capacity_sensitivity.csv',index=False)
    b_hourly=None
    if not args.skip_b:
        print('Running B: shared-commitment two-stage planning, causal actual replay...',flush=True)
        results=[];solver=[];perturbed_uncertainty=[]
        for date,d in bayes.groupby('delivery_date',sort=True):
            d=d.sort_values('timestamp');mean=d.predicted_mw.to_numpy();actual=d.actual_mw.to_numpy()
            for scale in [.5,1.,1.5]:
                scenarios=centered_scenarios(samples[date],mean,scale,args.scenarios)
                mean_error=float(np.max(np.abs(scenarios.mean(axis=0)-mean)))
                on,meta=commit_scenarios(scenarios,fleet,.08*peak)
                result=redispatch_day(actual,on,fleet,.08*peak)
                result['timestamp']=d.timestamp.to_numpy();result['model']=f'uncertainty_{scale:.1f}';result['delivery_date']=date
                results.append(result);solver.append(dict(delivery_date=date,scale=scale,max_mean_shift_mw=mean_error,**meta))
                # Calibration interventions use the full predictive ensemble, centered at the same mean.
                full=centered_scenarios(samples[date],mean,scale,len(samples[date]));q=np.quantile(full,[.025,.1,.9,.975],axis=0)
                perturbed_uncertainty.append(dict(delivery_date=date,scale=scale,
                    crps_mw=float(empirical_crps(full,actual).mean()),
                    coverage_80=float(((actual>=q[1])&(actual<=q[2])).mean()),
                    coverage_95=float(((actual>=q[0])&(actual<=q[3])).mean()),width_95_mw=float((q[3]-q[0]).mean())))
            print(' B completed',date,flush=True)
        mean_replay=hourly[hourly.model=='bayesian_ar'].copy();mean_replay['model']='mean_only'
        b_hourly=pd.concat([mean_replay]+results,ignore_index=True);bd,bs=summarize(b_hourly)
        b_hourly.to_csv(folder/'b_hourly_dispatch.csv',index=False);bd.to_csv(folder/'b_daily_metrics.csv',index=False);bs.to_csv(folder/'b_summary.csv',index=False)
        paired_daily(bd,reference='mean_only').to_csv(folder/'b_paired_daily_differences.csv',index=False)
        pd.DataFrame(solver).to_csv(folder/'b_solver_diagnostics.csv',index=False)
        pd.DataFrame(perturbed_uncertainty).to_csv(folder/'b_intervention_calibration.csv',index=False)
        # Number-of-scenarios check at the same scale, including every validation day.
        count_checks=[]
        alternate=max(2,args.scenarios//2)
        for date,d in bayes.groupby('delivery_date',sort=True):
            d=d.sort_values('timestamp');scenarios=centered_scenarios(samples[date],d.predicted_mw.to_numpy(),1.,alternate)
            on,meta=commit_scenarios(scenarios,fleet,.08*peak)
            result=redispatch_day(d.actual_mw.to_numpy(),on,fleet,.08*peak)
            count_checks.append(dict(delivery_date=date,n_scenarios=alternate,operating_cost=result.operating_cost.sum(),unmet_mwh=result.unmet_mwh.sum(),**{'solver_gap':meta['mip_gap']}))
        pd.DataFrame(count_checks).to_csv(folder/'b_scenario_count_check.csv',index=False)
    from stage2_visualization import save_stage2_figures
    save_stage2_figures(predictions,bayes,daily,summary,folder,ROOT,b_hourly)
    (folder/'run_manifest.json').write_text(json.dumps(dict(split='validation',test_scored=False,draws=args.draws,planning_scenarios=args.scenarios,
        approach_b_completed=not args.skip_b,capacity_scales=[.9,1.,1.1],publication_lag_hours=config['publication_lag_hours'],
        seed=20261221,planning_recourse='two-stage perfect-information approximation',actual_recourse='causal hourly greedy LP',
        software=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),
        input_sha256=hashlib.sha256((ROOT/'data/processed/demand_hourly.csv').read_bytes()).hexdigest(),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src').glob('*.py')},
        note='Stage 1 result tables retained; stage 2 uses unified spill-enabled scenario planner for every method.'),indent=2))
    print(scores.to_string(index=False));print(uncertainty.to_string(index=False));print(summary[['model','operating_cost','unmet_mwh']].to_string(index=False))
    if b_hourly is not None:print(summarize(b_hourly)[1][['model','operating_cost','unmet_mwh']].to_string(index=False))

if __name__=='__main__':run()
