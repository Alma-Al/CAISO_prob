"""Four-model GP comparison, validation only. Preserves Stage 1/2 results.
Run: python src/run_stage3.py [--draws 2000] [--scenarios 24]
"""
import argparse,hashlib,json,platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from baselines import forecast_baselines,metrics
from bayesian_ar import available_training,forecast_bayesian_ar,uncertainty_metrics,empirical_crps
from gaussian_process import forecast_gp,PARAMETERS,DAILY_DECAY_HOURS,gaussian_crps
from dispatch_optimizer import make_fleet,redispatch_day
from scenario_scheduler import centered_scenarios,commit_scenarios
from run_stage2 import evaluate_means,summarize,paired_daily

ROOT=Path(__file__).resolve().parents[1]


def all_uncertainty_metrics(probabilistic):
    # Reuse metric definitions without the Stage 2 helper's fixed model label.
    results=[]
    for model,d in probabilistic.groupby('model'):
        result=uncertainty_metrics(d);result['model']=model;results.append(result)
    return pd.concat(results,ignore_index=True)


def run():
    parser=argparse.ArgumentParser();parser.add_argument('--draws',type=int,default=2000);parser.add_argument('--scenarios',type=int,default=24)
    args=parser.parse_args()
    if args.scenarios<4 or args.draws<max(100,args.scenarios):parser.error('Require scenarios >= 4 and draws >= max(100, scenarios)')
    config=json.loads((ROOT/'config.json').read_text());out=ROOT/'data/processed/stage3';out.mkdir(parents=True,exist_ok=True)
    clean=pd.read_csv(ROOT/'data/processed/demand_hourly.csv');clean['timestamp']=pd.to_datetime(clean.timestamp,utc=True);clean=clean.set_index('timestamp')
    baseline,excluded=forecast_baselines(clean,config,'validation')
    print('Reproducing Bayesian AR forecasts...',flush=True)
    ar,ar_predictions,ar_samples,ar_diag=forecast_bayesian_ar(clean,config,baseline,args.draws)
    print('Fitting GP with three training-only optimizer starts...',flush=True)
    gp,gp_predictions,gp_samples,gp_covariances,gp_diag=forecast_gp(clean,config,baseline,args.draws)
    predictions=pd.concat([baseline,ar_predictions,gp_predictions],ignore_index=True)
    predictions.to_csv(out/'predictions.csv',index=False);gp_predictions.to_csv(out/'gp_predictions.csv',index=False)
    scores=metrics(predictions);scores.to_csv(out/'forecast_metrics.csv',index=False)
    probabilistic=pd.concat([ar_predictions,gp_predictions],ignore_index=True)
    uncertainty=all_uncertainty_metrics(probabilistic);uncertainty.to_csv(out/'uncertainty_metrics.csv',index=False)
    dates=sorted(gp_samples)
    np.savez_compressed(out/'gp_predictive_scenarios.npz',delivery_dates=np.array(dates),samples_mw=np.stack([gp_samples[d] for d in dates]),
        means_mw=np.stack([gp_predictions.loc[gp_predictions.delivery_date==d,'predicted_mw'].to_numpy() for d in dates]),
        predictive_covariances_mw2=np.stack([gp_covariances[d] for d in dates]))
    (out/'gp_fit_summary.json').write_text(json.dumps(dict(model='fixed-structure GP, empirical Bayes',
        kernel='daily quasi-periodic + weekly periodic + Matern-3/2 smooth',daily_decay_hours=DAILY_DECAY_HOURS,
        hyperparameters=dict(zip(PARAMETERS,np.exp(gp.log_parameters).tolist())),window_hours=gp.window_hours,
        hyperparameter_fit_first_timestamp=gp.fit_first_timestamp,hyperparameter_fit_last_interval_end=gp.hyperparameter_fit_last_end,
        demand_center_mw=gp.center,demand_scale_mw=gp.scale,training_negative_log_marginal_likelihood=gp.training_nll,
        optimizer_starts=gp.fit_diagnostics,conditional_posterior='exact Gaussian, conditional on fitted hyperparameters',
        uncertainty_not_included=['kernel structure','kernel hyperparameters','training standardization'],
        forecasting_diagnostics=gp_diag,point_forecast='analytic conditional mean',crps='analytic Gaussian marginal CRPS'),indent=2))
    peak=available_training(clean,config).max();fleet=make_fleet(peak);fleet.to_csv(out/'generator_fleet.csv',index=False)
    print('A: evaluating all four models with the same mean-based planner...',flush=True)
    hourly=evaluate_means(predictions,fleet,.08*peak);daily,summary=summarize(hourly)
    hourly.to_csv(out/'a_hourly_dispatch.csv',index=False);daily.to_csv(out/'a_daily_metrics.csv',index=False);summary.to_csv(out/'a_summary.csv',index=False)
    paired_daily(daily).to_csv(out/'a_paired_vs_seasonal_naive.csv',index=False)
    paired_daily(daily,reference='bayesian_ar').to_csv(out/'a_paired_vs_bayesian_ar.csv',index=False)
    # Directly link daily forecast error with daily operational differences.
    forecast_daily=predictions.assign(squared_error=lambda d:(d.predicted_mw-d.actual_mw)**2).groupby(['model','delivery_date']).squared_error.mean().pow(.5).rename('rmse_mw').reset_index()
    forecast_daily.merge(daily,on=['model','delivery_date']).to_csv(out/'a_daily_forecast_and_cost.csv',index=False)
    sensitivity=[]
    for scale in [.9,1.,1.1]:
        scaled=fleet.copy();scaled['capacity_mw']*=scale;scaled['ramp_mw']*=scale
        h=hourly if scale==1 else evaluate_means(predictions,scaled,.08*peak)
        _,ss=summarize(h);ss['capacity_scale']=scale;sensitivity.append(ss)
    pd.concat(sensitivity,ignore_index=True).to_csv(out/'capacity_sensitivity.csv',index=False)
    # Matched-history AR sensitivity: identical last 672 available training hours,
    # with initial 168 hours used as AR conditioning values (504 regression rows).
    short_clean=clean.copy();training=available_training(clean,config)
    short_clean.loc[(short_clean['split']=='train') & ~short_clean.index.isin(training.index[-gp.window_hours:]),'split']='excluded_training'
    short_ar,short_pred,_,_=forecast_bayesian_ar(short_clean,config,baseline,args.draws)
    short_pred['model']='bayesian_ar_28d'
    short_pred.to_csv(out/'matched_history_ar_predictions.csv',index=False)
    short_ar.coefficient_summary().to_csv(out/'matched_history_ar_coefficients.csv',index=False)
    short_uncertainty=uncertainty_metrics(short_pred);short_uncertainty['model']='bayesian_ar_28d'
    short_uncertainty.to_csv(out/'matched_history_ar_uncertainty.csv',index=False)
    short_hourly=evaluate_means(short_pred,fleet,.08*peak);_,short_summary=summarize(short_hourly)
    short_metrics=metrics(short_pred).merge(short_summary,on='model')
    short_metrics['training_regression_observations']=short_ar.n_observations
    short_metrics.to_csv(out/'matched_history_ar_sensitivity.csv',index=False)
    print('B: fixed-mean uncertainty experiments for GP and Bayesian AR...',flush=True)
    sample_sets={'bayesian_ar':ar_samples,'gaussian_process':gp_samples}
    b_parts=[];solver_records=[];calibration=[];count_checks=[]
    for forecaster,prob in probabilistic.groupby('model'):
        mean_replay=hourly[hourly.model==forecaster].copy();mean_replay['model']='mean_only';mean_replay['forecaster']=forecaster
        b_parts.append(mean_replay)
        for date,d in prob.groupby('delivery_date',sort=True):
            d=d.sort_values('timestamp');mean=d.predicted_mw.to_numpy();actual=d.actual_mw.to_numpy();samples=sample_sets[forecaster][date]
            for scale in [.5,1.,1.5]:
                scenarios=centered_scenarios(samples,mean,scale,args.scenarios)
                on,meta=commit_scenarios(scenarios,fleet,.08*peak)
                result=redispatch_day(actual,on,fleet,.08*peak)
                result['timestamp']=d.timestamp.to_numpy();result['delivery_date']=date;result['model']=f'uncertainty_{scale:.1f}';result['forecaster']=forecaster;b_parts.append(result)
                solver_records.append(dict(forecaster=forecaster,delivery_date=date,scale=scale,max_mean_shift_mw=float(np.max(np.abs(scenarios.mean(axis=0)-mean))),**meta))
                if forecaster=='gaussian_process':
                    sd=np.sqrt(np.diag(gp_covariances[date]))*scale
                    from scipy.stats import norm
                    lower80=mean+norm.ppf(.1)*sd;upper80=mean+norm.ppf(.9)*sd;lower95=mean+norm.ppf(.025)*sd;upper95=mean+norm.ppf(.975)*sd
                    crps=gaussian_crps(mean,sd,actual).mean()
                else:
                    full=centered_scenarios(samples,mean,scale,len(samples));q=np.quantile(full,[.025,.1,.9,.975],axis=0)
                    lower95,lower80,upper80,upper95=q;crps=empirical_crps(full,actual).mean()
                calibration.append(dict(forecaster=forecaster,delivery_date=date,scale=scale,crps_mw=float(crps),
                    coverage_80=float(((actual>=lower80)&(actual<=upper80)).mean()),coverage_95=float(((actual>=lower95)&(actual<=upper95)).mean()),width_95_mw=float((upper95-lower95).mean())))
            alternate=args.scenarios//2
            scenarios=centered_scenarios(samples,mean,1.,alternate);on,meta=commit_scenarios(scenarios,fleet,.08*peak)
            result=redispatch_day(actual,on,fleet,.08*peak)
            count_checks.append(dict(forecaster=forecaster,delivery_date=date,n_scenarios=alternate,
                operating_cost=result.operating_cost.sum(),unmet_mwh=result.unmet_mwh.sum(),solver_gap=meta['mip_gap']))
        print(' B completed:',forecaster,flush=True)
    b_hourly=pd.concat(b_parts,ignore_index=True);b_hourly.to_csv(out/'b_hourly_dispatch.csv',index=False)
    b_daily=[];b_summary=[];paired=[]
    for forecaster,h in b_hourly.groupby('forecaster'):
        dd,ss=summarize(h);dd['forecaster']=forecaster;ss['forecaster']=forecaster;b_daily.append(dd);b_summary.append(ss)
        difference=paired_daily(dd,reference='mean_only');difference['forecaster']=forecaster;paired.append(difference)
    bd=pd.concat(b_daily,ignore_index=True);bs=pd.concat(b_summary,ignore_index=True)
    bd.to_csv(out/'b_daily_metrics.csv',index=False);bs.to_csv(out/'b_summary.csv',index=False)
    pd.concat(paired,ignore_index=True).to_csv(out/'b_paired_daily_differences.csv',index=False)
    pd.DataFrame(solver_records).to_csv(out/'b_solver_diagnostics.csv',index=False)
    pd.DataFrame(calibration).to_csv(out/'b_intervention_calibration.csv',index=False)
    pd.DataFrame(count_checks).to_csv(out/'b_scenario_count_check.csv',index=False)
    from stage3_visualization import save_stage3_figures
    save_stage3_figures(predictions,probabilistic,scores,summary,uncertainty,out,ROOT,bs)
    (out/'run_manifest.json').write_text(json.dumps(dict(split='validation',test_scored=False,n_hours_per_model=len(gp_predictions),excluded_days=excluded,
        draws=args.draws,planning_scenarios=args.scenarios,ar_seed=20261221,gp_seed=20261222,gp_window_hours=gp.window_hours,
        gp_hyperparameters_selected_by='training-only marginal likelihood, best converged of 3 starts',
        gp_inference='exact conditional GP; empirical-Bayes hyperparameters, no kernel structure inference',
        actual_recourse='causal hourly LP',planning_recourse='two-stage perfect-information approximation',
        software=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),
        input_sha256=hashlib.sha256((ROOT/'data/processed/demand_hourly.csv').read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256((ROOT/'config.json').read_bytes()).hexdigest(),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src').glob('*.py')}),indent=2))
    print(scores.to_string(index=False));print(uncertainty.to_string(index=False));print(summary[['model','operating_cost','unmet_mwh']].to_string(index=False));print(bs[['forecaster','model','operating_cost','unmet_mwh']].to_string(index=False))

if __name__=='__main__':run()
