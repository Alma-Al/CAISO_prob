"""Run from any directory: python /path/to/src/main.py [--download] [--include-test]."""
import argparse,json
from pathlib import Path
import pandas as pd
from data_loader import download_caiso_demand
from clean_demand import clean_caiso_demand
from baselines import forecast_baselines,metrics
from dispatch_optimizer import make_fleet,evaluate_schedules
from visualization import save_figures

ROOT=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--download',action='store_true');parser.add_argument('--include-test',action='store_true',help='Explicitly unlock held-out test evaluation only after freezing model choices')
    args=parser.parse_args();config=json.loads((ROOT/'config.json').read_text());processed=ROOT/'data/processed';processed.mkdir(parents=True,exist_ok=True)
    if args.download:
        clean,audit=clean_caiso_demand(download_caiso_demand(config,ROOT),config)
        clean.to_csv(processed/'demand_hourly.csv');(processed/'data_audit.json').write_text(json.dumps(audit,indent=2))
    else:
        clean=pd.read_csv(processed/'demand_hourly.csv');clean['timestamp']=pd.to_datetime(clean.timestamp,utc=True);clean=clean.set_index('timestamp')
    results=[];excluded=[]
    for split in ['validation']+(['test'] if args.include_test else []):
        p,e=forecast_baselines(clean,config,split);results.append(p);excluded.extend(e)
    predictions=pd.concat(results,ignore_index=True);scores=metrics(predictions)
    predictions.to_csv(processed/'baseline_predictions.csv',index=False);scores.to_csv(processed/'forecast_metrics.csv',index=False)
    (processed/'excluded_days.json').write_text(json.dumps(excluded,indent=2))
    fit_cutoff=(pd.Timestamp(config['validation_start'],tz=config['timezone'])-pd.DateOffset(days=1)+pd.Timedelta(hours=12-config['publication_lag_hours'])).tz_convert('UTC')
    peak=clean.loc[(clean.split=='train') & (clean.index+pd.Timedelta(hours=1)<=fit_cutoff),'demand_mw'].max();fleet=make_fleet(peak);fleet.to_csv(processed/'generator_fleet.csv',index=False)
    schedules=evaluate_schedules(predictions,fleet,.08*peak);schedules.to_csv(processed/'hourly_dispatch.csv',index=False)
    totals=['operating_cost','fuel_cost','startup_cost','no_load_cost','emergency_cost','shortage_penalty','total_objective','emergency_mwh','unmet_mwh','spill_mwh','startups']
    daily=schedules.groupby(['split','model','delivery_date'])[totals].sum().reset_index();daily.to_csv(processed/'daily_scheduling_metrics.csv',index=False)
    summary=daily.groupby(['split','model'])[totals].mean().reset_index();summary.to_csv(processed/'scheduling_summary.csv',index=False)
    save_figures(clean,predictions,schedules,ROOT)
    print(scores.to_string(index=False));print(summary[['split','model','operating_cost','emergency_mwh','unmet_mwh']].to_string(index=False))
if __name__=='__main__': main()
