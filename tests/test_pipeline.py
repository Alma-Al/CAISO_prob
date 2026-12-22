import sys,unittest,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from baselines import forecast_baselines
from clean_demand import clean_caiso_demand
from dispatch_optimizer import make_fleet,commit_day,redispatch_day

class PipelineTests(unittest.TestCase):
    def test_future_targets_cannot_change_predictions(self):
        config=json.loads((ROOT/'config.json').read_text())
        d=pd.read_csv(ROOT/'data/processed/demand_hourly.csv');d['timestamp']=pd.to_datetime(d.timestamp,utc=True);d=d.set_index('timestamp')
        a,_=forecast_baselines(d,config)
        changed=d.copy();first=pd.Timestamp('2025-07-01',tz=config['timezone']).tz_convert('UTC');changed.loc[changed.index>=first,'demand_mw']+=9000
        b,_=forecast_baselines(changed,config)
        # First forecast day must not depend on any validation actuals.
        np.testing.assert_array_equal(a[a.delivery_date=='2025-07-01'].predicted_mw,b[b.delivery_date=='2025-07-01'].predicted_mw)
    def test_missing_data_rejected_and_dst_retained(self):
        config=dict(start='2025-03-08',end='2025-03-11',validation_start='2025-03-10',test_start='2025-03-11',timezone='America/Los_Angeles',area='CA ISO-TAC')
        times=pd.date_range('2025-03-08 08:00Z','2025-03-11 07:00Z',freq='h',inclusive='left')
        raw=pd.DataFrame(dict(INTERVALSTARTTIME_GMT=times,INTERVALENDTIME_GMT=times+pd.Timedelta(hours=1),TAC_AREA_NAME='CA ISO-TAC',MARKET_RUN_ID='ACTUAL',XML_DATA_ITEM='SYS_FCST_ACT_MW',MW=100))
        d,_=clean_caiso_demand(raw,config);self.assertEqual(len(d),71)
        with self.assertRaises(ValueError):clean_caiso_demand(raw.iloc[1:],config)
    def test_energy_balance_capacity_and_shortage(self):
        f=make_fleet(100);on=commit_day(np.repeat(80.,24),f,8)
        result=redispatch_day(np.repeat(200.,24),on,f,8)
        np.testing.assert_allclose(result.generation_mw+result.emergency_mwh+result.unmet_mwh-result.spill_mwh,result.demand_mw,atol=1e-7)
        self.assertTrue((result.unmet_mwh>0).all());self.assertTrue((result.emergency_mwh<=8+1e-7).all())
        p=result[[n+'_mw' for n in f.name]].to_numpy()
        self.assertTrue((p<=on*f.capacity_mw.to_numpy()+1e-7).all())
        for t in range(1,24):
            continuing=(on[t]==1)&(on[t-1]==1)
            self.assertTrue((np.abs(p[t]-p[t-1])[continuing]<=f.ramp_mw.to_numpy()[continuing]+1e-7).all())
    def test_higher_load_has_higher_minimum_cost(self):
        f=make_fleet(100)
        costs=[]
        for load in [40.,90.]:
            on=commit_day(np.repeat(load,24),f,8);r=redispatch_day(np.repeat(load,24),on,f,8);costs.append(r.total_objective.sum())
        self.assertGreater(costs[1],costs[0])
if __name__=='__main__':unittest.main()
