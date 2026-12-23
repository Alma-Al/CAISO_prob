import sys,unittest,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from policy_selection import reserve_target,choose_candidate
from run_stage4 import snapshot_ar,load_models,summarize_policies,check_frozen
from bayesian_ar import Posterior
from unittest.mock import patch
import json

class PolicySelectionTests(unittest.TestCase):
    def test_selection_rejects_test_or_mixed_rows(self):
        table=pd.DataFrame(dict(split=['validation','test'],alpha=[1.,2.],loss=[10.,0.]))
        with self.assertRaises(ValueError):choose_candidate(table,'loss','alpha')
        with self.assertRaises(ValueError):choose_candidate(table[table.split=='test'],'loss','alpha')
        self.assertEqual(choose_candidate(table[table.split=='validation'],'loss','alpha')['value'],1.)

    def test_economic_objective_and_conservative_tie_rule(self):
        table=pd.DataFrame(dict(split=['validation']*4,alpha=[.5,.5,1.,1.],operating_cost=[10.,10.,12.,12.],penalized=[110.,110.,12.,12.]))
        self.assertEqual(choose_candidate(table,'penalized','alpha')['value'],1.)
        tied=pd.DataFrame(dict(split=['validation']*3,alpha=[1.5,1.,.5],loss=[10.,10.5,12.]))
        self.assertEqual(choose_candidate(tied,'loss','alpha',tolerance=1.)['value'],1.)

    def test_reserve_heuristic_and_invalid_inputs(self):
        np.testing.assert_allclose(reserve_target([100.,200.],.1),[110.,220.])
        np.testing.assert_array_equal(reserve_target([100.,200.],0),[100.,200.])
        for bad in [-.1,np.nan]:
            with self.assertRaises(ValueError):reserve_target([100.],bad)

    def test_frozen_fingerprints_detect_scientific_change(self):
        frozen={'fingerprints':{'data':'before'}}
        with patch('run_stage4.fingerprints',return_value={'data':'after'}):
            with self.assertRaises(ValueError):check_frozen(frozen)

    def test_summary_weights_energy_served_by_demand(self):
        # A low-demand and high-demand day must not be averaged as equal energy.
        rows=[]
        from run_stage4 import TOTALS
        for date,demand,unmet in [('2025-07-15',100.,10.),('2025-07-16',900.,0.)]:
            row={c:0. for c in TOTALS};row.update(split='test',model='example',capacity_scale=1.,policy='example',delivery_date=date,
                demand_mwh=demand,served_mwh=demand-unmet,unmet_mwh=unmet,shortage_hours=int(unmet>0),maximum_shortfall_mw=unmet,
                served_percent=100*(1-unmet/demand));rows.append(row)
        summary=summarize_policies(pd.DataFrame(rows)).iloc[0]
        self.assertAlmostEqual(summary.energy_served_percent,99.)
        self.assertEqual(summary.total_shortage_hours,1)

    def test_frozen_model_roundtrip_preserves_posterior_draws(self):
        posterior=Posterior(np.array([.1,.7]),np.eye(2)*.1,8.,.4,24000.,3000.,['intercept','lag_1'],
                            '2025-06-30 17:00:00+00:00',12,np.array([]))
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            (folder/'model_fits.json').write_text(json.dumps({'bayesian_ar':snapshot_ar(posterior)}))
            with patch('run_stage4.OUT',folder):restored=load_models()['bayesian_ar']
        a,sa=posterior.draw(100,np.random.default_rng(5));b,sb=restored.draw(100,np.random.default_rng(5))
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(sa,sb)

    def test_test_evaluation_requires_frozen_protocol(self):
        from run_stage4 import evaluate
        with tempfile.TemporaryDirectory() as temporary:
            with patch('run_stage4.OUT',Path(temporary)):
                with self.assertRaises(ValueError):evaluate()

if __name__=='__main__':unittest.main()
