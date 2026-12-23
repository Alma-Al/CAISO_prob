import sys,unittest
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'scripts'))
from resume_scoring import score,original_score
from scenario_scheduler import centered_scenarios
class ScoringCorrectionTests(unittest.TestCase):
 def test_accepted_scores_identical(self):
  paths=np.random.default_rng(42).normal(30000,1000,(2000,24));mean=paths.mean(axis=0);actual=mean+100
  for alpha in [.5,.75,1,1.25,1.5,2]:self.assertEqual(original_score(mean,paths,None,actual,alpha),score(mean,paths,None,actual,alpha))
 def test_negative_tail_score_without_relaxing_planning(self):
  paths=np.array([[-5.,10.],[15.,10.]]);mean=paths.mean(axis=0)
  result=score(mean,paths,None,mean,1.)
  self.assertTrue(np.isfinite(result['crps_mw']));self.assertGreaterEqual(result['crps_mw'],0.)
  with self.assertRaises(ValueError):centered_scenarios(paths,mean,1.,2)
