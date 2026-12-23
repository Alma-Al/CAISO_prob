"""Resume frozen annual experiment with a statistical-scoring-only correction.

The original scorer reused the scheduling positivity guard for all 2,000
predictive draws. Unbounded statistical distributions can have negative tails;
CRPS and interval coverage remain defined. Preserve those tails without clipping,
and retain the original strict guard for the 24 physical planning scenarios.
No source fingerprints, fitted models, choices, seeds, or solver settings change.
"""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import run_annual as r
original_score=r.distribution_score

def score(mean,paths,cov,actual,alpha):
    if cov is not None:
        return original_score(mean,paths,cov,actual,alpha)
    scaled=np.asarray(mean)[None,:]+alpha*(paths-paths.mean(axis=0,keepdims=True))
    if not np.isfinite(scaled).all():
        raise ValueError('Nonfinite statistical predictive draws')
    q=np.quantile(scaled,[.025,.1,.9,.975],axis=0)
    return dict(crps_mw=float(r.empirical_crps(scaled,actual).mean()),
        coverage_80=float(((actual>=q[1])&(actual<=q[2])).mean()),
        coverage_95=float(((actual>=q[0])&(actual<=q[3])).mean()),
        width_95_mw=float((q[3]-q[0]).mean()),n_hours=len(actual))

if __name__=='__main__':
    # Verify arithmetic identity for distributions accepted by the original scorer.
    rng=np.random.default_rng(42)
    paths=rng.normal(30000,1000,(2000,24));mean=paths.mean(axis=0);actual=mean+100
    for alpha in [.5,.75,1,1.25,1.5,2]:
        assert original_score(mean,paths,None,actual,alpha)==score(mean,paths,None,actual,alpha)
    r.initialize()
    r.distribution_score=score
    r.run_month('2025-10-01')
    r.aggregate()
