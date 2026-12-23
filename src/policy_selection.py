"""Pure validation-only selection and an auditable mean-plus-reserve heuristic."""
import numpy as np


def reserve_target(mean,reserve_fraction):
    mean=np.asarray(mean,dtype=float)
    if mean.ndim!=1 or not np.isfinite(mean).all() or (mean<=0).any() or not np.isfinite(reserve_fraction) or reserve_fraction<0:
        raise ValueError('Invalid demand mean or reserve fraction')
    # Forecast uplift, not a separate ancillary-service or spinning-reserve market.
    return mean*(1+reserve_fraction)


def choose_candidate(table,objective,candidate,tolerance=0.):
    if table.empty or set(table['split'])!={'validation'}:
        raise ValueError('Selection accepts validation rows only')
    scores=table.groupby(candidate,sort=True)[objective].mean()
    if not np.isfinite(scores.to_numpy()).all() or tolerance<0:
        raise ValueError('Invalid selection objective/tolerance')
    best=float(scores.min())
    # Ties prefer the smaller intervention; no held-out outcome participates.
    selected=float(scores[scores<=best+tolerance].index.min())
    return dict(value=selected,validation_score=float(scores.loc[selected]),best_validation_score=best,
                objective=objective,tie_tolerance=float(tolerance))
