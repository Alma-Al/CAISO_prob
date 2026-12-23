"""Illustrative single-bus unit commitment, followed by causal hourly redispatch.
No network, renewables, minimum up/down times, or minimum stable output.
Daily reset: all units initially off; startup/shutdown can move full capacity.
"""
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint, linprog
from scipy.sparse import lil_matrix


def make_fleet(training_peak):
    return pd.DataFrame(dict(name=['base','mid','peaker'],
        capacity_mw=np.array([.60,.30,.25])*training_peak,
        ramp_mw=np.array([.08,.18,.25])*training_peak,
        variable_cost=[25.,65.,160.],
        startup_cost=np.array([8.,3.,.3])*training_peak,
        no_load_cost=np.array([.5,.15,.02])*training_peak))


def commit_day(demand, fleet, emergency_capacity, emergency_cost=1000., shortage_penalty=10000.):
    demand=np.asarray(demand); T=len(demand); G=len(fleet); N=3*T*G+2*T
    # flattened blocks: output p, binary commitment u, binary startup v, emergency e, shortage s
    def ix(block,t,g=0): return block*T*G+t*G+g if block<3 else 3*T*G+(block-3)*T+t
    cost=np.zeros(N); upper=np.full(N,np.inf); integer=np.zeros(N)
    rows=[]; lower=[]; bound=[]
    def add(values,lo=-np.inf,hi=np.inf): rows.append(values);lower.append(lo);bound.append(hi)
    for t in range(T):
        balance={ix(0,t,g):1 for g in range(G)};balance.update({ix(3,t):1,ix(4,t):1});add(balance,demand[t],demand[t])
        cost[ix(3,t)]=emergency_cost;cost[ix(4,t)]=shortage_penalty;upper[ix(3,t)]=emergency_capacity
        for g,f in enumerate(fleet.itertuples(index=False)):
            p,u,v=[ix(b,t,g) for b in range(3)]
            cost[p]=f.variable_cost;cost[u]=f.no_load_cost;cost[v]=f.startup_cost
            upper[u]=upper[v]=1;integer[u]=integer[v]=1
            add({p:1,u:-f.capacity_mw},hi=0)
            if t==0: add({u:1,v:-1},hi=0)
            else:
                pp,up=ix(0,t-1,g),ix(1,t-1,g)
                add({u:1,up:-1,v:-1},hi=0)
                # when both on, limit change; allow full movement on startup/shutdown
                add({p:1,pp:-1,up:f.capacity_mw},hi=f.ramp_mw+f.capacity_mw)
                add({pp:1,p:-1,u:f.capacity_mw},hi=f.ramp_mw+f.capacity_mw)
    A=lil_matrix((len(rows),N))
    for i,row in enumerate(rows):
        for j,value in row.items(): A[i,j]=value
    result=milp(cost,integrality=integer,bounds=Bounds(np.zeros(N),upper),constraints=LinearConstraint(A.tocsr(),lower,bound),options={'time_limit':30,'mip_rel_gap':1e-6})
    if not result.success: raise RuntimeError(result.message)
    return np.rint(result.x[T*G:2*T*G].reshape(T,G)).astype(int)


def merit_dispatch(demand,lower,upper,variable_cost,emergency_capacity,emergency_cost=1000.,shortage_penalty=10000.):
    """Exact solution of this model's hourly continuous dispatch LP.

    Nonnegative marginal costs and free spill imply lower-bound production first,
    followed by cheapest available increments. No inter-generator coupling exists.
    """
    lower=np.asarray(lower,dtype=float);upper=np.asarray(upper,dtype=float)
    costs=np.r_[variable_cost,emergency_cost,shortage_penalty]
    if (costs<0).any() or (upper<lower-1e-8).any():raise ValueError('Invalid merit dispatch assumptions')
    supply=np.r_[lower,0.,0.];limits=np.r_[upper,emergency_capacity,np.inf]
    remaining=float(demand-supply.sum())
    if remaining>0:
        for k in np.argsort(costs,kind='stable'):
            increment=min(remaining,max(0.,limits[k]-supply[k]));supply[k]+=increment;remaining-=increment
            if remaining<=1e-9:break
    spill=max(0.,float(supply.sum()-demand))
    return supply[:len(lower)],float(supply[-2]),float(supply[-1]),spill


def redispatch_day(actual, commitment, fleet, emergency_capacity, emergency_cost=1000., shortage_penalty=10000.):
    G=len(fleet);previous=np.zeros(G);previous_on=np.zeros(G); rows=[]
    for t,y in enumerate(actual):
        on=commitment[t]; lower=np.zeros(G); upper=fleet.capacity_mw.to_numpy()*on
        continuing=(on==1)&(previous_on==1)
        lower[continuing]=np.maximum(0,previous[continuing]-fleet.ramp_mw.to_numpy()[continuing])
        upper[continuing]=np.minimum(upper[continuing],previous[continuing]+fleet.ramp_mw.to_numpy()[continuing])
        # spill permits ramp-constrained overproduction; shortage remains feasible
        c=np.r_[fleet.variable_cost,emergency_cost,shortage_penalty,0.]
        # Exact separable LP solution: meet compulsory lower bounds, then
        # allocate remaining demand to increasing marginal-cost supply.
        p,e,s,spill=merit_dispatch(y,lower,upper,fleet.variable_cost.to_numpy(),emergency_capacity,emergency_cost,shortage_penalty)
        starts=np.maximum(on-previous_on,0)
        fleet_gap=max(0.,float(y-fleet.capacity_mw.sum()-emergency_capacity))
        commitment_gap=max(0.,float(y-(on*fleet.capacity_mw).sum()-emergency_capacity))
        available_gap=max(0.,float(y-upper.sum()-emergency_capacity))
        fuel=float(p@fleet.variable_cost);startup=float(starts@fleet.startup_cost);no_load=float(on@fleet.no_load_cost)
        rows.append(dict(hour_index=t,demand_mw=y,generation_mw=p.sum(),emergency_mwh=e,unmet_mwh=s,spill_mwh=spill,
            fuel_cost=fuel,startup_cost=startup,no_load_cost=no_load,emergency_cost=e*emergency_cost,shortage_penalty=s*shortage_penalty,
            operating_cost=fuel+startup+no_load+e*emergency_cost,total_objective=fuel+startup+no_load+e*emergency_cost+s*shortage_penalty,
            startups=starts.sum(),online_capacity_mw=float(on@fleet.capacity_mw),
            ramp_available_capacity_mw=float(upper.sum()),
            fleet_capacity_shortage_mwh=fleet_gap,
            offline_capacity_shortage_mwh=commitment_gap-fleet_gap,
            ramp_shortage_mwh=available_gap-commitment_gap,
            **{f'{fleet.iloc[g]["name"]}_mw':p[g] for g in range(G)},
            **{f'{fleet.iloc[g]["name"]}_on':int(on[g]) for g in range(G)}))
        previous=p;previous_on=on
    return pd.DataFrame(rows)


def evaluate_schedules(predictions,fleet,emergency_capacity):
    out=[]
    for (split,model,date),d in predictions.groupby(['split','model','delivery_date']):
        d=d.sort_values('timestamp');on=commit_day(d.predicted_mw.to_numpy(),fleet,emergency_capacity)
        result=redispatch_day(d.actual_mw.to_numpy(),on,fleet,emergency_capacity)
        result['timestamp']=d.timestamp.to_numpy();result['model']=model;result['delivery_date']=date;result['split']=split;out.append(result)
    return pd.concat(out,ignore_index=True)
