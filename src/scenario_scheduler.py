"""Shared day-ahead commitments with equally weighted two-stage scenarios.

Planning recourse sees each whole demand scenario (a perfect-information recourse
approximation). This is NOT a multistage nonanticipative scenario tree. Actual
held-out-within-day replay is always the same causal hourly redispatch as in A.
"""
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix


def centered_scenarios(samples, mean, scale, n_scenarios=24):
    if n_scenarios < 1 or n_scenarios > len(samples) or scale < 0:
        raise ValueError('Invalid scenario count or uncertainty scale')
    selected=np.asarray(samples[:n_scenarios],dtype=float)
    scenarios=np.asarray(mean)[None,:]+scale*(selected-selected.mean(axis=0,keepdims=True))
    if (scenarios<=0).any() or not np.isfinite(scenarios).all():
        raise ValueError('Uncertainty intervention produces invalid demand')
    return scenarios


def commit_scenarios(scenarios,fleet,emergency_capacity,emergency_cost=1000.,shortage_penalty=10000.):
    fleet_rows=list(fleet.itertuples(index=False))
    scenarios=np.asarray(scenarios,dtype=float)
    if scenarios.ndim!=2 or not np.isfinite(scenarios).all() or (scenarios<0).any():
        raise ValueError('Expected nonnegative finite scenario-by-hour demand array')
    S,T=scenarios.shape;G=len(fleet);n_binary=2*T*G;block=T*(G+3);N=n_binary+S*block
    def u(t,g):return t*G+g
    def v(t,g):return T*G+t*G+g
    def rec(s,t,g):return n_binary+s*block+t*(G+3)+g
    cost=np.zeros(N);upper=np.full(N,np.inf);integer=np.zeros(N,dtype=int)
    upper[:n_binary]=1;integer[:n_binary]=1
    rr=[];cc=[];vv=[];lo=[];hi=[]
    def add(values,lower=-np.inf,upper_bound=np.inf):
        index=len(lo)
        for col,value in values.items():rr.append(index);cc.append(col);vv.append(value)
        lo.append(lower);hi.append(upper_bound)
    for t in range(T):
        for g,f in enumerate(fleet_rows):
            cost[u(t,g)]=f.no_load_cost;cost[v(t,g)]=f.startup_cost
            row={u(t,g):1,v(t,g):-1}
            if t:row[u(t-1,g)]=-1
            add(row,upper_bound=0)
    for s in range(S):
        for t in range(T):
            e,short,spill=[rec(s,t,G+k) for k in range(3)]
            balance={rec(s,t,g):1 for g in range(G)};balance.update({e:1,short:1,spill:-1})
            add(balance,scenarios[s,t],scenarios[s,t]);cost[e]=emergency_cost/S;cost[short]=shortage_penalty/S;upper[e]=emergency_capacity
            for g,f in enumerate(fleet_rows):
                p=rec(s,t,g);cost[p]=f.variable_cost/S
                add({p:1,u(t,g):-f.capacity_mw},upper_bound=0)
                if t:
                    pp=rec(s,t-1,g)
                    add({p:1,pp:-1,u(t-1,g):f.capacity_mw},upper_bound=f.ramp_mw+f.capacity_mw)
                    add({pp:1,p:-1,u(t,g):f.capacity_mw},upper_bound=f.ramp_mw+f.capacity_mw)
    A=coo_matrix((vv,(rr,cc)),shape=(len(lo),N)).tocsr()
    result=milp(cost,integrality=integer,bounds=Bounds(np.zeros(N),upper),constraints=LinearConstraint(A,lo,hi),options={'time_limit':60,'mip_rel_gap':1e-5})
    if not result.success:raise RuntimeError(result.message)
    commitments=np.rint(result.x[:T*G].reshape(T,G)).astype(int)
    return commitments,dict(scenarios=S,planning_objective=float(result.fun),mip_gap=float(result.mip_gap),
                             solver_message=result.message,planning_recourse='two_stage_perfect_information')
