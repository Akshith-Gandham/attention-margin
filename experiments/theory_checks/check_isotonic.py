import numpy as np, json, cvxpy as cp
from scipy.optimize import minimize
rng=np.random.default_rng(0)

def dist2(V):
    # V: (N,T), index 0 is root. min_u (u-V0)^2 + sum_{t>=1}(V_t-u)_+^2 via bisection on derivative
    v0=V[:,0]; W=V[:,1:]
    lo=v0.copy(); hi=np.maximum(v0,W.max(1))
    for _ in range(60):
        u=(lo+hi)/2
        d=(u-v0)-np.maximum(W-u[:,None],0).sum(1)
        pos=d>0
        hi=np.where(pos,u,hi); lo=np.where(pos,lo,u)
    u=(lo+hi)/2
    return (u-v0)**2+(np.maximum(W-u[:,None],0)**2).sum(1)

# 1. isotonic formula vs stored NNLS delta
th=json.load(open('results/phase_theory_a0.json'))['metrics']
print({k:(v if not isinstance(v,(dict,list)) else '..') for k,v in th.items()})
for T in (2,4,8,16):
    g=rng.standard_normal((400000,T)); print("T",T,"delta iso MC",dist2(g).mean(), "1/delta",1/dist2(g).mean())
for T in (64,256,1024,4096):
    g=rng.standard_normal((3000,T)); m=dist2(g).mean(); print("T",T,"delta",round(m,3),"2lnT-3ln(2lnT)",round(2*np.log(T)-3*np.log(2*np.log(T)),3),"diff",round(m-(2*np.log(T)-3*np.log(2*np.log(T))),3))
