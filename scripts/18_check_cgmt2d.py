import numpy as np, cvxpy as cp, sys
from scipy.optimize import minimize
def dist2(V):
    v0=V[:,0]; W=V[:,1:]
    lo=v0.copy(); hi=np.maximum(v0,W.max(1))
    for _ in range(50):
        u=(lo+hi)/2
        d=(u-v0)-np.maximum(W-u[:,None],0).sum(1)
        pos=d>0
        hi=np.where(pos,u,hi); lo=np.where(pos,lo,u)
    u=(lo+hi)/2
    return (u-v0)**2+(np.maximum(W-u[:,None],0)**2).sum(1)

def program(alpha,rho,T,N=200000,seed=1):
    r_=np.random.default_rng(seed)
    g=r_.standard_normal((N,T)); xi=r_.standard_normal((N,T))
    Xi=-(rho+xi[:,[0]]-xi); Xi[:,0]=0
    e1=np.zeros(T); e1[0]=1
    def ed(c,r): return dist2(r*g+c*Xi-e1).mean()
    best=None
    cons={'type':'ineq','fun':lambda z: z[1]-np.sqrt(alpha*ed(z[0],z[1]))}
    for c0 in (0.5,1.0):
        res=minimize(lambda z: z[0]**2+z[1]**2,[c0,1.0],constraints=[cons],bounds=[(-10,10),(1e-3,10)],method='SLSQP')
        if res.success and (best is None or res.fun<best.fun): best=res
    c,r=best.x
    # F_test
    Z=r_.standard_normal((200000,T)); nrm=np.hypot(c,r); sel=(Z[:,0]+rho*c/nrm>Z[:,1:].max(1)).mean()
    return nrm,c/nrm,sel

def actual(alpha,rho,T,d,reps,seed=0):
    r_=np.random.default_rng(seed); out=[]
    n=int(round(alpha*d))
    for _ in range(reps):
        X=r_.standard_normal((n,T,d)); y=r_.choice([-1,1],n)
        X[:,0,1]+=rho; X[:,0,0]+=rho*y
        A=(X[:,[0],:]-X[:,1:,:]).reshape(-1,d)
        p=cp.Variable(d); pr=cp.Problem(cp.Minimize(cp.sum_squares(p)),[A@p>=1]); pr.solve(solver=cp.CLARABEL)
        if p.value is None: out.append((np.nan,)*4); continue
        pv=p.value; nrm=np.linalg.norm(pv)
        Z=r_.standard_normal((20000,T,d)) if False else None
        out.append((nrm,pv[1]/nrm,abs(pv[0])/nrm))
    return np.array(out)

for (T,rho,alpha,d) in [(4,1.0,0.6,300),(8,1.0,0.3,300),(4,2.0,1.5,300),(2,0.0,0.5,300)]:
    nrm,cosk,sel=program(alpha,rho,T)
    a=actual(alpha,rho,T,d,6)
    print(f"T={T} rho={rho} alpha={alpha} d={d}: CGMT norm={nrm:.4f} cos_key={cosk:.4f} Ftest={sel:.4f} | QP norm mean={np.nanmean(a[:,0]):.4f}±{np.nanstd(a[:,0]):.4f} cos_key={np.nanmean(a[:,1]):.4f} |p_val|/norm={np.nanmean(a[:,2]):.4f}",flush=True)
