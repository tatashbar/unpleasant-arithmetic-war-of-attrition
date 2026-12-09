# Draws with (Q) and (Δρ), (P+) but (M) violated: any sign failures in TM/TFa?
import numpy as np, random, sys
from multiprocessing import Pool
from model3 import solve, BASE
def pplus(P,r):
    g,rbar,d,S,bbar,psi,h,cF,dl,mu=[P[k] for k in['g','rbar','d','S','bbar','psi','h','cF','dl','mu']]
    rho=r-g; omp=P['om']+rbar-g; kw=P['kap']*(2*omp-dl); b=np.linspace(1,bbar,400); D=rho*b+d; x=1-S/b
    return (cF+psi*(D-dl*(b-S))>0).all() and (mu*(r-rbar)+kw*x*(2*S*D/b**2-dl*x)>0).all() and (D>=dl*(b-S)).all() and omp>dl
def one(seed):
    rng=random.Random(70000+seed)
    S=rng.uniform(0.1,0.9); bbar=rng.uniform(1.1,4.0); g=rng.uniform(0,0.03); rbar=g+rng.choice([0,rng.uniform(0,0.02)])
    r=rbar+rng.uniform(0.002,0.2); rho=r-g; om=rng.choice([1/2,1/4,1/6,1/10,1/20]); omp=om+rbar-g
    dl=rng.uniform(0,min(rho,0.9*omp,0.2)); kw=2*omp-dl; x2=(1-S/bbar)**2
    Mb=kw*dl*x2/(r-rbar)                       # (M) bound on mu
    mu=Mb*10**rng.uniform(-3,-0.01)            # violate (M)
    cF=dl*(bbar-S)*rng.choice([1.0,rng.uniform(1,3)])   # (Q) exactly or above
    P=dict(BASE,g=g,rbar=rbar,d=rng.choice([0,rng.uniform(0,0.05)]),S=S,bbar=bbar,h=rng.uniform(0.1,0.97),om=om,mu=mu,cF=cF,dl=dl,
           zM=10**rng.uniform(-2.5,-0.1),zF=10**rng.uniform(-2.5,-0.1))
    if not pplus(P,r): return None
    hs=1e-4*max(r-rbar,0.01)
    try:
        o=solve(r,P); a=solve(r+hs,P); b=solve(r-hs,P)
    except Exception: return None
    if not(o['reg']==a['reg']==b['reg']) or o['reg'] not in('TM','TFa'): return None
    return (o['reg'],(a['EPi']-b['EPi'])/(2*hs),(a['pM']-b['pM'])/(2*hs),seed,mu/Mb,dl)
if __name__=="__main__":
    n=int(sys.argv[1])
    with Pool(4) as p: out=[o for o in p.map(one,range(n)) if o]
    bad=[o for o in out if o[1]<=0 or o[2]<=0]
    print('TM/TFa draws violating (M):',len(out),{k:sum(o[0]==k for o in out) for k in('TM','TFa')},' failures:',len(bad))
    for o in bad[:10]: print(o)
