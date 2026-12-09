# delta>0: endpoints just inside the delta=0 sharp thresholds (b* = 0.97 theta(S) b0), hypotheses (P+) [sufficient
# conditions rho>=delta, bbar<=S(1+2rho/delta), om'>delta], (Q2), rbar>=g, d>=0. Signs by finite differences of model3.solve.
import numpy as np, random, sys, json
from scipy.integrate import quad
from multiprocessing import Pool
from model3 import solve, BASE
from tm5_lim import thP, thE
def one(seed):
    rng=random.Random(seed)
    S=rng.choice([10**rng.uniform(-3,np.log10(0.8)),rng.uniform(0.02,0.8)]); g=rng.uniform(0,0.03); rbar=g+rng.choice([0,rng.uniform(0,0.02)])
    r=rbar+rng.uniform(0.02,0.2); rho=r-g; om=rng.choice([1/4,1/6,1/10]); omp=om+rbar-g
    which=rng.choice(['P','E']); B=0.97*(thP(S) if which=='P' else thE(S))
    h=rng.choice([rng.uniform(0.005,0.1),rng.uniform(0.005,0.9)]); d=rng.choice([0,rng.uniform(0,0.05)])
    cF=10**rng.uniform(-4,0); kw=2*omp
    bbar_need=None
    dl=min(rho,0.9*omp)*10**rng.uniform(-6,-1)
    # (Q2): cF >= dl*((bbar-S)+2(1-S)) -> bbar <= S + cF/dl - 2(1-S); also (P+) bbar <= S(1+2rho/dl)
    bmax=min(S+cF/dl-2*(1-S), S*(1+2*rho/dl))
    mu=rng.choice([0.0,10**rng.uniform(-4,0)])
    P=dict(BASE,g=g,rbar=rbar,d=d,S=S,h=h,cF=cF,dl=dl,psi=1.0,kap=1.0,om=om,mu=mu)
    # bbar: as large as allowed (so b_H is large); need bbar > B
    bbar=0.99*bmax
    if bbar<B*1.05: return None
    P['bbar']=bbar
    D=lambda b:rho*b+d; k=1/(1-h)
    aB=k*quad(lambda b:(1+(cF-dl*(b-S))/D(b))/(b-S),1,B,epsrel=1e-12)[0]
    q=lambda b:mu*(r-rbar)/(kw*D(b))
    fB=quad(lambda b:(2*S/b+q(b)*b**2/(b-S)-dl*(b-S)/D(b))/(b-S),1,B,epsrel=1e-12)[0]
    P['zM']=np.exp(-aB); P['zF']=0.3*np.exp(-fB)
    if not (0<P['zM']<1 and 0<P['zF']<1): return None
    hs=1e-2*(r-rbar) if r-rbar>0 else 1e-3
    try:
        o,a,b=solve(r,P),solve(r+hs,P),solve(r-hs,P)
    except Exception: return None
    if not(o['reg']==a['reg']==b['reg']=='TM'): return None
    bs=(1+d/rho)*np.exp(rho*o['Ts'])-d/rho
    return dict(seed=seed,which=which,S=S,B=B,bs=bs,dl=dl,mu=mu,h=h,cF=cF,dP=(a['pM']-b['pM'])/(2*hs),dE=(a['EPi']-b['EPi'])/(2*hs))
if __name__=='__main__':
    n=int(sys.argv[1])
    with Pool(4) as p: R=[x for x in p.map(one,range(n)) if x]
    print('TM draws',len(R),' P-targeted',sum(x['which']=='P' for x in R),' E-targeted',sum(x['which']=='E' for x in R))
    print('failures dP<0 among P-targeted:',sum(x['dP']<0 for x in R if x['which']=='P'),
          '| dE<0 among all:',sum(x['dE']<0 for x in R))
    print('max |b*-B|/B',max(abs(x['bs']-x['B'])/x['B'] for x in R))
    json.dump(R,open('tm5_delta.json','w'),indent=0)
