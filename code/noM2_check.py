import numpy as np, random, sys
from model3 import solve, BASE
from noM import pplus
def params(seed):
    rng=random.Random(90000+seed)
    S=rng.uniform(0.2,0.8); bbar=rng.uniform(1.2,3.0); g=rng.uniform(0,0.02); rbar=g+rng.uniform(0,0.02)
    r=rbar+10**rng.uniform(-4,-2); rho=r-g; om=rng.choice([1/2,1/4,1/6,1/10]); omp=om+rbar-g
    dl=rng.uniform(0.2,1.0)*min(rho,0.9*omp); kw=2*omp-dl; x2=(1-S/bbar)**2
    Mb=kw*dl*x2/(r-rbar); mu=Mb*10**rng.uniform(-2,-0.05)
    cF=dl*(bbar-S)*rng.choice([1.0,rng.uniform(1,1.5)])
    P=dict(BASE,g=g,rbar=rbar,d=rng.choice([0,rng.uniform(0,0.02)]),S=S,bbar=bbar,h=rng.uniform(0.1,0.95),om=om,mu=mu,cF=cF,dl=dl,
           zM=10**rng.uniform(-1.5,-0.05),zF=10**rng.uniform(-0.5,-0.005))
    return r,P,Mb
def deriv(r,P,hs):
    a=solve(r+hs,P); b=solve(r-hs,P); o=solve(r,P)
    return o['reg'],a['reg'],b['reg'],(a['EPi']-b['EPi'])/(2*hs),(a['pM']-b['pM'])/(2*hs)
if __name__=="__main__":
 for seed in [670,659,336,57]:
     r,P,Mb=params(seed)
     print('seed',seed,{k:round(v,5) for k,v in P.items()},'r-rbar=%.2e'%(r-P['rbar']),'mu/Mb=%.3f'%(P['mu']/Mb))
     for f in [1e-2,1e-3,1e-4]:
         print('  hs factor',f,deriv(r,P,f*(r-P['rbar'])))
     Q2=P['psi']*P['dl']*((P['bbar']-P['S'])+2*(P['b0']-P['S']))
     P2=dict(P,mu=1.01*Mb); print('  with (M) imposed  :',deriv(r,P2,1e-3*(r-P['rbar'])), pplus(P2,r))
     P3=dict(P,cF=max(P['cF'],1.01*Q2)); print('  with (Q2) imposed :',deriv(r,P3,1e-3*(r-P['rbar'])), pplus(P3,r))
