import numpy as np, random, json, sys
from tm5_thr import funcs, first_neg
from tm5_lim import thP, thE
Sg=np.linspace(0,0.9,91); Sg[0]=1e-7
TP=np.array([thP(s) for s in Sg]); TE=np.array([thE(s) for s in Sg])
seed=int(sys.argv[1]); N=int(sys.argv[2]); random.seed(seed)
out=[]; mP=(9,None); mE=(9,None)
for it in range(N):
    S=random.choice([10**random.uniform(-4,np.log10(0.85)),random.uniform(0,0.85)])
    h=random.choice([10**random.uniform(-4,-1),random.uniform(0,0.95)])
    cF=10**random.uniform(-6,2); d=random.choice([0,0,10**random.uniform(-4,1)])
    lam=random.choice([0,0,10**random.uniform(-5,0)]); dr=random.uniform(0.005,0.3); dg=random.choice([0,random.uniform(0,0.05)])
    rho=random.uniform(0.005,0.3)
    tp0=np.interp(S,Sg,TP); te0=np.interp(S,Sg,TE)
    b,JP,JE=funcs(S,h,cF,rho,d,lam,dr,dg,Bmax=min(1.6*te0,40),n=80001)
    tp=first_neg(b,JP); te=first_neg(b,JE)
    rp,re=tp/tp0,te/te0
    out.append([S,h,cF,rho,d,lam,dr,dg,tp,te,rp,re])
    if rp<mP[0]: mP=(rp,out[-1])
    if re<mE[0]: mE=(re,out[-1])
print('min tP/thetaP(S)',mP); print('min tE/thetaE(S)',mE)
json.dump(out,open('tm5_cmp_%d.json'%seed,'w'))
