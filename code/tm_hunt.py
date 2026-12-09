# delta=0: look for TM counterexamples by placing b* (via z_M) where K = f_r + g|a_r| has fallen.
import numpy as np, random
from scipy.integrate import cumulative_trapezoid as ctz
random.seed(17); found=[]; tried=0
for it in range(6000):
    S=random.uniform(0.05,0.97); b0=1.0; psi=1.0; h=random.uniform(0.05,0.97); bbar=random.uniform(1.05,6.0)
    g=random.uniform(0,0.03); rbar=g+random.choice([0,random.uniform(0,0.03)]); r=rbar+random.uniform(0.001,0.2)
    d=random.choice([0.0,random.uniform(0,0.05),random.uniform(0,0.3)])
    lam=10**random.uniform(-3,3); cF=10**random.uniform(-3,1.5); rho=r-g
    s=np.linspace(0,1,20001); b=b0+(bbar-b0)*s**2; D=rho*b+d
    q=lam*(r-rbar)/D; nu=lam*((rbar-g)*b+d)/D**2
    Dl=2*S/b+q*b**2/(b-S); fp=Dl/(b-S); f=ctz(fp,b,initial=0); fr=ctz(nu*b**2/(b-S)**2,b,initial=0)
    ap=(psi+cF/D)/((psi-h)*(b-S)); a=ctz(ap,b,initial=0); ar=ctz(b/(D**2*(b-S)),b,initial=0)*cF/(psi-h)
    gg=fp/ap; K=fr+gg*ar
    tried+=1
    # for each candidate b* index, derivative of P_M (up to z_F factor): int_{b0}^{b*} e^{f*-f} e^{-a} a' (K*-K) db
    idx=np.arange(200,len(b),200)
    for j in idx:
        w=np.exp(f[j]-f[:j+1]-a[:j+1])*ap[:j+1]
        val=np.trapezoid(w*(K[j]-K[:j+1]),b[:j+1])
        if val<-1e-9*np.trapezoid(w*np.abs(K[:j+1]),b[:j+1]):
            found.append(dict(S=S,h=h,bbar=bbar,g=g,rbar=rbar,r=r,d=d,lam=lam,cF=cF,bstar=b[j],astar=a[j],fstar=f[j],rel=val/np.trapezoid(w*np.abs(K[:j+1]),b[:j+1])))
            break
print('tried',tried,'TM-type negative dP_M found:',len(found))
for o in found[:8]: print({k:round(v,4) for k,v in o.items()})
import json; json.dump(found,open('tm_hunt.json','w'))
