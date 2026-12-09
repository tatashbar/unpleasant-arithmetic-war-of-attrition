import numpy as np, itertools, warnings
warnings.filterwarnings('ignore')
from scipy.optimize import brentq, minimize_scalar
from model3 import solve, BASE
from rdag2 import rdag
seeds=[dict(BASE,mu=1,zF=0.1,zM=0.05,h=0.6),dict(BASE,mu=1,zF=0.05,zM=0.05,h=0.8),dict(BASE,mu=1,zF=0.1,zM=0.05,h=0.8),
       dict(BASE,mu=1,zF=0.2,zM=0.05,h=0.6),dict(BASE,mu=0.3,zF=0.2,zM=0.1,h=0.8),dict(BASE,mu=1,zF=0.1,zM=0.1,h=0.6,om=1/15)]
for k,P0 in enumerate(seeds):
    for cF,dl in itertools.product([0.0,0.002,0.005,0.01,0.02],[0.0,0.005,0.01]):
        P=dict(P0,cF=cF,dl=dl)
        rs=np.linspace(0.0302,0.20,70)
        out=[solve(r,P) for r in rs]; E=np.array([o['EPi'] for o in out])
        dE=np.diff(E); s=np.sign(np.where(abs(dE)<1e-10,0,dE)); nz=s[s!=0]
        qc=not any(nz[j]>0 and nz[j+1]<0 for j in range(len(nz)-1))
        f=lambda r: (lambda o: min(o['TFa'],o['TM'])-o['TH'])(solve(r,P))
        try: sw=brentq(f,0.0302,0.20,xtol=1e-10)
        except Exception: sw=None
        i=int(np.argmin(E)); lo=rs[max(i-1,0)]; hi=rs[min(i+1,len(rs)-1)]
        res=minimize_scalar(lambda r: solve(r,P)['EPi'],bounds=(lo,hi),method='bounded',options={'xatol':1e-10})
        rb=rdag(P) if (cF==0 and dl==0) else None
        pat=''.join({'TF':'F','TFa':'a','TM':'M','TF0':'0'}[o['reg']] for o in out)
        print(k,cF,dl,'qc',qc,'argmin %.6f'%res.x,'switch',None if sw is None else '%.6f'%sw,'rdag_formula',None if rb is None else '%.6f'%rb,pat[:25],flush=True)
