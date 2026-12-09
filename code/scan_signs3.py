import numpy as np, itertools, warnings, collections, random
warnings.filterwarnings('ignore')
from model3 import solve, BASE
random.seed(1)
C=collections.Counter(); ex={}
for it in range(1500):
    P=dict(BASE,h=random.uniform(0.2,0.95),om=random.choice([1/2,1/4,1/6,1/10,1/20]),mu=10**random.uniform(-1,1),
           cF=random.choice([0,0,random.uniform(0,0.03)]),dl=random.choice([0,random.uniform(0,0.01)]),
           zM=10**random.uniform(-2,-0.3),zF=10**random.uniform(-2,-0.3),d=random.uniform(0,0.05),S=random.uniform(0.3,0.8),bbar=random.uniform(1.3,2.0))
    r=random.uniform(0.032,0.12); hstep=1e-4
    try: a=solve(r-hstep,P); b=solve(r+hstep,P)
    except Exception as e: C['err']+=1; continue
    if a['reg']!=b['reg']: continue
    s=lambda k: int(np.sign(round(b[k]-a[k],12)))
    key=(a['reg'], 'bench' if P['cF']==0 and P['dl']==0 else 'gen', s('EPi'), s('pM'))
    C[key]+=1; ex.setdefault(key,(round(r,4),{k:round(v,4) for k,v in P.items()}))
for k,v in sorted(C.items(),key=str): print(k,v)
print()
for k,v in ex.items():
    if k[0] in('TM','TFa') and k[2]<=0: print(k,v)
