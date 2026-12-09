# For random TM/TFa draws (sign OK at delta=0), find the smallest delta at which d EPi/dr or dP_M/dr turns <=0,
# scanning delta upward while (P+) sufficient conditions hold (rho>=delta, bbar<=S(1+2rho/delta), omp>delta).
import numpy as np, random, sys
from multiprocessing import Pool
from model3 import solve, BASE
def derivs(r,P,hs=1e-4):
    a=solve(r+hs,P); b=solve(r-hs,P); o=solve(r,P)
    if not(a['reg']==b['reg']==o['reg']): return None
    return o['reg'],(a['EPi']-b['EPi'])/(2*hs),(a['pM']-b['pM'])/(2*hs)
def one(seed):
    random.seed(seed)
    P=dict(BASE,h=random.uniform(0.2,0.95),om=random.choice([1/2,1/4,1/6,1/10,1/20]),mu=10**random.uniform(-1,1),
           cF=random.choice([0,0,random.uniform(0,0.03)]),zM=10**random.uniform(-2,-0.3),zF=10**random.uniform(-2,-0.3),
           d=random.uniform(0,0.05),S=random.uniform(0.3,0.8),bbar=random.uniform(1.3,2.5))
    r=random.uniform(0.04,0.2); rho=r-P['g']; omp=P['om']+P['rbar']-P['g']
    try: z=derivs(r,dict(P,dl=0.0))
    except Exception: return None
    if z is None or z[0] not in('TM','TFa') or z[1]<=0 or z[2]<=0: return None
    dmax=min(rho,omp*0.95,2*rho*P['S']/max(P['bbar']-P['S'],1e-9))
    grid=np.linspace(0,dmax,41)[1:]; dc=np.inf; regc=None
    for dl in grid:
        try: z=derivs(r,dict(P,dl=dl))
        except Exception: break
        if z is None: continue
        if z[0] not in ('TM','TFa'): continue
        if z[1]<=0 or z[2]<=0: dc=dl; regc=z[0]; break
    return dict(seed=seed,r=r,rho=rho,dmax=dmax,dc=dc,reg=regc,cF=P['cF'])
if __name__=="__main__":
    n=int(sys.argv[1]) if len(sys.argv)>1 else 200
    with Pool(8) as p: out=[o for o in p.map(one,range(n)) if o]
    fin=[o for o in out if np.isfinite(o['dc'])]
    print('draws with sign OK at delta=0:',len(out),' sign flips before (P+) bound:',len(fin))
    dcs=np.array([o['dc'] for o in fin]); rat=np.array([o['dc']/o['rho'] for o in fin])
    if len(fin):
        print('delta_crit: min %.4f  q10 %.4f  median %.4f'%(dcs.min(),np.quantile(dcs,0.1),np.median(dcs)))
        print('delta_crit/rho: min %.3f  q10 %.3f  median %.3f'%(rat.min(),np.quantile(rat,0.1),np.median(rat)))
        print('regimes at flip:',{k:sum(o['reg']==k for o in fin) for k in ('TM','TFa')})
    print('no flip up to dmax: n=',len(out)-len(fin),' min dmax/rho among them %.3f'%min([o['dmax']/o['rho'] for o in out if not np.isfinite(o['dc'])] or [np.nan]))
    import json; json.dump(out,open('dboundary.json','w'),default=float)
