# Route 1 check: are the 4 delta=0 'integral-negative' points (tm_hunt.json) genuine TM equilibria once bbar is raised?
# At delta=0 nothing on [b0,b*] depends on bbar; raising bbar raises b_H, so b* < b_H can be met.
import numpy as np, json
from scipy.optimize import brentq
from model3 import solve, BASE
F=json.load(open('tm_hunt.json'))
def bH(P,r):
    rho=r-P['g']; d=P['d']; S=P['S']; bbar=P['bbar']; psi=P['psi']; h=P['h']; cF=P['cF']
    T=lambda b: np.log((rho*bbar+d)/(rho*b+d))/rho
    fH=lambda b: psi*(b-S)-h*(bbar-S)-cF*T(b)
    return brentq(fH,S+1e-9,bbar) if fH(bbar)>0 else bbar
for o in F:
    base=dict(BASE,g=o['g'],rbar=o['rbar'],d=o['d'],S=o['S'],h=o['h'],cF=o['cF'],dl=0.0,psi=1.0,kap=1.0)
    # mu/kap_w : lam = mu/kap_w, kap_w=kap*2*omp ; choose om so that mu = lam*kap*2*omp
    omp=BASE['om']+o['rbar']-o['g']; base['mu']=o['lam']*2*omp
    r=o['r']
    for bbar in [o['bbar'], 2*o['bbar'], 5*o['bbar'], 20*o['bbar']]:
        P=dict(base,bbar=bbar,zM=np.exp(-o['astar']),zF=np.exp(-o['fstar']-2))
        h_=bH(P,r); hs=1e-4*max(r-o['rbar'],0.005)
        try:
            s0=solve(r,P); sp=solve(r+hs,P); sm=solve(r-hs,P)
            print('b*=%.3f bbar=%.2f bH=%.3f reg=%s/%s/%s dEPi=%.4g dPM=%.4g'%(o['bstar'],bbar,h_,s0['reg'],sp['reg'],sm['reg'],(sp['EPi']-sm['EPi'])/(2*hs),(sp['pM']-sm['pM'])/(2*hs)))
        except Exception as e: print('err',e)
    print('---')
