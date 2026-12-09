# Limit family (delta=0, mu=0, d=0, cF->0, h->0). In debt space, up to a positive common factor:
#   J_P(B) = ∫_1^B b^2/(b-S)^4 [H(B)-H(b)] db,  H = L/b,  L = ln((1-S/b)/(1-S))
#   J_E(B) = 2∫_1^B b/(b-S)^3 [H(B)-H(b)] db + ∫_1^B L/(b-S)^3 db
import numpy as np, warnings
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
warnings.filterwarnings('ignore')
L=lambda b,S: np.log1p(-S/b)-np.log1p(-S)
Q=lambda fn,B: quad(fn,1,B,epsabs=0,epsrel=1e-13,limit=400)[0]
def JP(B,S):
    HB=L(B,S)/B; return Q(lambda b:b**2/(b-S)**4*(HB-L(b,S)/b),B)
def JE(B,S):
    HB=L(B,S)/B; return 2*Q(lambda b:b/(b-S)**3*(HB-L(b,S)/b),B)+Q(lambda b:L(b,S)/(b-S)**3,B)
def thP(S): return brentq(lambda B:JP(B,S),2.0,200,xtol=1e-12)
def thE(S): return brentq(lambda B:JE(B,S),3.0,400,xtol=1e-12)
if __name__=='__main__':
    for S in [1e-6,0.05,0.1,0.2,0.3,0.4,0.45,0.46,0.5,0.6,0.7,0.8,0.9]:
        print('%.6g  thetaP=%.6f  thetaE=%.6f'%(S,thP(S),thE(S)))
    m=minimize_scalar(thE,bounds=(0.2,0.7),method='bounded',options={'xatol':1e-9}); print('min thetaE at S=%.11g: %.11g'%(m.x,m.fun))
