# Lemma (i): L(S,y,eta) = lam0*(1+m) <= 1 on b0=1, b=1+y(1-S), 3S<b, y<=sqrt3-1, eta in [0,1],
# lam0=(1/b) int_1^b (b/(eta b+(1-eta)beta))^2 beta/(beta-S) dbeta, m=min((b-S)eta/b,(b-3S)/b).
# Also condition (ii): lam1*(1+m) <= b(b-S)/(2S), lam1=(1/b) int (...)^2 beta/(beta-S)(b-beta).
import numpy as np
from scipy.integrate import quad
def L(S,y,eta):
    b=1+y*(1-S)
    if b<=3*S: return None
    k=lambda t:(b/(eta*b+(1-eta)*t))**2*t/(t-S)
    l0=quad(k,1,b,epsrel=1e-12)[0]/b; l1=quad(lambda t:k(t)*(b-t),1,b,epsrel=1e-12)[0]/b
    m=min((b-S)*eta/b,(b-3*S)/b); return l0*(1+m), l1*(1+m)/(b*(b-S)/(2*S))
if __name__=="__main__":
    best=(0,None); best2=(0,None)
    for S in np.concatenate([[1e-6,1e-3],np.linspace(0.01,0.46,91)]):
        for y in np.linspace(0.005,np.sqrt(3)-1,70):
            for eta in np.linspace(0,1,51):
                v=L(S,y,eta)
                if v is None: continue
                if v[0]>best[0]: best=(v[0],(S,y,eta))
                if v[1]>best2[0]: best2=(v[1],(S,y,eta))
    print('max lam0(1+m):',best); print('max lam1(1+m)/[b(b-S)/2S]:',best2)
