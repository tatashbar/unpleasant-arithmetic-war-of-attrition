import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
def rdag(P):
    """benchmark r-dagger: Lambda_F(b_H; r) = -ln zF with b_H = S+h(bbar-S)/psi, kappa_om = kap*2*(om+rbar-g)."""
    g,rbar,d,b0,S,bbar,psi,h,kap,om,mu,zF=[P[k] for k in ['g','rbar','d','b0','S','bbar','psi','h','kap','om','mu','zF']]
    bh=S+h*(bbar-S)/psi; kt=2*kap*(om+rbar-g); x=lambda b:1-S/b
    if bh<=b0: return None
    def G(r):
        rho=r-g; m=mu*(r-rbar)
        return 2*np.log(x(bh)/x(b0))+m/kt*quad(lambda b:1/((rho*b+d)*x(b)**2),b0,bh)[0]+np.log(zF)
    lo=rbar+1e-12
    if G(lo)>=0: return rbar
    if G(1.0)<=0: return np.inf
    return brentq(G,lo,1.0,xtol=1e-14)
if __name__=="__main__":
    from model3 import BASE
    import itertools
    for mu,zF,zM,h,om in itertools.product([0.1,0.3,1],[0.05,0.1,0.2],[0.3,0.5],[0.6,0.8],[1/6]):
        P=dict(BASE,mu=mu,zF=zF,zM=zM,h=h,om=om)
        print(mu,zF,zM,h,round(rdag(P),5))
