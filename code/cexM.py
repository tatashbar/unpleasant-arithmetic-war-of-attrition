# Proposition N': counterexample to C1 (TFa) when (M) fails but (Δρ), (Q2), (P+) and x0 <= sqrt(zF)/2 hold.
# Independent check of model3.solve with adaptive quadrature (scipy.integrate.quad) in t-space.
import numpy as np, json
from scipy.integrate import quad
from scipy.optimize import brentq
from model3 import solve, BASE
from noM import pplus
from noM2_check import params
def EPi_quad(r,P):
    g,rbar,d,b0,S,bbar,psi,h,cF,kap,om,mu,zM,zF,dl=[P[k] for k in ['g','rbar','d','b0','S','bbar','psi','h','cF','kap','om','mu','zM','zF','dl']]
    rho=r-g; omp=om+rbar-g; kt=kap*(2*omp-dl); pif=(2*omp-dl)/(omp-dl)
    Tbar=np.log((rho*bbar+d)/(rho*b0+d))/rho; b=lambda t:(b0+d/rho)*np.exp(rho*t)-d/rho; x=lambda t:1-S/b(t); m=mu*(r-rbar)
    lamM=lambda t:(cF+psi*(rho*b(t)+d-dl*(b(t)-S)))/((psi-h)*(b(t)-S))
    lamF=lambda t:(m+kt*(2*x(t)*S*(rho*b(t)+d)/b(t)**2-dl*x(t)**2))/(kt*x(t)**2)
    LM=lambda T:quad(lamM,0,T,epsabs=1e-14,epsrel=1e-13)[0]; LF=lambda T:quad(lamF,0,T,epsabs=1e-14,epsrel=1e-13)[0]
    Ts=brentq(lambda T:LF(T)+np.log(zF),0,Tbar,xtol=1e-15)       # TFa
    GM0=zM*np.exp(LM(Ts))
    integ=lambda t:GM0*np.exp(-LM(t)-LF(t))*lamM(t)*pif*x(t)
    E=quad(integ,0,Ts,epsabs=1e-14,epsrel=1e-12,limit=200)[0]
    surv=GM0*np.exp(-LM(Ts)-LF(Ts))
    return (1-GM0)*pif*x(0)+E+surv*pif*x(Tbar)
def main():
 out={}
 for seed in [659,336]:
     r,P,Mb=params(seed)
     Q2=P['psi']*P['dl']*((P['bbar']-P['S'])+2*(P['b0']-P['S'])); P=dict(P,cF=max(P['cF'],1.01*Q2))
     hs=1e-3*(r-P['rbar'])
     o=solve(r,P)
     dq=(EPi_quad(r+hs,P)-EPi_quad(r-hs,P))/(2*hs)
     dm=(solve(r+hs,P)['EPi']-solve(r-hs,P)['EPi'])/(2*hs)
     dP=(solve(r+hs,P)['pM']-solve(r-hs,P)['pM'])/(2*hs)
     rho=r-P['g']; x0=1-P['S']/P['b0']
     chk=dict(regime=o['reg'],Pplus=bool(pplus(P,r)),Drho=bool(P['dl']<=rho),Q2=bool(P['cF']>=Q2),range=bool(x0<=np.sqrt(P['zF'])/2),M=bool(P['mu']>=Mb),
              mu_over_Mbound=P['mu']/Mb, EPi=o['EPi'], dEPi_model3=dm, dEPi_quad=dq, dpM=dP, r=r)
     out[seed]=dict(P={k:float(v) for k,v in P.items()},**{k:(v if isinstance(v,(bool,str)) else float(v)) for k,v in chk.items()})
     print(seed,out[seed])
 json.dump(out,open('cexM.json','w'),indent=1)

if __name__=='__main__': main()
