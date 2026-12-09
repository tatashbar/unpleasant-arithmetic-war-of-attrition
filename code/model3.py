"""Accurate version of model2: end point located by root-finding on smooth closed-form clocks (quad), integrals by Gauss-Legendre on [0,T*]."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
KEYS=['g','rbar','d','b0','S','bbar','psi','h','cF','kap','om','mu','zM','zF','dl']
BASE=dict(g=0.02,rbar=0.03,d=0.03,b0=1.0,S=0.6,bbar=1.6,psi=1.0,h=0.6,cF=0.0,kap=1.0,om=1/6,mu=1.0,zM=0.1,zF=0.1,dl=0.0)
XG,WG=np.polynomial.legendre.leggauss(200)
def gl(f,a,b,n=8):
    # composite Gauss-Legendre
    e=np.linspace(a,b,n+1); s=0.0
    for i in range(n):
        lo,hi=e[i],e[i+1]; tt=(hi-lo)/2*XG+(hi+lo)/2; s+=(hi-lo)/2*np.dot(WG,f(tt))
    return s
def solve(r,P):
    g,rbar,d,b0,S,bbar,psi,h,cF,kap,om,mu,zM,zF,dl=[P[k] for k in KEYS]
    rho=r-g; omp=om+rbar-g; kt=kap*(2*omp-dl); pif=(2*omp-dl)/(omp-dl)
    Tbar=np.log((rho*bbar+d)/(rho*b0+d))/rho
    b=lambda t:(b0+d/rho)*np.exp(rho*t)-d/rho
    x=lambda t:1-S/b(t); m=mu*(r-rbar)
    lamM=lambda t:(cF+psi*(rho*b(t)+d-dl*(b(t)-S)))/((psi-h)*(b(t)-S))
    lamF=lambda t:(m+kt*(2*x(t)*S*(rho*b(t)+d)/b(t)**2-dl*x(t)**2))/(kt*x(t)**2)
    LM=lambda T: gl(lamM,0,T) if T>0 else 0.0
    LF=lambda T: gl(lamF,0,T) if T>0 else 0.0
    def hold(t):
        tau=Tbar-t
        return np.exp(-dl*tau)*h*(bbar-S)+(cF*tau if dl==0 else cF*(1-np.exp(-dl*tau))/dl)
    fH=lambda t: psi*(b(t)-S)-hold(t)
    TH=0.0 if fH(0)>=0 else (Tbar if fH(Tbar)<=0 else brentq(fH,0,Tbar,xtol=1e-13))
    TM=brentq(lambda T:LM(T)+np.log(zM),0,Tbar,xtol=1e-13) if LM(Tbar)>-np.log(zM) else np.inf
    TFa=brentq(lambda T:LF(T)+np.log(zF),0,Tbar,xtol=1e-13) if LF(Tbar)>-np.log(zF) else np.inf
    Ts=min(TM,TFa,TH)
    if TH==0: reg='TF0'
    else: reg='TF' if Ts==TH else ('TM' if Ts==TM else 'TFa')
    if reg=='TM': GM0=1.0; GF0=zF*np.exp(LF(Ts))
    else: GM0=zM*np.exp(LM(Ts)) if Ts>0 else zM; GF0=1.0
    Pi=lambda t: pif*x(t)
    def dens(tt):
        # vectorised survival via cumulative integrals evaluated pointwise
        LMv=np.array([LM(s) for s in np.atleast_1d(tt)]); LFv=np.array([LF(s) for s in np.atleast_1d(tt)])
        return GM0*np.exp(-LMv)*GF0*np.exp(-LFv)
    if Ts>0:
        n=6; e=np.linspace(0,Ts,n+1); pMc=pFc=EPc=Ed=0.0
        for i in range(n):
            lo,hi=e[i],e[i+1]; tt=(hi-lo)/2*XG[::4]+(hi+lo)/2; w=(hi-lo)/2*WG[::4]*4  # 50-pt subset (approx weights)
            # use proper 50-point rule instead
        xg,wg=np.polynomial.legendre.leggauss(40)
        for i in range(n):
            lo,hi=e[i],e[i+1]; tt=(hi-lo)/2*xg+(hi+lo)/2; w=(hi-lo)/2*wg
            D=dens(tt); lm=lamM(tt); lf=lamF(tt)
            pMc+=np.dot(w,D*lm); pFc+=np.dot(w,D*lf); EPc+=np.dot(w,D*lm*Pi(tt)); Ed+=np.dot(w,D*(lm+lf)*tt)
        surv=GM0*np.exp(-LM(Ts))*GF0*np.exp(-LF(Ts))
    else:
        pMc=pFc=EPc=Ed=0.0; surv=GM0*GF0
    EPi=(1-GM0)*Pi(0)+EPc+surv*Pi(Tbar)
    pM=(1-GM0)+pMc+surv
    return dict(r=r,reg=reg,EPi=EPi,pM=pM,Edur=Ed+surv*Tbar,check=pM+(1-GF0)+pFc,Ts=Ts,TH=TH,TM=TM,TFa=TFa,Tbar=Tbar)
if __name__=="__main__":
    import time; t0=time.time()
    for P in [BASE, dict(BASE,cF=0.01,dl=0.01)]:
        print([(r,o['reg'],round(o['EPi'],6),round(o['check'],8)) for r in [0.035,0.05,0.08] for o in [solve(r,P)]])
    print(time.time()-t0)
