# Leading-order coefficient C at b*->b0 (zF->1): sign(dEPi/dr) -> sign(C), C=(alpha+R')(A2-A3)/(2b)+alpha*S/(2b^2)
import numpy as np
from scipy.integrate import quad
from model3 import solve
from cexM import params
def C(r,P):
    g,rbar,d,b,S,psi,h,cF,kap,om,mu,dl=[P[k] for k in ['g','rbar','d','b0','S','psi','h','cF','kap','om','mu','dl']]
    rho=r-g; omp=om+rbar-g; kw=kap*(2*omp-dl); D=rho*b+d; m=mu*(r-rbar)
    w=cF-psi*dl*(b-S); alpha=b*w/(D**2*(b-S)*(psi-h)); ap=(psi*D+w)/(D*(psi-h)*(b-S))
    q=m/(kw*D); nu=mu/(kw*D)-m*b/(kw*D**2)
    A1,A2,A3=2*S/b,q*b**2/(b-S),dl*(b-S)/D; fp=(A1+A2-A3)/(b-S); gam=nu*b**2/(b-S)**2+dl*b/D**2
    Rp=ap*gam/fp
    return (alpha+Rp)*(A2-A3)/(2*b)+alpha*S/(2*b**2), A2-A3, Rp/alpha
for seed in [659,336]:
    r,P,Mb=params(seed)
    Q2=P['psi']*P['dl']*((P['bbar']-P['S'])+2*(P['b0']-P['S'])); P=dict(P,cF=max(P['cF'],1.01*Q2))
    c,dA,ratio=C(r,P); print('seed',seed,'C=%.4g  A2-A3=%.4g  R\'/alpha=%.4g'%(c,dA,ratio))
    hs=1e-3*(r-P['rbar'])
    for zF in [P['zF'],0.99,0.999,0.9999]:
        Q=dict(P,zF=zF); o=solve(r,Q); a=solve(r+hs,Q); b=solve(r-hs,Q)
        dE=(a['EPi']-b['EPi'])/(2*hs)
        bstar=(Q['b0']+Q['d']/(r-Q['g']))*np.exp((r-Q['g'])*o['Ts'])-Q['d']/(r-Q['g'])
        eps=bstar-Q['b0']
        # leading-order prediction c_Pi zM e^{a(b*)} eps^2 C, with a(b*) the central bank's clock from b0 to b*
        rho=r-Q['g']; omp=Q['om']+Q['rbar']-Q['g']; cPi=(2*omp-Q['dl'])/(omp-Q['dl'])
        Db=lambda bb: rho*bb+Q['d']
        aS=quad(lambda bb:(Q['cF']+Q['psi']*(Db(bb)-Q['dl']*(bb-Q['S'])))/((Q['psi']-Q['h'])*(bb-Q['S'])*Db(bb)),Q['b0'],bstar,epsrel=1e-13)[0]
        pred=cPi*Q['zM']*np.exp(aS)*eps**2*c
        print('   zF=%.4f reg=%s dEPi/dr=%.4g  eps=b*-b0=%.3g  prediction c_Pi zM e^a(b*) eps^2 C=%.4g  ratio solver/prediction=%.4f'%(zF,o['reg'],dE,eps,pred,dE/pred))
    # flip point in mu
    from scipy.optimize import brentq
    def sgn(fr):
        Q=dict(P,mu=fr*Mb); return (solve(r+hs,Q)['EPi']-solve(r-hs,Q)['EPi'])/(2*hs)
    fr=brentq(sgn,P['mu']/Mb,1.0,xtol=1e-4); print('   sign flips at mu/Mbound = %.3f'%fr)
