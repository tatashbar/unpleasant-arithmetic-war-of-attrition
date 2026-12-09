import numpy as np
from scipy.integrate import cumulative_trapezoid as ctz
def funcs(S,h,cF,rho,d,lam,dr,dg,Bmax=40,n=200001,psi=1.0):
    # delta=0; dr=r-rbar, dg=rbar-g ; returns b, JP(b*), JE(b*) for every b* on grid (sign functionals up to positive factors)
    b=np.linspace(1,Bmax,n); D=rho*b+d; x=1-S/b; xp=S/b**2
    q=lam*dr/D; nu=lam*(dg*b+d)/D**2
    fp=(2*S/b+q*b**2/(b-S))/(b-S); f=ctz(fp,b,initial=0); fr=ctz(nu*b**2/(b-S)**2,b,initial=0)
    ap=(psi+cF/D)/((psi-h)*(b-S)); a=ctz(ap,b,initial=0); al=ctz(b/(D**2*(b-S)),b,initial=0)*cF/(psi-h)
    Phi=fr+fp/ap*al
    w=np.exp(-f-a)*ap   # weight per db (common factor e^{f*} dropped)
    m0=ctz(w,b,initial=0); m1=ctz(w*Phi,b,initial=0)
    JP=Phi*m0-m1
    wx=w*x; n0=ctz(wx,b,initial=0); n1=ctz(wx*Phi,b,initial=0); t2=ctz(np.exp(-f-a)*xp*al,b,initial=0)
    JE=Phi*n0-n1+t2
    return b,JP,JE
def first_neg(b,J):
    i=np.where((J<0)&(b>1.01))[0]
    return b[i[0]] if len(i) else np.inf
if __name__=='__main__':
    for k in [1.0001,1.5,2,4,10]:
        h=1-1/k
        b,JP,JE=funcs(1e-6,h,1e-7,1.0,0.0,0.0,0.1,0.0)
        print(k, first_neg(b,JP), first_neg(b,JE))
