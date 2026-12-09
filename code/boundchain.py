# Check analytic chain: Y >= Ylb, Z <= Zub, Ylb >= Zub  on [b0, min(bbar,b_R)]
# Y = e^{a+f} P with P = int_{b0}^{b} e^{-a-f}(x f' - x') db > 0.  When e^{a+f} overflows in double precision, the
# draw is evaluated in logs: ln Y = (a+f) + ln P, the test Y(1+1e-6) < Ylb becomes ln Y + ln(1+1e-6) < ln Ylb, and
# (Y-Z)/Y = 1 - Z e^{-ln Y}.  Draws in which a quantity is still not finite are counted separately as not evaluated.
import numpy as np, random
from scipy.integrate import cumulative_trapezoid as ctz
random.seed(21); N=3000; bad=[0,0,0]; worst=9; npass=nfail=nnot=nlog=0
for it in range(N):
    S=random.uniform(0.05,0.97); b0=1.0; bbar=random.uniform(1.02,5.0)
    g=random.uniform(0,0.03); rbar=g+random.uniform(0,0.03); r=rbar+random.uniform(0.001,0.2)
    d=random.choice([0.0,random.uniform(0,0.05),random.uniform(0,0.3)])
    lam=10**random.uniform(-3,3); k=random.uniform(1,12); rho=r-g
    bR=np.inf if d<=rho*S else 2*S*d/(d-rho*S)
    top=min(bbar,bR)
    if top<=b0+1e-3: continue
    b=np.linspace(b0,top,20001)
    q=lam*(r-rbar)/(rho*b+d); nu=lam*((rbar-g)*b+d)/(rho*b+d)**2
    fp=2*S/(b*(b-S))+q*b**2/(b-S)**2; ap=k/(b-S)
    f=ctz(fp,b,initial=0); a=ctz(ap,b,initial=0)
    frp=nu*b**2/(b-S)**2; fr=ctz(frp,b,initial=0)
    D=(b-S)*fp; Dp=np.gradient(D,b)
    x=1-S/b; xp=S/b**2
    with np.errstate(over='ignore',invalid='ignore'):
        P=ctz(np.exp(-a-f)*(x*fp-xp),b,initial=0); Y=np.exp(a+f)*P
    L=frp[1:]/fr[1:]-Dp[1:]/D[1:]; Z=xp[1:]/L
    Ylb=S*(b-S)*(b-b0)*(b+b0-2*S)/(2*b**2*(b0-S)**2)
    Zub=S*(b-S)*(b-b0)/(b**2*(b0-S))
    sl=slice(50,None)
    with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
        if np.isfinite(Y).all():
            R=((Y[1:]-Z)/Y[1:])[sl]
            t1=((Y-Ylb)[1:][sl]< -1e-6*Y[1:][sl]).any(); okY=np.isfinite(Y[1:][sl]).all()
        else:
            nlog+=1; lY=(a+f)[1:]+np.log(P[1:])
            R=(1-Z*np.exp(-lY))[sl]
            t1=((lY+np.log1p(1e-6))[sl]<np.log(Ylb[1:])[sl]).any(); okY=np.isfinite(lY[sl]).all()
    if not (okY and np.isfinite(Z[sl]).all() and np.isfinite(Dp[50:-5]).all() and np.isfinite(R).all()):
        nnot+=1; continue
    t0=(Dp[50:-5]>1e-9).any(); t2=((Zub[1:]-Z)[sl]< -1e-6*Zub[1:][sl]).any()
    bad[0]+=t0; bad[1]+=t1; bad[2]+=t2
    if t0 or t1 or t2: nfail+=1
    else: npass+=1
    worst=min(worst,R.min())
print('Dp>0:',bad[0],' Y<Ylb:',bad[1],' Z>Zub:',bad[2],' min (Y-Z)/Y:',worst)
print('draws checked:',npass+nfail+nnot,' pass:',npass,' fail:',nfail,' not evaluated (non-finite values):',nnot,
      ' (draws evaluated in logs because e^{a+f} overflows:',nlog,')')
