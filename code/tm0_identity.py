# Check the TM identity (proofs for Section 7, delta=0) in b-space on random draws: LHS = ∫W[Φ*-Φ]X du + ∫W X' α du  vs
# RHS = ∫W[fr*-fr]X du + h*∫WX du + e^{-A*}α*X* + ∫W X (α-α_u) du.   (du = a' db)
import numpy as np, random
from scipy.integrate import cumulative_trapezoid as ctz
random.seed(3); worst=0
for it in range(200):
    S=random.uniform(0.05,0.9); h=random.uniform(0.05,0.95); psi=1; g=0.01; rbar=g+random.uniform(0,0.02); r=rbar+random.uniform(0.01,0.2)
    d=random.uniform(0,0.1); lam=10**random.uniform(-2,1); cF=10**random.uniform(-3,0); rho=r-g; Bs=random.uniform(1.2,6)
    b=np.linspace(1,Bs,200001); D=rho*b+d; x=1-S/b; xp=S/b**2
    q=lam*(r-rbar)/D; nu=lam*((rbar-g)*b+d)/D**2
    fp=(2*S/b+q*b**2/(b-S))/(b-S); f=ctz(fp,b,initial=0); fr=ctz(nu*b**2/(b-S)**2,b,initial=0)
    ap=(psi+cF/D)/((psi-h)*(b-S)); a=ctz(ap,b,initial=0); al=ctz(b/(D**2*(b-S)),b,initial=0)*cF/(psi-h)
    W=np.exp(f[-1]-f-a); hh=fp/ap*al; Phi=fr+hh; alu=cF*b/(D*(psi*D+cF))
    I=lambda y: np.trapezoid(y*ap,b)
    lhs=I(W*(Phi[-1]-Phi)*x)+I(W*(xp/ap)*al)
    rhs=I(W*(fr[-1]-fr)*x)+hh[-1]*I(W*x)+np.exp(-a[-1])*al[-1]*x[-1]+I(W*x*(al-alu))
    worst=max(worst,abs(lhs-rhs)/max(abs(lhs),1e-12))
print('max relative mismatch of the identity over 200 draws: %.2e'%worst)
