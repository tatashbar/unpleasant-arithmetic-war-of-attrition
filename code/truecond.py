# Exact TFa condition for dE/dr>0 (benchmark): for every end point b*:
#   I(b*) = int_{b0}^{b*} w(b) [R(b*)(1-theta(b)) - R(b)] f'(b) db >= 0,
#   w = exp(-a(b)-f(b)) * x(b),  theta = Pi'/(f' Pi) = S/(b(b-S) f'),  a = k ln((b-S)/(b0-S))
import numpy as np, random, sys
from scipy.integrate import cumulative_trapezoid as ctz
random.seed(int(sys.argv[1]) if len(sys.argv)>1 else 7)
N=3000; fail=0; worst=np.inf; ex=[]
for it in range(N):
    S=random.uniform(0.1,0.95); b0=1.0; bbar=random.uniform(1.05,4.0)
    g=random.uniform(0,0.03); rbar=g+random.uniform(0,0.03); r=rbar+random.uniform(0.001,0.15)
    d=random.choice([random.uniform(0,0.05),random.uniform(0,0.3)])
    lam=10**random.uniform(-2,3); k=random.uniform(1,10); rho=r-g
    b=np.linspace(b0,bbar,20001)
    q=lam*(r-rbar)/(rho*b+d); nu=lam*((rbar-g)*b+d)/(rho*b+d)**2
    fp=2*S/(b*(b-S))+q*b**2/(b-S)**2
    f=ctz(fp,b,initial=0); fr=ctz(nu*b**2/(b-S)**2,b,initial=0)
    R=k*fr/((b-S)*fp); a=k*np.log((b-S)/(b0-S)); x=1-S/b
    th=S/(b*(b-S)*fp); w=np.exp(-a-f)*x*fp
    A1=ctz(w*(1-th),b,initial=0); A2=ctz(w*R,b,initial=0)
    I=R*A1-A2; scale=R*ctz(w,b,initial=0)+1e-300
    rel=(I[1:]/scale[1:])
    mn=rel.min(); worst=min(worst,mn)
    if mn<-1e-9: fail+=1; ex.append((round(S,3),round(d,3),round(rho,4),round(lam,3),round(k,2),round(bbar,2),float(b[1:][np.argmin(rel)]),mn))
print('true-condition failures',fail,'of',N,'worst rel',worst)
for e in ex[:8]: print(e)
