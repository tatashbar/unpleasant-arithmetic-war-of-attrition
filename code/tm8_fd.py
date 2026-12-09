# FD checks of the c-step and k-step formulas with the corrected weight.
import numpy as np, random
from tm8_reduction import fam, zero
def JEat(S,c,e,k,B):
    b,K,G,y,P,_=fam(S,c,e,k); m=b<=B; x=b[m]
    return 2*np.interp(B,b,G)*np.trapezoid(P[m],x)-np.trapezoid(P[m]*G[m],x)
random.seed(5); rc=[]; rk=[]
for it in range(120):
    S=random.uniform(0.02,0.9); c=10**random.uniform(-3,1); e=random.choice([0,10**random.uniform(-3,0.5)]); k=random.choice([1.0,random.uniform(1,4)])
    z=zero(S,c,e,k)
    if z is None: continue
    B,(b,K,G,y,P,JE,i)=z; m=b<=B; x=b[m]; Pi=np.trapezoid(P[m],x); E=lambda v:np.trapezoid(P[m]*v[m],x)/Pi
    GB=np.interp(B,b,G); psi=np.log(b-S)+c*K
    fc=Pi*(2*GB*(E(y)-np.interp(B,b,y))+k*(E(K*G)-E(K)*E(G)))
    fk=Pi*(E(psi*G)-E(psi)*E(G))
    h=1e-4*c; dc=(JEat(S,c+h,e,k,B)-JEat(S,c-h,e,k,B))/(2*h)
    h=1e-4; dk=(JEat(S,c,e,k+h,B)-JEat(S,c,e,k-h,B))/(2*h)
    rc.append(abs(dc-fc)/abs(fc)); rk.append(abs(dk-fk)/abs(fk))
    if len(rc)>=40: break
print(len(rc),'zeros; c-step max rel err %.1e; k-step max rel err %.1e'%(max(rc),max(rk)))
