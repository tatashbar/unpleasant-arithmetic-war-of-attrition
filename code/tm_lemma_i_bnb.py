# Computer-assisted proof (rigorous up to floating-point rounding: monotone box bounds + upper Riemann sums) of Lemma (i): sup lam0*(1+m) < 1 over the TM region b>3S, y<=sqrt3-1, eta in [0,1], b0=1.
# lam0 = int_{1/b}^{1} (eta+(1-eta)u)^(-2) * b u/(b u - S) du ;  m = min(eta(b-S)/b, (b-3S)/b).
# On a box, a valid upper bound uses: lower limit 1/b_max; b u/(b u-S) <= its value at (b_min, S_max) [decreasing in b, increasing in S];
# (eta+(1-eta)u)^(-2) <= value at eta_min [decreasing in eta since u<=1]; m <= value at (eta_max, b_max, S_min) clipped at >=0.
import numpy as np
from scipy.integrate import quad
YM=np.sqrt(3)-1; SMAX=0.47
def ub(S1,S2,y1,y2,e1,e2):
    bmin=1+y1*(1-S2); bmax=1+y2*(1-S1)
    if bmax<=3*S1: return 0.0                     # box lies where b<=3S (case already proved)
    if bmin*(1/bmax)<=S2: return np.inf
    # the integrand is decreasing in u (both factors are), so the left-endpoint Riemann sum is an upper bound
    N=4000; u=np.linspace(1/bmax,1,N+1)[:-1]; h=(1-1/bmax)/N
    I=h*np.sum((e1+(1-e1)*u)**-2*bmin*u/(bmin*u-S2))
    m=max(0.0,min(e2*(bmax-S1)/bmax,(bmax-3*S1)/bmax))
    return I*(1+m)*(1+1e-12)
boxes=[(0.0,SMAX,0.0,YM,0.0,1.0)]; done=0; worst=0; n=0
while boxes:
    bx=boxes.pop(); n+=1
    v=ub(*bx)
    if v<1-1e-3: done+=1; worst=max(worst,v); continue
    S1,S2,y1,y2,e1,e2=bx
    if max(S2-S1,y2-y1,e2-e1)<1e-5: print('FAILED box',bx,v); break
    # split the dimension with largest width (scaled)
    wS,wy,we=(S2-S1)/SMAX,(y2-y1)/YM,(e2-e1)
    if wS>=wy and wS>=we: mid=(S1+S2)/2; boxes+= [(S1,mid,y1,y2,e1,e2),(mid,S2,y1,y2,e1,e2)]
    elif wy>=we: mid=(y1+y2)/2; boxes+= [(S1,S2,y1,mid,e1,e2),(S1,S2,mid,y2,e1,e2)]
    else: mid=(e1+e2)/2; boxes+= [(S1,S2,y1,y2,e1,mid),(S1,S2,y1,y2,mid,e2)]
else:
    print('Lemma (i) verified: boxes certified',done,' evaluations',n,' largest box bound %.4f'%worst)
