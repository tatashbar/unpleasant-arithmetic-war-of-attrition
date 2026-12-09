# k-free "half-max" certificate.  In b-variables (positive constant factors dropped):
#   G(b) = Ihat(b) * (b+e) / (b (b+e+c)),   Ihat(b) = int_1^b beta / ((beta+e)^2 (beta-S)) dbeta.
# Lemma U1/2: if 2 G(B_t) - G(b) >= 0 for all b in [1, B_t], then J_E > 0 on (1, B_t] for every k >= 1, every weight,
# so theta_E > B_t.   Lemma C: G(B)/G(b) is increasing in c for b < B, so the condition at c implies it at all c' >= c.
# Two forms: 'e' (e given directly) and 't' (e = 1/t, t in [0, t0]; Ihat scaled by e^2, smooth at t = 0):
#   G_t(b) = It(b) (b t + 1) / (b (b t + 1 + c t)),  It(b) = int_1^b beta / ((beta t + 1)^2 (beta - S)) dbeta.
# Certified per (S, e-or-t) box at a fixed c: 2 G(B_t).lo - max over pieces of G(b).hi > 0.
import numpy as np, sys
from tm9_face import I, out, isum, EPS
from tm10_box import icum
BT=9.6632
def certify(Sb,xb,c,form,N=2000):
    S=I(*Sb); x=I(*xb); nd=np.exp(np.linspace(0,np.log(BT),N+1)); nd[0]=1.0; nd[-1]=BT
    bp=I(nd[:-1],nd[1:]); w=I(*out(nd[1:]-nd[:-1],nd[1:]-nd[:-1])); bn=I(nd[1:])
    if form=='e':
        f=bp/((bp+x)*(bp+x)*(bp-S)); fac=lambda b:(b+x)/(b*(b+x+c))
    else:
        f=bp/((bp*x+1)*(bp*x+1)*(bp-S)); fac=lambda b:(b*x+1)/(b*(b*x+1+c*x))
    Ic=icum(w*f)                         # enclosures of Ihat at nodes 0..N
    Iup=I(np.zeros(N),Ic.hi[1:])         # Ihat(b) for b in piece j lies in [0, Ihat(node j+1)]
    Gup=(Iup*fac(bp)).hi
    GT=Ic[N]*fac(I(BT))
    m=2*GT.lo-Gup.max()
    return bool(m>0),float(m)
def solve(Sb,xb,c,form,depth=0,maxd=22,acc=None):
    ok,m=certify(Sb,xb,c,form)
    if ok: acc.append((Sb,xb,m)); return
    if depth>=maxd: raise RuntimeError('FAIL S=%s x=%s c=%s %s m=%g'%(Sb,xb,c,form,m))
    # split the wider (relative) side
    rs=(Sb[1]-Sb[0])/0.05; rx=(xb[1]-xb[0])/(0.05*(1+xb[0]) if form=='e' else 0.01)
    if rs>=rx:
        mS=0.5*(Sb[0]+Sb[1]); solve((Sb[0],mS),xb,c,form,depth+1,maxd,acc); solve((mS,Sb[1]),xb,c,form,depth+1,maxd,acc)
    else:
        mx=0.5*(xb[0]+xb[1]); solve(Sb,(xb[0],mx),c,form,depth+1,maxd,acc); solve(Sb,(mx,xb[1]),c,form,depth+1,maxd,acc)
if __name__=='__main__':
    Smax=float(sys.argv[1]); c0=float(sys.argv[2]); e0=float(sys.argv[3])
    import time; t0=time.time()
    A=[]; solve((0.0,Smax),(0.0,1/e0),0.0,'t',acc=A)
    print('part 1: c = 0, e >= %g (t in [0,%g]), S in [0,%g]: %d boxes, min margin %.3e'%(e0,1/e0,Smax,len(A),min(a[2] for a in A)),flush=True)
    B=[]; solve((0.0,Smax),(0.0,e0),c0,'e',acc=B)
    print('part 2: c = %g, e in [0,%g], S in [0,%g]: %d boxes, min margin %.3e'%(c0,e0,Smax,len(B),min(a[2] for a in B)),flush=True)
    print('CERTIFIED  %.1f s'%(time.time()-t0))
