# Rigorous check of the covariance inequality (called Conjecture M' in these files) on the face c = e = 0, k = 1 (the limit family), S in [0, Smax].
# Variables: u = (b-S)/(1-S) >= 1, a = 1-1/u, b = S+(1-S)u. In u, the EPi weight is p(u) = b/u^3 (a positive factor
# 1/(1-S) dropped), G = I/b with I = -ln(1-S a)/S = sum_{n>=1} S^{n-1} a^n / n, chi = ln((b-S)/(1-S)) = ln u.
# J(U) = 2 G(U) Pi(U) - int_1^U p G du,  Pi(U) = int_1^U p du;  first zero U* <-> theta_E.
# At U*, Pi*Cov_P(chi,G) = int_1^U* (chi - lam)(G - 2 G(U*)) p du  for ANY constant lam (since J(U*) = 0).
# We certify, for each S-interval s: (i) J(Ul) > 0 > J(Ur) for all S in s (so U* in [Ul,Ur] by Prop X, single crossing),
# (ii) F_lam(U) = int_1^U (chi-lam)(G-2G(U)) p du > 0 for all U in [Ul,Ur], S in s.
# Integrals are enclosed by Riemann sums of interval enclosures on each piece (sum of width x range).
# Arithmetic: numpy float64 intervals, every result widened outward by 4 ulps (IEEE + - * / are correctly rounded;
# numpy log is assumed accurate to < 4 ulps (an assumption on the platform; see the paper); no pow is used: powers are repeated
# interval products). Every long sum is widened by gamma_n * sum|x_i| (Higham), which encloses its rounding error.
import numpy as np, sys
UL=4
def out(lo,hi):
    for _ in range(UL): lo=np.nextafter(lo,-np.inf); hi=np.nextafter(hi,np.inf)
    return lo,hi
class I:
    def __init__(s,lo,hi=None):
        lo=np.asarray(lo,float); hi=lo if hi is None else np.asarray(hi,float); s.lo,s.hi=lo,hi
    def __add__(s,o): o=_c(o); return I(*out(s.lo+o.lo,s.hi+o.hi))
    __radd__=__add__
    def __sub__(s,o): o=_c(o); return I(*out(s.lo-o.hi,s.hi-o.lo))
    def __rsub__(s,o): return _c(o)-s
    def __neg__(s): return I(-s.hi,-s.lo)
    def __mul__(s,o):
        o=_c(o); c=np.stack([s.lo*o.lo,s.lo*o.hi,s.hi*o.lo,s.hi*o.hi]); return I(*out(c.min(0),c.max(0)))
    __rmul__=__mul__
    def __truediv__(s,o):
        o=_c(o); assert np.all(o.lo>0); return s*I(*out(1/o.hi,1/o.lo))
    def __rtruediv__(s,o): return _c(o)/s
    def sum(s): return I(*isum(s.lo,s.hi))
    def __getitem__(s,k): return I(s.lo[k],s.hi[k])
EPS=2.0**-53
def _gamma_bound(x):
    # rigorous bound on |fl(sum x) - sum x| for any summation order: gamma_n * sum|x_i|, gamma_n = n eps/(1 - n eps)
    # (Higham, Accuracy and Stability, Thm 4.3/(4.4)); computed with a 1.01 safety factor and itself rounded up.
    x=np.ravel(x); n=x.size
    if n<=1: return 0.0
    g=n*EPS/(1-n*EPS)
    m=np.sum(np.abs(x)); m=m*(1+(n+1)*EPS/(1-(n+1)*EPS))   # upper bound on the exact sum of |x_i|
    return float(np.nextafter(1.01*g*m,np.inf))
def isum(lo,hi):
    sl=np.sum(lo); sh=np.sum(hi)
    return out(sl-_gamma_bound(lo),sh+_gamma_bound(hi))
def _c(o): return o if isinstance(o,I) else I(o)
def ilog(x): assert np.all(x.lo>0); return I(*out(np.log(x.lo),np.log(x.hi)))
def ipow(x,n):  # x >= 0; repeated interval multiplication only (no pow call)
    assert np.all(x.lo>=0); r=I(np.ones_like(x.lo))
    for _ in range(n): r=r*x
    return r
def hull(*xs): return I(np.minimum.reduce([x.lo for x in xs]),np.maximum.reduce([x.hi for x in xs]))
NSER=40
def Gfun(u,S):   # u, S intervals (broadcast); returns G = I/b
    a=1-1/u; a=I(np.maximum(a.lo,0),a.hi); b=S+(1-S)*u   # a >= 0 exactly since u >= 1
    if S.hi<=0.25:
        acc=I(np.zeros_like(a.lo)); Sp=I(1.0); ap=a
        for n in range(1,NSER+1): acc=acc+Sp*ap/n; Sp=Sp*S; ap=ap*a     # Sp = S^(n-1), ap = a^n
        t=Sp/(NSER*(1-S))                                                  # Sp = S^NSER here; t bounds the remainder of the series (a <= 1)
        acc=acc+I(np.zeros_like(a.lo),np.broadcast_to(t.hi,a.lo.shape))
        Iv=acc
    else:
        Iv=-ilog(1-S*a)/S
    return Iv/b, b
def pieces(Umax,N):
    nodes=np.exp(np.linspace(0,np.log(Umax),N+1)); nodes[0]=1.0; nodes[-1]=Umax
    return nodes
def J_at(S,nodes,j):    # J(U) at U = nodes[j], S interval; enclosure
    u=I(nodes[:j],nodes[1:j+1]); w=I(*out(nodes[1:j+1]-nodes[:j],nodes[1:j+1]-nodes[:j]))
    G,b=Gfun(u,S); p=b/ipow(u,3)
    Pi=(w*p).sum(); PG=(w*p*G).sum()
    GU,_=Gfun(I(nodes[j]),S)
    return 2*GU*Pi-PG
def F_box(S,nodes,jl,jr,lam):   # enclosure of F_lam(U) over U in [nodes[jl],nodes[jr]]
    u=I(nodes[:jr],nodes[1:jr+1]); w=I(*out(nodes[1:jr+1]-nodes[:jr],nodes[1:jr+1]-nodes[:jr]))
    G,b=Gfun(u,S); p=b/ipow(u,3); chi=ilog(u)-lam
    GU,_=Gfun(I(nodes[jl],nodes[jr]),S)
    body=(w*chi*(G-2*GU)*p)
    main=body[slice(0,jl)].sum()
    tail=body[slice(jl,jr)]; tl,_=isum(np.minimum(tail.lo,0),np.minimum(tail.lo,0)); _,th=isum(np.maximum(tail.hi,0),np.maximum(tail.hi,0))
    return main+I(tl,th)
def approx(S,N=200000):   # non-rigorous: U*, lam = E_P[chi]
    nodes=pieces(400+300/(1-S),N); u=nodes; a=1-1/u; b=S+(1-S)*u
    Iv=-np.log1p(-S*a)/S if S>0 else a; G=Iv/b; p=b/u**3
    from scipy.integrate import cumulative_trapezoid as ctz
    Pi=ctz(p,u,initial=0); J=2*G*Pi-ctz(p*G,u,initial=0)
    i=np.where((J<0)&(u>1.01))[0][0]; U=u[i]; m=u<=U
    lam=np.trapezoid(p[m]*np.log(u[m]),u[m])/np.trapezoid(p[m],u[m]); return U,lam
def certify(sl,sr,N=40000,eps=3e-3,depth=0):
    S=I(sl,sr); Um,lam=approx(0.5*(sl+sr)); U1,_=approx(sl); U2,_=approx(sr)
    lo=min(U1,U2,Um)*(1-eps); hi=max(U1,U2,Um)*(1+eps)
    nodes=pieces(hi*(1+eps),N)
    jl=int(np.searchsorted(nodes,lo))-1; jr=int(np.searchsorted(nodes,hi))
    Jl=J_at(S,nodes,jl); Jr=J_at(S,nodes,jr)
    ok=Jl.lo>0 and Jr.hi<0
    F=F_box(S,nodes,jl,jr,lam) if ok else None
    if ok and F.lo>0: return [(sl,sr,float(F.lo),Um)]
    if depth>=8: print('FAIL at',sl,sr,'J',(float(Jl.lo),float(Jr.hi)),'F',None if F is None else float(F.lo)); sys.exit(1)
    m=0.5*(sl+sr); return certify(sl,m,N,eps,depth+1)+certify(m,sr,N,eps,depth+1)
def _job(lr):
    return certify(*lr)
if __name__=='__main__':
    from multiprocessing import Pool
    Smax=float(sys.argv[1]) if len(sys.argv)>1 else 0.99
    if len(sys.argv)>2:   # extension: S in [Smin, Smax], geometric in 1-S
        Smin=float(sys.argv[2]); edges=1-np.geomspace(1-Smin,1-Smax,int(sys.argv[3]) if len(sys.argv)>3 else 200)
    else:
        Smin=0.0; edges=np.r_[np.linspace(0,0.5,101),1-np.geomspace(0.5,1-Smax,301)[1:]]
    jobs=list(zip(edges[:-1],edges[1:])); res=[]
    with Pool(4) as pool:
        for i,r in enumerate(pool.imap(_job,jobs)):
            res+=r; print('%d/%d S<=%.5f pieces %d minF %.3e'%(i+1,len(jobs),jobs[i][1],len(r),min(x[2] for x in r)),flush=True)
    print('S in [%g,%g]: %d intervals certified; min lower bound of Pi*Cov_P(ln u, G) = %.3e'%(Smin,Smax,len(res),min(x[2] for x in res)))
    print('CERTIFIED')
