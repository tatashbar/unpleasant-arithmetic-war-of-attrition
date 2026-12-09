# Interval certificate of the covariance inequality (Conjecture M' in these files) on boxes of (S, c, e, k) at delta = 0, mu = 0.
# u = (b-S)/(1-S), b = u - S(u-1), chi = ln u. With a positive factor dropped:
#   P du = D(b) exp(-(2+k) ln u - k c K) du,  D = b + c/(1+e/b) = b/zeta,   G = I_e / D,
#   K(u) = int_1^u du'/((b'+e)u'),  I_e(u) = int_1^u [1/((b'+e)u')] / (1+e/b') du'.
# Every function of (u, params) is enclosed in two ways and the two are intersected:
#   naive interval evaluation over the box, and the mean-value (centred) form f(mid) + grad f(box) . (box - mid),
#   with grad f(box) from forward-mode differentiation in interval arithmetic (class Dn).
# Integrals: Riemann enclosures; the value at u inside piece i is (cumulative sum to node i) + [0,1]*(piece term),
#   for values and for each gradient component (d/dp commutes with the integral).
# Certified per box: (a) G(u_a) < G(u_a2) (Lemma U => G increasing on [1,u_a] => J > 0 there);
#   (b) J > 0 on all pieces of [u_a, U_l] and J(U_r) < 0  => first zero U* in [U_l,U_r];
#   (c) F_lam(U) = int_1^U (chi-lam)(G - 2G(U)) P > 0 for U in [U_l,U_r]  (= Pi Cov_P(chi,G) at U*, any lam).
# Arithmetic: float64 intervals widened 4 ulps per operation, gamma_n bounds on sums; numpy log/exp assumed < 4 ulps.
import numpy as np, itertools, sys
from tm9_face import I, out, isum, EPS
def _I(x): return x if isinstance(x,I) else I(x)
def hull0(x): return I(np.minimum(x.lo,0),np.maximum(x.hi,0))
def inter(a,b): return I(np.maximum(a.lo,b.lo),np.minimum(a.hi,b.hi))
def ilog(x): assert np.all(x.lo>0); return I(*out(np.log(x.lo),np.log(x.hi)))
def iexp(x): return I(*out(np.exp(x.lo),np.exp(x.hi)))
def icum(x):     # node enclosures of partial sums (length n+1), rounding included
    n=x.lo.size; g=1.01*n*EPS/(1-n*EPS)
    cl=np.concatenate([[0.0],np.cumsum(x.lo)]); ch=np.concatenate([[0.0],np.cumsum(x.hi)])
    al=np.concatenate([[0.0],np.cumsum(np.abs(x.lo))]); ah=np.concatenate([[0.0],np.cumsum(np.abs(x.hi))])
    return I(*out(cl-g*al*(1+4*n*EPS),ch+g*ah*(1+4*n*EPS)))
NP=4
class Dn:   # value enclosure v (I) and gradient enclosures g[0..3] (I) w.r.t. (S,c,e,k)
    def __init__(s,v,g=None): s.v=_I(v); s.g=g if g is not None else [I(np.zeros_like(s.v.lo)) for _ in range(NP)]
    def __add__(s,o): o=_D(o); return Dn(s.v+o.v,[a+b for a,b in zip(s.g,o.g)])
    __radd__=__add__
    def __sub__(s,o): o=_D(o); return Dn(s.v-o.v,[a-b for a,b in zip(s.g,o.g)])
    def __rsub__(s,o): return _D(o)-s
    def __neg__(s): return Dn(-s.v,[-a for a in s.g])
    def __mul__(s,o): o=_D(o); return Dn(s.v*o.v,[s.v*b+o.v*a for a,b in zip(s.g,o.g)])
    __rmul__=__mul__
    def __truediv__(s,o):
        o=_D(o); q=s.v/o.v; return Dn(q,[(a-q*b)/o.v for a,b in zip(s.g,o.g)])
    def __rtruediv__(s,o): return _D(o)/s
    def __getitem__(s,k): return Dn(s.v[k],[a[k] for a in s.g])
    def sum(s): return Dn(s.v.sum(),[a.sum() for a in s.g])
def _D(o): return o if isinstance(o,Dn) else Dn(_I(o))
def _defer(name):
    f=getattr(I,name)
    def g(s,o):
        if isinstance(o,Dn): return NotImplemented
        return f(s,o)
    setattr(I,name,g)
for _n in ['__add__','__sub__','__mul__','__truediv__','__radd__','__rsub__','__rmul__','__rtruediv__']: _defer(_n)
def dlog(x): return Dn(ilog(x.v),[a/x.v for a in x.g]) if isinstance(x,Dn) else ilog(x)
def dexp(x):
    if not isinstance(x,Dn): return iexp(x)
    ev=iexp(x.v); return Dn(ev,[ev*a for a in x.g])
def dcum(x):  return Dn(icum(x.v),[icum(a) for a in x.g]) if isinstance(x,Dn) else icum(x)
def dh0(x):   return Dn(hull0(x.v),[hull0(a) for a in x.g]) if isinstance(x,Dn) else hull0(x)
def nodes_part(C,i0,i1):  # C node array (length n+1) -> entries i0..i1-1
    return C[slice(i0,i1)]
def model(S,c,e,k,nd):
    up=I(nd[:-1],nd[1:]); w=I(*out(nd[1:]-nd[:-1],nd[1:]-nd[:-1])); un=I(nd)
    bp=up-S*(up-1); bn=un-S*(un-1)
    kK=1/((bp+e)*up); Kc=dcum(w*kK); Ic=dcum(w*kK/(1+e/bp))
    Kp=Kc[slice(0,-1)]+dh0(w*kK); Ip=Ic[slice(0,-1)]+dh0(w*kK/(1+e/bp))   # value inside piece
    Dp=bp+c/(1+e/bp); Dnd=bn+c/(1+e/bn)
    P=Dp*dexp(-(2+k)*dlog(up)-k*c*Kp); G=Ip/Dp; Gn=Ic/Dnd
    return dict(up=up,w=w,P=P,G=G,Gn=Gn)
def outputs(S,c,e,k,nd,ja,ja2,jl,jr,lam):
    """all certified quantities, as functions of the parameters (I in point mode, Dn in box mode)"""
    m=model(S,c,e,k,nd); w,P,G,Gn,up=m['w'],m['P'],m['G'],m['Gn'],m['up']
    wP=w*P; wPG=wP*G; Pic=dcum(wP); PGc=dcum(wPG)
    sl=slice(ja,jl)
    PiL=Pic[sl]+dh0(wP[sl]); PGL=PGc[sl]+dh0(wPG[sl])
    Jleft=2*G[sl]*PiL-PGL                       # J(U), U in each piece of [u_ja, U_l]
    Jr=2*Gn[jr]*Pic[jr]-PGc[jr]
    dG=Gn[ja2]-Gn[ja]
    cl_=dlog(up)-lam; br=slice(jl,jr)
    a_=wPG*cl_; b_=wP*cl_; Ac=dcum(a_); Bc=dcum(b_)
    # F_lam(U) for U inside piece j of the bracket: (A to node j + part of piece j) - 2 G(U) (B to node j + part of piece j)
    Fbr=(Ac[br]+dh0(a_[br]))-2*G[br]*(Bc[br]+dh0(b_[br]))
    return dict(Jleft=Jleft,Jr=Jr,dG=dG,F=Fbr)
def mv(point,box,rad):
    """combine: f(box) in f(mid) + sum_i grad_i(box)*[-rad_i,rad_i], intersected with naive box value"""
    if isinstance(box,Dn):
        acc=_I(point)
        for gi,r in zip(box.g,rad):
            if r>0: acc=acc+gi*I(-r,r)
        return inter(acc,box.v)
    return _I(point)
def approx(S,c,e,k,N=30000):
    nd=np.exp(np.linspace(0,np.log(400+300/(1-S)),N+1)); u=nd; b=S+(1-S)*u
    from scipy.integrate import cumulative_trapezoid as ctz
    K=ctz(1/((b+e)*u),u,initial=0); Ie=ctz(b/((b+e)**2*u),u,initial=0); zi=1+c/(b+e)
    P=zi*b*np.exp(-(2+k)*np.log(u)-k*c*K); G=Ie/(b*zi)
    Pi=ctz(P,u,initial=0); J=2*G*Pi-ctz(P*G,u,initial=0)
    i=np.where((J<0)&(u>1.01))[0]
    if not len(i): return None
    i=i[0]; m=u<=u[i]; lam=np.trapezoid(P[m]*np.log(u[m]),u[m])/np.trapezoid(P[m],u[m])
    return u[i],lam,u[np.argmax(G[:i+1])]
def certify_box(box,N=15000,eps=5e-2):
    mids=[0.5*(l+r) for l,r in box]; rad=[(float(np.nextafter(max(r-m,m-l),np.inf)) if r>l else 0.0) for (l,r),m in zip(box,mids)]
    pts=[approx(*p) for p in itertools.product(*box)]; md=approx(*mids)
    if md is None or any(p is None for p in pts): return False,'nozero'
    Us=[p[0] for p in pts]+[md[0]]; lam=md[1]; upk=min(p[2] for p in pts+[md])
    lo=min(Us)*(1-eps); hi=max(Us)*(1+eps)
    nd=np.exp(np.linspace(0,np.log(hi*(1+eps)),N+1)); nd[0]=1.0
    jl=int(np.searchsorted(nd,lo))-1; jr=int(np.searchsorted(nd,hi))
    ja=int(np.searchsorted(nd,1+0.2*(upk-1))); ja2=int(np.searchsorted(nd,1+0.8*(upk-1)))
    if not ja2>ja: return False,'a-nodes'
    Pt=outputs(*[I(x) for x in mids],nd,ja,ja2,jl,jr,lam)
    seeds=[Dn(I(l,r),[I(1.0 if j==i else 0.0) for j in range(NP)]) for i,(l,r) in enumerate(box)]
    Bx=outputs(*seeds,nd,ja,ja2,jl,jr,lam)
    q={key:mv(Pt[key],Bx[key],rad) for key in Pt}
    if not q['dG'].lo>0: return False,'a'
    if not np.all(q['Jleft'].lo>0): return False,'b-left'
    if not q['Jr'].hi<0: return False,'b-right'
    F=q['F']; fmin=float(F.lo.min())
    return bool(fmin>0),fmin
def split(box,d):
    l,r=box[d]; m=0.5*(l+r); a=list(box); b=list(box); a[d]=(l,m); b[d]=(m,r); return tuple(a),tuple(b)
SCALE=[0.02,0.05,0.05,0.05]
def solve(box,depth=0,maxdepth=16,log=None):
    ok,info=certify_box(box)
    if not ok: ok,info=certify_box(box,eps=0.15)
    if ok:
        if log: print('OK',box,'%.3e'%info,file=log,flush=True)
        return [(box,info)]
    if depth>=maxdepth: raise RuntimeError('FAIL %s %s'%(box,info))
    rel=[(box[d][1]-box[d][0])/SCALE[d]*(1 if d==0 else 1/(1+box[d][0]/(1 if d!=3 else 1))) for d in range(4)]
    d=int(np.argmax(rel)); a,b=split(box,d)
    return solve(a,depth+1,maxdepth,log)+solve(b,depth+1,maxdepth,log)

# ---- Direct certificate theta_E > B_t on a box (no M' needed there) ----
def j_outputs(S,c,e,k,nd,ja,ja2,jt):
    m=model(S,c,e,k,nd); w,P,G,Gn=m['w'],m['P'],m['G'],m['Gn']
    wP=w*P; wPG=wP*G; Pic=dcum(wP); PGc=dcum(wPG); sl=slice(ja,jt)
    Jleft=2*G[sl]*(Pic[sl]+dh0(wP[sl]))-(PGc[sl]+dh0(wPG[sl]))
    return dict(Jleft=Jleft,dG=Gn[ja2]-Gn[ja])
def certify_direct(box,Bt=9.6632,N=15000):
    """certify J_E(U) > 0 for all U in (1, U_t], U_t = (Bt - S)/(1 - S) at the largest S of the box;
       hence the first zero theta_E > Bt for every parameter point in the box."""
    mids=[0.5*(l+r) for l,r in box]; rad=[(float(np.nextafter(max(r-m,m-l),np.inf)) if r>l else 0.0) for (l,r),m in zip(box,mids)]
    Ut=(Bt-box[0][0])/(1-box[0][0]) if False else (Bt-box[0][1])/(1-box[0][1])
    Ut=max(Ut,(Bt-box[0][0])/(1-box[0][0]))
    pk=[approx(*p) for p in itertools.product(*box)]
    upk=min([p[2] for p in pk if p is not None]+[Ut])
    nd=np.exp(np.linspace(0,np.log(Ut*1.0001),N+1)); nd[0]=1.0
    jt=N
    ja=int(np.searchsorted(nd,1+0.2*(upk-1))); ja2=int(np.searchsorted(nd,1+0.8*(upk-1)))
    if not ja2>ja: return False,'a-nodes'
    Pt=j_outputs(*[I(x) for x in mids],nd,ja,ja2,jt)
    seeds=[Dn(I(l,r),[I(1.0 if j==i else 0.0) for j in range(NP)]) for i,(l,r) in enumerate(box)]
    Bx=j_outputs(*seeds,nd,ja,ja2,jt)
    q={key:mv(Pt[key],Bx[key],rad) for key in Pt}
    if not q['dG'].lo>0: return False,'a'
    jm=float(q['Jleft'].lo.min())
    return bool(jm>0),jm
def solve_direct(box,depth=0,maxdepth=14,Bt=9.6632):
    ok,info=certify_direct(box,Bt)
    if ok: return [(box,info)]
    if depth>=maxdepth: raise RuntimeError('FAIL %s %s'%(box,info))
    rel=[(box[d][1]-box[d][0])/SCALE[d]*(1 if d==0 else 1/(1+box[d][0])) for d in range(4)]
    d=int(np.argmax(rel)); a,b=split(box,d)
    return solve_direct(a,depth+1,maxdepth,Bt)+solve_direct(b,depth+1,maxdepth,Bt)
