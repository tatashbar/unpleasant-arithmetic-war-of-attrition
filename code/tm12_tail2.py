# Lemma T certificate, mean-value form.  Same quantities as tm12_tail.py (b-variables):
#   Q(k) >= int_1^{b_a} P (2 g_t - G) db - sum over pieces of [upper bound of piece integral of P (G - 2 g_t)]^+ ,
#   since (x)^+ >= x on [1, b_a] and the positive part of a piece enclosure bounds the piece integral of (.)^+.
# Every piece quantity is enclosed twice (naive interval over the box, and the mean-value form with interval
# gradients in (S, c, e) from tm10_box.Dn) and the two are intersected.  k is fixed per run.
import numpy as np, sys, time
from tm9_face import I, out
from tm10_box import Dn, dcum, dh0, dlog, dexp, mv, NP
BT=9.6632; NPC=1500
ND=np.exp(np.linspace(0,np.log(BT),NPC+1)); ND[0]=1.0; ND[-1]=BT
def approx(S,c,e,N=4000):
    b=1+np.expm1(np.linspace(0,np.log(BT),N+1))
    from scipy.integrate import cumulative_trapezoid as ctz
    Ie=ctz(b/((b+e)**2*(b-S)),b,initial=0); G=Ie*(b+e)/(b*(b+e+c))
    ip=int(np.argmax(G)); gt=G[-1]
    if 2*gt>=G[ip]: return b[ip]            # half-max holds: N = 0, any b_a below the peak will do
    return b[int(np.argmax(G>=2*gt))]
def quantities(S,c,e,k,ja,ja2):
    nd=ND; N=NPC
    bp=I(nd[:-1],nd[1:]); w=I(*out(nd[1:]-nd[:-1],nd[1:]-nd[:-1])); bn=I(nd)
    f=w*bp/((bp+e)*(bp+e)*(bp-S)); Ic=dcum(f); Ip=Ic[slice(0,-1)]+dh0(f)
    G=Ip*(bp+e)/(bp*(bp+e+c))
    Gn=Ic*(bn+e)/(bn*(bn+e+c)); gt=Gn[N]
    kk=w/((bp+e)*(bp-S)); Kc=dcum(kk); Kp=Kc[slice(0,-1)]+dh0(kk)
    up=(bp-S)/(1-S); Dp=bp*(bp+e+c)/(bp+e)
    P=Dp*dexp(-(2+k)*dlog(up)-k*c*Kp)
    a=(w*P*(2*gt-G))[slice(0,ja)].sum()
    n=w*P*(G-2*gt)
    return dict(A=a,Npc=n,dG=Gn[ja2]-Gn[ja])
def certify(Sb,cb,eb,k):
    box=[Sb,cb,eb]; mids=[0.5*(l+r) for l,r in box]; rad=[(float(np.nextafter(max(r-m,m-l),np.inf)) if r>l else 0.0) for (l,r),m in zip(box,mids)]+[0.0]
    bb=min([approx(*p) for p in [mids,[Sb[0],cb[0],eb[0]],[Sb[1],cb[0],eb[0]]]]+[BT])
    ja=int(np.searchsorted(ND,1+0.6*(bb-1))); ja2=int(np.searchsorted(ND,1+0.9*(bb-1)))
    ja=max(1,min(ja,NPC-1)); ja2=min(max(ja2,ja+1),NPC)
    Pt=quantities(*[I(x) for x in mids],k,ja,ja2)
    seeds=[Dn(I(l,r),[I(1.0 if j==i else 0.0) for j in range(NP)]) for i,(l,r) in enumerate(box)]
    Bx=quantities(*seeds,k,ja,ja2)
    q={key:mv(Pt[key],Bx[key],rad) for key in Pt}
    if not q['dG'].lo>0: return False,'a'
    Nup=np.maximum(q['Npc'].hi,0); from tm9_face import isum
    _,nh=isum(Nup,Nup)
    m=q['A'].lo-nh
    return bool(m>0),float(m)
SC=[0.05,0.1,0.1]
def solve(box,k,depth=0,maxd=24,acc=None):
    ok,m=certify(*box,k)
    if ok: acc.append((box,m)); return
    if depth>=maxd: raise RuntimeError('FAIL %s k=%g %s'%(box,k,m))
    rel=[(box[d][1]-box[d][0])/(SC[d]*(1+box[d][0] if d else 1)) for d in range(3)]
    d=int(np.argmax(rel)); l,r=box[d]; mm=0.5*(l+r)
    a=list(box); b=list(box); a[d]=(l,mm); b[d]=(mm,r)
    solve(tuple(a),k,depth+1,maxd,acc); solve(tuple(b),k,depth+1,maxd,acc)
def run(job):
    box,k=job; acc=[]; t=time.time(); solve(box,k,acc=acc); return box,k,acc,time.time()-t
if __name__=='__main__':
    from multiprocessing import Pool
    t0=time.time(); Smax=float(sys.argv[1]) if len(sys.argv)>1 else 0.9
    Sg=np.linspace(0,Smax,10); jobs=[]
    for s0,s1 in zip(Sg[:-1],Sg[1:]): jobs.append((((s0,s1),(0,0.5),(0,0.5)),1.5))
    for s0,s1 in zip(Sg[:-1],Sg[1:]):
        for cb in [(0,0.5),(0.5,1),(1,2),(2,3.5),(3.5,5)]:
            for eb in [(0,0.5),(0.5,1),(1,2),(2,4),(4,7),(7,10)]:
                if cb==(0,0.5) and eb==(0,0.5): continue
                jobs.append((((s0,s1),cb,eb),1.0))
    tot=0; mins={1.0:1e9,1.5:1e9}
    with Pool(4) as pool:
        for box,k,acc,dt in pool.imap_unordered(run,jobs,chunksize=1):
            tot+=len(acc); mm=min(a[1] for a in acc); mins[k]=min(mins[k],mm)
            print('OK',box,'k=%g'%k,len(acc),'leaves  min %.3e  %.0fs'%(mm,dt),flush=True)
    print('ALL %d jobs, %d leaves; min certified Q: k=1.5 %.3e, k=1 %.3e; CERTIFIED %.0f s'%(len(jobs),tot,mins[1.5],mins[1.0],time.time()-t0))
