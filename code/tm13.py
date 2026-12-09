# S in [0.9, 0.99].  Same lemmas as tm12_half.py and tm12_tail2.py (U1/2, C, T); new here:
#  * node grid fine near b = 1 (b - 1 geometric from 1e-5), since the weight lives at b - 1 = O(1 - S);
#  * Lemma T certificate in the t-form (e = 1/t, t in [0, t0]), so e = infinity is an endpoint;
#  * half-max at c = c1 for every e (e-form and t-form) + Lemma C covers c >= c1; Lemma T at k = 1 covers c <= c1.
# Lemma T also holds in the c of the exponent exp(-k c K) alone (K increasing): so on a c-box the exponent is
#   frozen at the box's smallest c, and only G and D carry the c-interval.
# Scaled quantities (positive factors that cancel in every sign condition dropped):
#   e-form: f = b/((b+e)^2 (b-S)), G = Ihat (b+e)/(b(b+e+c)),    D = b(b+e+c)/(b+e),    dK = 1/((b+e)(b-S))
#   t-form: f = b/((bt+1)^2 (b-S)), G = It (bt+1)/(b(bt+1+ct)),  D = b(bt+1+ct)/(bt+1),  dK = t/((bt+1)(b-S))
#   (t-form G and Ihat are e^2 times the e-form ones; D and K are identical.)  P = D u^{-2-k} exp(-k c K), u=(b-S)/(1-S).
import numpy as np, sys, time
from tm9_face import I, out, isum
from tm10_box import Dn, dcum, dh0, dlog, dexp, mv, NP, icum
BT=9.6632; NPC=2000
ND=np.concatenate([[1.0],1+np.geomspace(1e-5,BT-1,NPC)]); ND[-1]=BT; NPC=len(ND)-1
def parts(S,c,x,form,bp,bn):
    if form=='e':
        f=bp/((bp+x)*(bp+x)*(bp-S)); fac=lambda b:(b+x)/(b*(b+x+c)); D=bp*(bp+x+c)/(bp+x); dk=1/((bp+x)*(bp-S))
    else:
        f=bp/((bp*x+1)*(bp*x+1)*(bp-S)); fac=lambda b:(b*x+1)/(b*(b*x+1+c*x)); D=bp*(bp*x+1+c*x)/(bp*x+1); dk=x/((bp*x+1)*(bp-S))
    return f,fac,D,dk
# ---------- half-max (k-free), naive intervals ----------
def half_certify(Sb,xb,c,form):
    S=I(*Sb); x=I(*xb); nd=ND; N=NPC
    bp=I(nd[:-1],nd[1:]); w=I(*out(nd[1:]-nd[:-1],nd[1:]-nd[:-1]))
    f,fac,_,_=parts(S,c,x,form,bp,None); Ic=icum(w*f)
    Gup=(I(np.zeros(N),Ic.hi[1:])*fac(bp)).hi
    GT=Ic[N]*fac(I(BT)); m=2*GT.lo-Gup.max(); return bool(m>0),float(m)
def half_solve(Sb,xb,c,form,depth=0,acc=None):
    ok,m=half_certify(Sb,xb,c,form)
    if ok: acc.append(m); return
    if depth>=26: raise RuntimeError('HALF FAIL %s %s %s %s %g'%(Sb,xb,c,form,m))
    rs=(Sb[1]-Sb[0])/0.01; rx=(xb[1]-xb[0])/(0.05*(1+xb[0]) if form=='e' else 0.005)
    if rs>=rx: m_=0.5*(Sb[0]+Sb[1]); half_solve((Sb[0],m_),xb,c,form,depth+1,acc); half_solve((m_,Sb[1]),xb,c,form,depth+1,acc)
    else: m_=0.5*(xb[0]+xb[1]); half_solve(Sb,(xb[0],m_),c,form,depth+1,acc); half_solve(Sb,(m_,xb[1]),c,form,depth+1,acc)
# ---------- Lemma T at fixed k, mean-value form ----------
def approx(S,c,x,form,N=20000):
    b=1+np.concatenate([[0],np.geomspace(1e-6,BT-1,N)])
    from scipy.integrate import cumulative_trapezoid as ctz
    if form=='e': f=b/((b+x)**2*(b-S)); fac=(b+x)/(b*(b+x+c))
    else: f=b/((b*x+1)**2*(b-S)); fac=(b*x+1)/(b*(b*x+1+c*x))
    G=ctz(f,b,initial=0)*fac; ip=int(np.argmax(G)); gt=G[-1]
    if 2*gt>=G[ip]: return b[ip]
    return b[int(np.argmax(G>=2*gt))]
def quantities(S,c,x,k,form,ja,ja2,cw):
    nd=ND; N=NPC
    bp=I(nd[:-1],nd[1:]); w=I(*out(nd[1:]-nd[:-1],nd[1:]-nd[:-1])); bn=I(nd)
    f,fac,D,dk=parts(S,c,x,form,bp,bn)
    fw=w*f; Ic=dcum(fw); Ip=Ic[slice(0,-1)]+dh0(fw)
    G=Ip*fac(bp); Gn=Ic*fac(bn); gt=Gn[N]
    kk=w*dk; Kc=dcum(kk); Kp=Kc[slice(0,-1)]+dh0(kk)
    up=(bp-S)/(1-S)
    P=D*dexp(-(2+k)*dlog(up)-k*cw*Kp)   # exponent frozen at cw = smallest c of the box (Lemma T, c-form)
    return dict(A=(w*P*(2*gt-G))[slice(0,ja)].sum(),Npc=w*P*(G-2*gt),dG=Gn[ja2]-Gn[ja])
def T_certify(Sb,cb,xb,k,form):
    box=[Sb,cb,xb]; mids=[0.5*(l+r) for l,r in box]; rad=[(float(np.nextafter(max(r-m,m-l),np.inf)) if r>l else 0.0) for (l,r),m in zip(box,mids)]+[0.0]
    bb=min([approx(*p,form) for p in [mids,[Sb[0],cb[0],xb[0]],[Sb[1],cb[0],xb[0]],[Sb[1],cb[0],xb[1]]]]+[BT])
    ja=int(np.searchsorted(ND,1+0.4*(bb-1))); ja2=int(np.searchsorted(ND,1+0.8*(bb-1)))
    ja=max(1,min(ja,NPC-1)); ja2=min(max(ja2,ja+1),NPC)
    cw=I(cb[0])
    Pt=quantities(*[I(v) for v in mids],k,form,ja,ja2,cw)
    seeds=[Dn(I(l,r),[I(1.0 if j==i else 0.0) for j in range(NP)]) for i,(l,r) in enumerate(box)]
    Bx=quantities(*seeds,k,form,ja,ja2,cw)
    q={key:mv(Pt[key],Bx[key],rad) for key in Pt}
    if np.all(q['Npc'].hi<=0):        # P (G - 2 g_t) <= 0 on every piece, so G <= 2 g_t on [1, B_t]: Lemma U1/2 applies
        return True,('H',float(-q['Npc'].hi.max()))
    if not q['dG'].lo>0: return False,'a'
    Nup=np.maximum(q['Npc'].hi,0); _,nh=isum(Nup,Nup)
    m=q['A'].lo-nh; return bool(m>0),('T',float(m))
def T_solve(box,k,form,depth=0,acc=None):
    ok,m=T_certify(*box,k,form)
    if ok: acc.append(m); return
    m=m[1] if isinstance(m,tuple) else m
    if depth>=26: raise RuntimeError('T FAIL %s k=%g %s %s'%(box,k,form,m))
    sc=[0.01,0.1*(1+box[1][0]),(0.1*(1+box[2][0]) if form=='e' else 0.01)]
    rel=[(box[d][1]-box[d][0])/sc[d] for d in range(3)]
    d=int(np.argmax(rel)); l,r=box[d]; mm=0.5*(l+r); a=list(box); b=list(box); a[d]=(l,mm); b[d]=(mm,r)
    T_solve(tuple(a),k,form,depth+1,acc); T_solve(tuple(b),k,form,depth+1,acc)
def run(job):
    t0=time.time(); acc=[]
    if job[0]=='half':
        _,Sb,xb,c,form=job; half_solve(Sb,xb,c,form,acc=acc); return job,len(acc),0,min(acc),time.time()-t0
    _,Sb,cb,xb,form=job; T_solve((Sb,cb,xb),1.0,form,acc=acc)
    nH=sum(1 for a in acc if a[0]=='H'); Tm=[a[1] for a in acc if a[0]=='T']
    return job,len(acc),nH,(min(Tm) if Tm else float('nan')),time.time()-t0
if __name__=='__main__':
    from multiprocessing import Pool
    S0,S1,c1,e0=[float(a) for a in sys.argv[1:5]]
    Sg=np.linspace(S0,S1,int(round((S1-S0)/0.01))+1); t0=time.time(); jobs=[]
    for s0,s1 in zip(Sg[:-1],Sg[1:]):
        jobs.append(('half',(s0,s1),(0.0,e0),c1,'e')); jobs.append(('half',(s0,s1),(0.0,1/e0),c1,'t'))
        for cb in [(0,0.5),(0.5,1),(1,2),(2,4),(4,8),(8,16),(16,32),(32,c1)][:(None)]:
            if cb[0]>=c1: continue
            cb=(cb[0],min(cb[1],c1))
            for eb in [(0,0.5),(0.5,1),(1,2),(2,4),(4,7),(7,e0)]: jobs.append(('T',(s0,s1),cb,eb,'e'))
            jobs.append(('T',(s0,s1),cb,(0.0,1/e0),'t'))
    print(len(jobs),'jobs',flush=True)
    tot=0; worst={}
    with Pool(4) as pool:
        for job,n,nH,m,dt in pool.imap_unordered(run,jobs,chunksize=1):
            tot+=n; key=(job[0],job[-1])
            if m==m: worst[key]=min(worst.get(key,1e9),m)
            print('OK',job,n,'leaves (%d by half-max on pieces) min %.3e %.0fs'%(nH,m,dt),flush=True)
    print('ALL %d jobs, %d leaves; minima %s; CERTIFIED %.0f s'%(len(jobs),tot,{k:'%.2e'%v for k,v in worst.items()},time.time()-t0))
