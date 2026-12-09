# S in [0.98995, 1 - 5e-5] (sigma = 1 - S from 5e-5 to 0.01005) by Lemma T at k = 1 with frozen exponent, in four charts of (c, e):
#   'ce': (c, e) direct            'ct': (c, t), e = 1/t
#   'se': (s, e), c = 1/s          'mr': (m, r), 1/c = m r, 1/e = m (1 - r)   (both large; m in [0, m0], r in [0, 1])
# In each chart G and D are multiplied by positive factors that depend only on the parameters (they cancel in Q's sign):
#   ce: G = I_e (b+e)/(b(b+e+c)),                 D = b(b+e+c)/(b+e)
#   ct: G = It (bt+1)/(b(bt+1+ct)),               D = b(bt+1+ct)/(bt+1)            [G times e^2]
#   se: G = I_e (b+e)/(b((b+e)s+1)),              D = b((b+e)s+1)/(b+e)            [G times c, D times s]
#   mr: G = It (bt+1)/(b(1+btr)), t=m(1-r),         D = b(1+btr)/(bt+1)              [G divided by t^2 r, D times r]
#       (from (b+e)/(b+e+c) = (bt+1)r/((bt+1)r+1-r) = (bt+1)r/(1+btr) and c/(b+e) = (1-r)/(r(bt+1)))
#   with I_e = int b/((b+e)^2 (b-S)), It = int b/((bt+1)^2 (b-S)), dK = 1/((b+e)(b-S)) = t/((bt+1)(b-S)).
# Exponent exp(-k c_w K) frozen at c_w <= every c of the box: ce/ct: c_w = c_lo; se: c_w = 1/s_hi; mr: c_w = 1/m_hi
# (c = 1/(m r) >= 1/m).  Lemma T in c_w then in k gives every k >= 1.  The S-coordinate is sigma = 1 - S.
import numpy as np, sys, time, itertools
from tm9_face import I, out, isum
from tm10_box import Dn, dcum, dh0, dlog, dexp, mv, NP, icum
BT=9.6632
ND=np.concatenate([[1.0],1+np.geomspace(1e-7,BT-1,2500)]); ND[-1]=BT; NPC=len(ND)-1
def parts(sig,p1,p2,form,bp):
    S=1-sig
    if form=='ce':
        c,e=p1,p2; f=bp/((bp+e)*(bp+e)*(bp-S)); fac=lambda b:(b+e)/(b*(b+e+c)); D=bp*(bp+e+c)/(bp+e); dk=1/((bp+e)*(bp-S))
    elif form=='ct':
        c,t=p1,p2; f=bp/((bp*t+1)*(bp*t+1)*(bp-S)); fac=lambda b:(b*t+1)/(b*(b*t+1+c*t)); D=bp*(bp*t+1+c*t)/(bp*t+1); dk=t/((bp*t+1)*(bp-S))
    elif form=='se':
        s,e=p1,p2; f=bp/((bp+e)*(bp+e)*(bp-S)); fac=lambda b:(b+e)/(b*((b+e)*s+1)); D=bp*((bp+e)*s+1)/(bp+e); dk=1/((bp+e)*(bp-S))
    else:
        m,r=p1,p2; t=m*(1-r); f=bp/((bp*t+1)*(bp*t+1)*(bp-S))
        fac=lambda b:(b*t+1)/(b*(1+b*t*r)); D=bp*(1+bp*t*r)/(bp*t+1); dk=t/((bp*t+1)*(bp-S))
    return f,fac,D,dk,S
def fl(sig,p1,p2,form,N=20000):   # float G curve on a fine grid (for choosing b_a only)
    b=1+np.concatenate([[0],np.geomspace(1e-9,BT-1,N)]); S=1-sig
    from scipy.integrate import cumulative_trapezoid as ctz
    if form=='ce': c,e=p1,p2; f=b/((b+e)**2*(b-S)); fac=(b+e)/(b*(b+e+c))
    elif form=='ct': c,t=p1,p2; f=b/((b*t+1)**2*(b-S)); fac=(b*t+1)/(b*(b*t+1+c*t))
    elif form=='se': s,e=p1,p2; f=b/((b+e)**2*(b-S)); fac=(b+e)/(b*((b+e)*s+1))
    else: m,r=p1,p2; t=m*(1-r); f=b/((b*t+1)**2*(b-S)); fac=(b*t+1)/(b*(1+b*t*r))
    G=ctz(f,b,initial=0)*fac; ip=int(np.argmax(G)); gt=G[-1]
    return b[ip] if 2*gt>=G[ip] else b[int(np.argmax(G>=2*gt))]
def quantities(sig,p1,p2,form,ja,ja2,cw,k=1.0):
    nd=ND; N=NPC
    bp=I(nd[:-1],nd[1:]); w=I(*out(nd[1:]-nd[:-1],nd[1:]-nd[:-1])); bn=I(nd)
    f,fac,D,dk,S=parts(sig,p1,p2,form,bp)
    fw=w*f; Ic=dcum(fw); Ip=Ic[slice(0,-1)]+dh0(fw)
    G=Ip*fac(bp); Gn=Ic*fac(bn); gt=Gn[N]
    kk=w*dk; Kc=dcum(kk); Kp=Kc[slice(0,-1)]+dh0(kk)
    up=(bp-S)/sig
    P=D*dexp(-(2+k)*dlog(up)-k*cw*Kp)
    return dict(A=(w*P*(2*gt-G))[slice(0,ja)].sum(),Npc=w*P*(G-2*gt),dG=Gn[ja2]-Gn[ja])
def cw_of(box,form):
    if form in ('ce','ct'): return box[1][0]
    if form=='se': return 1/box[1][1] if box[1][1]>0 else np.inf
    return 1/box[1][1] if box[1][1]>0 else np.inf
def certify(box,form):
    mids=[0.5*(l+r) for l,r in box]; rad=[(float(np.nextafter(max(r-m,m-l),np.inf)) if r>l else 0.0) for (l,r),m in zip(box,mids)]+[0.0]
    cw=cw_of(box,form)
    cw=I(np.nextafter(cw,-np.inf)) if np.isfinite(cw) else None
    if cw is None: return False,'cw'
    bb=min([fl(*p,form) for p in itertools.product(*box)]+[fl(*mids,form),BT])
    ja=int(np.searchsorted(ND,1+0.4*(bb-1))); ja2=int(np.searchsorted(ND,1+0.8*(bb-1)))
    ja=max(1,min(ja,NPC-1)); ja2=min(max(ja2,ja+1),NPC)
    Pt=quantities(*[I(v) for v in mids],form,ja,ja2,cw)
    seeds=[Dn(I(l,r),[I(1.0 if j==i else 0.0) for j in range(NP)]) for i,(l,r) in enumerate(box)]
    Bx=quantities(*seeds,form,ja,ja2,cw)
    q={key:mv(Pt[key],Bx[key],rad) for key in Pt}
    if np.all(q['Npc'].hi<=0): return True,('H',0.0)
    if not q['dG'].lo>0: return False,'a'
    Nup=np.maximum(q['Npc'].hi,0); _,nh=isum(Nup,Nup)
    m=q['A'].lo-nh; return bool(m>0),('T',float(m))
def solve(box,form,depth=0,acc=None):
    ok,m=certify(box,form)
    if ok: acc.append(m); return
    if depth>=24: raise RuntimeError('FAIL %s %s %s'%(box,form,m))
    sc=[0.1*box[0][1],0.2*(1+box[1][0]) if form in('ce','ct') else 0.05,0.2*(1+box[2][0]) if form in ('ce','se') else (0.05 if form=='ct' else 0.25)]
    if form=='mr': sc[1]=0.05
    rel=[(box[d][1]-box[d][0])/sc[d] for d in range(3)]
    d=int(np.argmax(rel)); l,r=box[d]; mm=0.5*(l+r); a=list(box); b=list(box); a[d]=(l,mm); b[d]=(mm,r)
    solve(tuple(a),form,depth+1,acc); solve(tuple(b),form,depth+1,acc)
def run(job):
    t0=time.time(); acc=[]; box,form=job; solve(box,form,acc=acc)
    nH=sum(1 for a in acc if a[0]=='H'); Tm=[a[1] for a in acc if a[0]=='T']
    return job,len(acc),nH,(min(Tm) if Tm else float('nan')),time.time()-t0
C1=2.0; E0=2.0
def jobs_for(s0,s1):
    J=[]; cbs=[(0,0.5),(0.5,1),(1,2)]; ebs=[(0,0.5),(0.5,1),(1,2)]
    for cb in cbs:
        for eb in ebs: J.append((((s0,s1),cb,eb),'ce'))
        J.append((((s0,s1),cb,(0.0,1/E0)),'ct'))
    for eb in ebs: J.append((((s0,s1),(0.0,1/C1),eb),'se'))
    J.append((((s0,s1),(0.0,1/C1+1/E0),(0.0,1.0)),'mr'))
    return J
if __name__=='__main__':
    from multiprocessing import Pool
    sg_lo,sg_hi,ratio=[float(a) for a in sys.argv[1:4]]
    edges=[sg_lo]
    while edges[-1]<sg_hi: edges.append(min(edges[-1]*ratio,sg_hi))
    jobs=[j for a,b in zip(edges[:-1],edges[1:]) for j in jobs_for(a,b)]
    print(len(edges)-1,'slabs',len(jobs),'jobs',flush=True); t0=time.time(); tot=0; worst={}
    with Pool(4) as pool:
        for job,n,nH,m,dt in pool.imap_unordered(run,jobs,chunksize=1):
            tot+=n
            if m==m: worst[job[1]]=min(worst.get(job[1],1e9),m)
            print('OK',job,n,'leaves (%d half-max) min %.3e %.0fs'%(nH,m,dt),flush=True)
    print('ALL %d jobs, %d leaves; minima %s; CERTIFIED %.0f s'%(len(jobs),tot,{k:'%.2e'%v for k,v in worst.items()},time.time()-t0))
