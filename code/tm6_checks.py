# Checks behind Lemma 3 and Theorem 9 (delta=0, mu=0 unless stated; rho normalised to 1: c=cF/rho, e=d/rho; b0=1)
import numpy as np, random
from scipy.integrate import cumulative_trapezoid as ctz
def fam(S,c,e,k=1.0,Bmax=60,n=300001):
    b=np.linspace(1,Bmax,n); x=1-S/b
    K=ctz(1/((b+e)*(b-S)),b,initial=0); Ie=ctz(b/((b+e)**2*(b-S)),b,initial=0)
    zeta=(b+e)/(b+e+c); H=zeta*Ie/b                  # Phi ∝ H (P_M payoff)
    A=np.log((b-S)/(1-S))+c*K; Ap=1/(zeta*(b-S))
    m=(b/(b-S))**2*k*Ap*np.exp(-k*A)                  # e^{-f} k A' e^{-kA}
    JP=H*ctz(m,b,initial=0)-ctz(m*H,b,initial=0)
    om=(b/(b-S))**2*x/(b-S)*((1-S)/(b-S))**k*np.exp(-k*c*K)   # E-weight (k general), J_E ∝ ∫ om [2 zeta_B H0_B/zeta - H0]
    H0=Ie/b
    JE=2*zeta*H0*ctz(om/zeta,b,initial=0)-ctz(om*H0,b,initial=0)
    return b,H,JP,JE,m
def first_neg(b,J):
    i=np.where((J<0)&(b>1.01))[0]; return b[i[0]] if len(i) else np.inf
if __name__=='__main__':
    random.seed(6)
    # (1) unimodality of H_{c,e}: number of sign changes of H'
    bad=0
    for it in range(400):
        S=random.uniform(0.001,0.98); c=10**random.uniform(-6,2); e=random.choice([0,10**random.uniform(-6,1)])
        b,H,JP,JE,m=fam(S,c,e,Bmax=200,n=200001)
        s=np.sign(np.diff(H)); s=s[s!=0]
        if np.sum(np.diff(s)!=0)!=1: bad+=1
    print('(1) H not unimodal in',bad,'of 400 draws')
    # (2) dJ/dc at the zero: formula Cov(K,H)+H_B(E[y]-y_B) vs finite difference, and sign
    mx=0; neg=0
    for it in range(60):
        S=random.uniform(0.01,0.95); c=10**random.uniform(-4,1); e=random.choice([0,10**random.uniform(-4,0)])
        b,H,JP,JE,m=fam(S,c,e,Bmax=40,n=400001); B=first_neg(b,JP)
        if not np.isfinite(B): continue
        i=np.searchsorted(b,B); bb=b[:i+1]; mm=m[:i+1]; HH=H[:i+1]
        K=ctz(1/((bb+e)*(bb-S)),bb,initial=0); y=1/(bb+e+c); M=np.trapezoid(mm,bb)
        E=lambda z: np.trapezoid(mm*z,bb)/M
        form=M*((E(K*HH)-E(K)*E(HH))+HH[-1]*(E(y)-y[-1]))
        hs=1e-4*c
        def Jat(cc):
            b2,H2,J2,_,_=fam(S,cc,e,Bmax=bb[-1],n=i+1); return J2[-1]
        fd=(Jat(c+hs)-Jat(c-hs))/(2*hs)
        mx=max(mx,abs(fd-form)/abs(form)); neg+=form<=0
    print('(2) dJ/dc at zeros: max rel. mismatch formula vs finite difference %.1e; nonpositive: %d'%(mx,neg))
    # (3) e-step at c->0: J_e(B) >= r(beta0) J_0(B) wherever J_0(B)>=0
    viol=0
    for it in range(200):
        S=random.uniform(0.001,0.98); e=10**random.uniform(-4,1)
        b,H,J0,_,m=fam(S,0.0,0.0,Bmax=30,n=200001); _,_,Je,_,_=fam(S,0.0,e,Bmax=30,n=200001)
        ok=J0>=0
        viol+=np.any(Je[ok][100:]<0)
    print('(3) e-step: draws with J_e<0 where J_0>=0:',viol,'of 200')
    # (4) E threshold monotone in c and k, and in e (slices), mu=0
    for S in [0.05,0.46,0.8]:
        row=[]
        for c in [1e-6,1e-3,1e-2,0.1,1]:
            b,H,JP,JE,m=fam(S,c,0.0,Bmax=60,n=300001); row.append(round(first_neg(b,JE),3))
        rowk=[]
        for k in [1,1.2,1.5,2,4]:
            b,H,JP,JE,m=fam(S,1e-3,0.0,k=k,Bmax=80,n=300001); rowk.append(round(first_neg(b,JE),3))
        rowe=[]
        for e in [0,1e-2,0.1,1]:
            b,H,JP,JE,m=fam(S,1e-3,e,Bmax=80,n=300001); rowe.append(round(first_neg(b,JE),3))
        print('(4) S=%.2f  E-threshold vs c:'%S,row,' vs k:',rowk,' vs e:',rowe)
