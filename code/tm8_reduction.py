# Checks for Lemma A' and the covariance condition M' (corrected weight).
# Weight P = omega/zeta with omega = (b/(b-S))^2 * x/(b-S) * ((1-S)/(b-S))^k * exp(-k c K).
import numpy as np, random
from scipy.integrate import cumulative_trapezoid as ctz
def fam(S,c,e,k,Bmax=400,n=400001):
    b=1+np.expm1(np.linspace(0,np.log(Bmax),n))          # dense near b=1
    x=1-S/b
    K=ctz(1/((b+e)*(b-S)),b,initial=0); Ie=ctz(b/((b+e)**2*(b-S)),b,initial=0)
    zeta=(b+e)/(b+e+c); G=zeta*Ie/b; y=1/(b+e+c)
    P=(b/(b-S))**2*x/(b-S)/zeta*((1-S)/(b-S))**k*np.exp(-k*c*K)
    Pi=ctz(P,b,initial=0); JE=2*G*Pi-ctz(P*G,b,initial=0)
    return b,K,G,y,P,JE
def zero(S,c,e,k):
    b,K,G,y,P,JE=fam(S,c,e,k); i=np.where((JE<0)&(b>1.01))[0]
    if not len(i): return None
    i=i[0]; f=JE[i-1]/(JE[i-1]-JE[i]); return b[i-1]+f*(b[i]-b[i-1]), (b,K,G,y,P,JE,i)
def covs(S,c,e,k):
    z=zero(S,c,e,k)
    if z is None: return None
    B,(b,K,G,y,P,JE,i)=z; sl=slice(0,i+1); bb=b[sl]; PP=P[sl]; GG=G[sl]
    Pi=np.trapezoid(PP,bb); E=lambda v:np.trapezoid(PP*v,bb)/Pi
    nc=lambda ph:(E(ph*GG)-E(ph)*E(GG))/E(GG)/np.sqrt(E(ph**2)-E(ph)**2)
    chi=np.log(bb-S); psi=chi+c*K[sl]
    return dict(B=B,b=nc(bb),chi=nc(chi),K=nc(K[sl]),psi=nc(psi),y=E(y[sl])-y[i])
if __name__=='__main__':
    # 1. calibration: must reproduce the known limit thresholds before any statistic is reported
    for S,ref in [(0.46,9.6632),(0.05,9.945),(0.80,10.415)]:
        B=zero(S,1e-9,0,1)[0]; print('theta_E(%.2f) = %.4f  (known %.4f)'%(S,B,ref)); assert abs(B-ref)<2e-3
    # 2. counterexample to the condition M (should be ~ -0.03 at S->0)
    for S in [0.01,0.05,0.1,0.2,0.46]: d=covs(S,1e-6,0,1); print('S=%.2f  norm Cov(b,G)=%+.4f  Cov(chi,G)=%+.4f  B=%.3f'%(S,d['b'],d['chi'],d['B']))
    # 3. random draws
    random.seed(11); rows=[]
    for it in range(600):
        S=random.uniform(0.01,0.97); c=10**random.uniform(-6,1.5); e=random.choice([0,10**random.uniform(-5,1)]); k=random.choice([1,1+10**random.uniform(-4,0.7)])
        d=covs(S,c,e,k)
        if d is not None: rows.append(d)
    n=len(rows); f=lambda key:np.array([r[key] for r in rows])
    print('zeros:',n)
    for key in ['b','chi','K','psi']: v=f(key); print('  norm Cov(%s,G): negative %d, min %+.4f'%(key,int((v<0).sum()),v.min()))
