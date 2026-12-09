# Theorem C1(delta>0): conditions delta<=rho, (M) mu(r-rbar)>=kw*delta*x(bbar)^2, (Q2) cF>=psi*delta*((bbar-S)+2(b0-S)).
# Part 1: check the bounds in debt space (TM: G>=0 on [b0, b0+(sqrt3-1)(b0-S)]; TFa: Y>=Ylb, (ln Kt)'>=tau*w/w0 on [b0,2S]).
# Part 2: check derivative signs with the t-space solver in draws satisfying the theorem's hypotheses.
import numpy as np, random, sys
from scipy.integrate import cumulative_trapezoid as ctz
from multiprocessing import Pool
from model3 import solve, BASE
def draw(rng):
    S=rng.uniform(0.3,0.8); bbar=rng.uniform(1.3,3.0); g=rng.uniform(0,0.03); rbar=g+rng.uniform(0,0.02)
    r=rbar+rng.uniform(0.01,0.2); rho=r-g; om=rng.choice([1/2,1/4,1/6,1/10,1/20]); omp=om+rbar-g
    dl=rng.uniform(0,min(rho,0.9*omp,0.15,2*rho*S/(bbar-S)))
    kw=1.0*(2*omp-dl); x2=(1-S/bbar)**2
    mu=max(10**rng.uniform(-1,1), kw*dl*x2/(r-rbar)*rng.uniform(1,2))
    cF=1.0*dl*((bbar-S)+2*(1-S))*rng.uniform(1,2)
    P=dict(BASE,g=g,rbar=rbar,d=rng.uniform(0,0.05),S=S,bbar=bbar,h=rng.uniform(0.2,0.95),om=om,mu=mu,cF=cF,dl=dl,
           zM=10**rng.uniform(-2,-0.1),zF=10**rng.uniform(-2.5,-0.1))
    return P,r
def bounds(seed):
    rng=random.Random(seed); P,r=draw(rng); S,b0,psi,h,cF,dl,d=P['S'],1.0,P['psi'],P['h'],P['cF'],P['dl'],P['d']
    g,rbar=P['g'],P['rbar']; rho=r-g; omp=P['om']+rbar-g; kw=P['kap']*(2*omp-dl); out=[]
    for top,kind in [(b0+(3**0.5-1)*(b0-S),'TM'),(min(2*S,P['bbar']),'TFa')]:
        if top<=b0+1e-3: continue
        s=np.linspace(0,1,20001); b=b0+(top-b0)*s**2; D=rho*b+d
        q=P['mu']*(r-rbar)/(kw*D); nu=P['mu']*((rbar-g)*b+d)/(kw*D**2)
        D0=2*S/b+q*b**2/(b-S); Dd=D0-dl*(b-S)/D; fp=Dd/(b-S)
        w=cF-psi*dl*(b-S); st=w/D; ap=(psi+st)/((psi-h)*(b-S))
        Jt=ctz(b*w/(D**2*(b-S)),b,initial=0); ar=-Jt/(psi-h)
        fr=ctz(nu*b**2/(b-S)**2+dl*b/D**2,b,initial=0)
        gg=fp/ap; sl=slice(100,-3)
        if kind=='TM':
            lng_r=(np.gradient(Dd,b)*0+ (nu*b**2/(b-S)+dl*(b-S)*b/D**2)/Dd)+b*st/(D*(psi+st))
            G=lng_r+np.gradient(np.log(gg),b)*(-ar)/ap
            out.append(('TM',bool((G[sl]<-1e-10).any())))
        else:
            a=ctz(ap,b,initial=0); f=ctz(fp,b,initial=0); x=1-S/b; xp=S/b**2
            P_=ctz(np.exp(-a-f)*(x*fp-xp),b,initial=0); Y=np.exp(a+f)*P_
            Ylb=S*(b-S)*(b-b0)*(b+b0-2*S)/(2*b**2*(b0-S)**2)
            Kt=-ar+fr/gg; tau=(b0-S)/((b[1:]-S)*(b[1:]-b0)); ww=w[1:]/w[0]
            lK=np.gradient(np.log(Kt[1:]),b[1:])
            bad1=((Y-Ylb)[1:][sl]<-1e-8*Y[1:][sl]).any(); bad2=((lK-tau*ww)[sl]<-1e-6*tau[sl]).any()
            Z=xp[1:]/lK; bad3=((Y[1:]-Z)[sl]<-1e-8*Y[1:][sl]).any()
            out.append(('TFa',bool(bad1 or bad2 or bad3)))
    return out
def signs(seed):
    rng=random.Random(50000+seed); P,r=draw(rng); hs=1e-4
    try:
        o=solve(r,P); a=solve(r+hs,P); b=solve(r-hs,P)
    except Exception: return None
    if not(o['reg']==a['reg']==b['reg']) or o['reg'] not in('TM','TFa'): return None
    # theorem range: TM b*<=b0+(sqrt3-1)(b0-S); TFa b*<=2S  (b* from time Ts)
    rho=r-P['g']; bs=(1+P['d']/rho)*np.exp(rho*o['Ts'])-P['d']/rho
    inr = bs<=1+(3**0.5-1)*(1-P['S']) if o['reg']=='TM' else bs<=2*P['S']
    return (o['reg'],bool(inr),(a['EPi']-b['EPi'])/(2*hs),(a['pM']-b['pM'])/(2*hs),P['dl'])
if __name__=="__main__":
    n=int(sys.argv[1])
    with Pool(4) as p:
        B=[x for o in p.map(bounds,range(n)) for x in o]
        Sg=[o for o in p.map(signs,range(n)) if o]
    print('bound checks: TM',sum(k=='TM' for k,_ in B),'violations',sum(v for k,v in B if k=='TM'),
          '| TFa',sum(k=='TFa' for k,_ in B),'violations',sum(v for k,v in B if k=='TFa'))
    inr=[o for o in Sg if o[1]]; out=[o for o in Sg if not o[1]]
    print('signs in theorem range:',len(inr),'failures',sum(o[2]<=0 or o[3]<=0 for o in inr),' max delta %.3f'%max([o[4] for o in inr] or [0]))
    print('signs outside range (same hypotheses otherwise):',len(out),'failures',sum(o[2]<=0 or o[3]<=0 for o in out))
