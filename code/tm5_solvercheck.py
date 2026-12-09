# Check the sharp thresholds with the full equilibrium solver (model3.solve, finite differences in r)
import numpy as np
from scipy.integrate import quad
from model3 import solve, BASE
from tm5_thr import funcs, first_neg
from tm5_lim import thP, thE
def run(S,h,cF,g,r,B,label):
    rho=r-g
    P=dict(BASE,g=g,rbar=g,d=0.0,S=S,h=h,cF=cF,dl=0.0,psi=1.0,kap=1.0,mu=0.0,bbar=1.0)
    k=1/(1-h); aB=k*quad(lambda b:(1+cF/(rho*b))/(b-S),1,B,epsrel=1e-13)[0]
    fB=quad(lambda b:2*S/(b*(b-S)),1,B,epsrel=1e-13)[0]
    P.update(zM=np.exp(-aB),zF=0.3*np.exp(-fB),bbar=1.5*(B-S)/h+S+10)
    out=[]
    for st in [1e-2,1e-3]:
        hs=st*(r-g)
        sp,sm=solve(r+hs,P),solve(r-hs,P)
        out.append(((sp['pM']-sm['pM'])/(2*hs),(sp['EPi']-sm['EPi'])/(2*hs),sp['reg'],sm['reg']))
    s0=solve(r,P)
    print('%s S=%.3f B=%.4f reg=%s  dPM/dr=%+.4e (%+.4e)  dEPi/dr=%+.4e (%+.4e) regs %s %s'%(label,S,B,s0['reg'],out[1][0],out[0][0],out[1][1],out[0][1],out[1][2],out[1][3]))
g=0.01; r=0.11; h=0.01; cF=1e-3
for S in [0.02,0.46]:
    b,JP,JE=funcs(S,h,cF,r-g,0.0,0.0,r-g,0.0,Bmax=14,n=400001)
    tp,te=first_neg(b,JP),first_neg(b,JE)
    print('S=%.2f formula thresholds: P %.4f (limit %.4f)  E %.4f (limit %.4f)'%(S,tp,thP(S),te,thE(S)))
    for B,lab in [(0.98*tp,'P below'),(1.02*tp,'P above'),(0.98*te,'E below'),(1.02*te,'E above')]:
        run(S,h,cF,g,r,B,lab)
