import sympy as sp
b,S,B=sp.symbols('b S B',positive=True)
L=sp.log(b-S)-sp.log(b)-sp.log(1-S)
H=L/b
def integ(expr):
    F=sp.integrate(sp.expand(expr),b)
    return sp.simplify(F.subs(b,B)-F.subs(b,1))
JP=sp.simplify(H.subs(b,B)*integ(b**2/(b-S)**4)-integ(b**2/(b-S)**4*H))
JE=sp.simplify(2*(H.subs(b,B)*integ(b/(b-S)**3)-integ(b/(b-S)**3*H))+integ(L/(b-S)**3))
print('JP =',JP); print('JE =',JE)
# --- checks against quadrature, and the 𝔼Π numerator at B = 483/50 (needs sympy, mpmath) ---
import mpmath as mp
from tm5_lim import JP as JPn, JE as JEn
fP=sp.lambdify((B,S),JP,'mpmath'); fE=sp.lambdify((B,S),JE,'mpmath'); mp.mp.dps=40
for (BB,SS) in [(4,0.3),(5,0.46),(9.66,0.46),(12,0.8),(3,0.05)]:
    print(BB,SS,float(fP(mp.mpf(BB),mp.mpf(SS))),JPn(BB,SS),float(fE(mp.mpf(BB),mp.mpf(SS))),JEn(BB,SS))
num,den=sp.fraction(sp.together(JE.subs(B,sp.Rational(483,50))))
print('den:',sp.factor(den)); print('num:',sp.collect(sp.expand(sp.expand_log(num,force=True)),[sp.log(1-S)]))
