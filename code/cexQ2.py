# Examples inside the debt ranges of Theorem 6 in which every hypothesis holds except the treasury's
# condition (Q2), and the computed signs of dEPi/dr and dP_M/dr are negative; with c_F raised to the bound
# in (Q2) the computed signs are positive.  Supports the statement that the treasury's condition cannot be
# dropped from Theorem 6 (regime TFa and regime TM): Proposition 4 and the paragraph after it.
# Solver: model3.solve.  Derivatives: central differences in r at two step sizes.
# Common parameters: b0 = psi = kappa = 1, g = 0.02, rbar = 0.03, d = 0, S = 0.7, bbar = 2, omega = 1/2,
# mu = 0.25, c_F = 0, delta = 0.06, r = 0.10.
import numpy as np
from model3 import solve, BASE
from noM import pplus

def hyps(P, r):
    """Hypotheses of Theorem 6 at (P, r)."""
    rho = r - P['g']; omp = P['om'] + P['rbar'] - P['g']; kw = P['kap'] * (2 * omp - P['dl'])
    k = P['psi'] / (P['psi'] - P['h'])
    q2 = P['psi'] * P['dl'] * ((P['bbar'] - P['S']) + 2 * (P['b0'] - P['S']))
    x0 = 1 - P['S'] / P['b0']
    return dict(Pplus=bool(pplus(P, r)), Drho=bool(P['dl'] <= rho), basic=bool(P['d'] >= 0 and r > P['rbar'] >= P['g']),
                Q2=bool(P['cF'] >= q2), Q=bool(P['cF'] >= P['psi'] * P['dl'] * (P['bbar'] - P['S'])),
                Mhalf=bool(P['mu'] * (r - P['rbar']) >= kw * P['dl'] / 4),
                rangeTM=bool(P['zM'] >= 3 ** (-k / 2)), rangeTFa=bool(x0 <= np.sqrt(P['zF']) / 2),
                k=k, q2bound=q2, x0=x0, sqrtzF_half=np.sqrt(P['zF']) / 2)

def bstar(o, P, r):
    rho = r - P['g']; d = P['d']
    return (P['b0'] + d / rho) * np.exp(rho * o['Ts']) - d / rho

def derivs(P, r, hs):
    a = solve(r + hs, P); b = solve(r - hs, P)
    return (b['reg'], a['reg']), (a['EPi'] - b['EPi']) / (2 * hs), (a['pM'] - b['pM']) / (2 * hs)

def report(name, P, r, rel_steps=(1e-3, 1e-4)):
    o = solve(r, P); hy = hyps(P, r); bs = bstar(o, P, r)
    print('%s: c_F=%.10g  regime %s  b*=%.6f  2S=%.4f  b0+(sqrt3-1)(b0-S)=%.6f' % (
        name, P['cF'], o['reg'], bs, 2 * P['S'], P['b0'] + (3 ** 0.5 - 1) * (P['b0'] - P['S'])))
    print('   x(b0)=%.6f  sqrt(zF)/2=%.6f  k=%.4g  3^(-k/2)=%.6g  2^(-k)=%.6g  (Q2) bound=%.10g' % (
        hy['x0'], hy['sqrtzF_half'], hy['k'], 3 ** (-hy['k'] / 2), 2 ** (-hy['k']), hy['q2bound']))
    print('   hypotheses: (P+) %s  d>=0,r>rbar>=g %s  (Delta rho) %s  (Q2) %s  (Q) %s  (M_1/2) %s  range TM [zM>=3^(-k/2)] %s  range TFa [x(b0)<=sqrt(zF)/2] %s' % (
        hy['Pplus'], hy['basic'], hy['Drho'], hy['Q2'], hy['Q'], hy['Mhalf'], hy['rangeTM'], hy['rangeTFa']))
    for s in rel_steps:
        hs = s * (r - P['rbar'])
        regs, dE, dP = derivs(P, r, hs)
        print('   step %.1e: regimes at r-h, r+h %s  dEPi/dr=%+.8f  dP_M/dr=%+.8f' % (hs, regs, dE, dP))

if __name__ == '__main__':
    r = 0.10
    base = dict(BASE, g=0.02, rbar=0.03, d=0.0, b0=1.0, psi=1.0, kap=1.0, S=0.7, bbar=2.0, om=0.5, mu=0.25, cF=0.0, dl=0.06)
    q2 = base['psi'] * base['dl'] * ((base['bbar'] - base['S']) + 2 * (base['b0'] - base['S']))
    TFa = dict(base, h=0.9, zM=0.001, zF=0.5)
    TM = dict(base, h=0.5, zM=0.9, zF=0.05)
    NB = dict(base, h=0.9, zM=0.001, zF=0.9)
    print('=== (a) TFa example, c_F = 0')
    report('TFa (h=0.9, zM=0.001, zF=0.5)', TFa, r)
    print('=== (b) TM example, c_F = 0')
    report('TM (h=0.5, zM=0.9, zF=0.05)', TM, r)
    print('=== (c) both with c_F at the (Q2) bound, and at 0.1141')
    for cF in [q2, 0.1141]:
        report('TFa (h=0.9, zM=0.001, zF=0.5)', dict(TFa, cF=cF), r)
        report('TM (h=0.5, zM=0.9, zF=0.05)', dict(TM, cF=cF), r)
    print('=== (d) neighbouring TFa example zF = 0.9, at c_F = 0, at the (Q2) bound and at 0.1141')
    for cF in [0.0, q2, 0.1141]:
        report('TFa neighbour (h=0.9, zM=0.001, zF=0.9)', dict(NB, cF=cF), r)
