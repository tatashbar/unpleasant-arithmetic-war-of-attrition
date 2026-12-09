# Regime TM with c_F = 0 and no benchmark channel in the debt clock (rbar = g, d = 0): the computed signs of
# dEPi/dr and dP_M/dr are negative for every delta from 1e-5 to 1e-2, with dEPi/dr roughly proportional to delta.
# Supports the paragraph after Proposition 4: no bound on delta alone restores the sign when c_F = 0.
# Parameters: b0 = psi = kappa = 1, g = rbar = 0.02, d = 0, S = 0.7, bbar = 2, h = 0.5, omega = 1/2, mu = 0.25,
# c_F = 0, zM = 0.9, zF = 0.05, r = 0.10.  Solver: model3.solve; central differences in r at two step sizes.
from model3 import solve, BASE
from cexQ2 import hyps, bstar

if __name__ == '__main__':
    r = 0.10
    for dl in [1e-5, 1e-4, 1e-3, 1e-2]:
        P = dict(BASE, g=0.02, rbar=0.02, d=0.0, b0=1.0, psi=1.0, kap=1.0, S=0.7, bbar=2.0, h=0.5, om=0.5, mu=0.25,
                 cF=0.0, dl=dl, zM=0.9, zF=0.05)
        o = solve(r, P); hy = hyps(P, r)
        print('delta=%.0e: regime %s  b*=%.6f  (P+) %s  (Delta rho) %s  zM>=3^(-k/2) %s  (Q2) %s' % (
            dl, o['reg'], bstar(o, P, r), hy['Pplus'], hy['Drho'], hy['rangeTM'], hy['Q2']))
        for s in [1e-2, 1e-3]:
            hs = s * (r - P['rbar'])
            a = solve(r + hs, P); b = solve(r - hs, P)
            dE = (a['EPi'] - b['EPi']) / (2 * hs); dP = (a['pM'] - b['pM']) / (2 * hs)
            print('   step %.1e: regimes %s %s  dEPi/dr=%+.4e  dP_M/dr=%+.4e  dEPi/dr/delta=%+.5f  dP_M/dr/delta=%+.5f' % (
                hs, b['reg'], a['reg'], dE, dP, dE / dl, dP / dl))
