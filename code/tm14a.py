# Theorem 14a: the analytic bound for sigma = 1 - S <= 5.1e-5 (eta = 0.05), checked in mpmath interval arithmetic.
# kappa = (1+eta)^2 B_t / ln(1+eta/sigma),  u* = exp(2/kappa),  V0 = 1 + eta/sigma.
# LHS = (1 - u*^-2) - kappa (1/4 - 1/(4u*^2) - ln u*/(2u*^2))  [= 1 - (1-u*^-2)/(2 ln u*) since kappa ln u* = 2]
# RHS = (B_t - 2) [ (1+eta)/u*^2 + B_t/V0^2 ]   (the proof's bound has an extra factor 1/2; dropping it is conservative)
from mpmath import iv, mp
iv.dps = 30
eta = iv.mpf('0.05'); BT = iv.mpf('9.6632')
def check(sig):
    sig = iv.mpf(sig); V0 = 1 + eta/sig
    kap = (1+eta)**2*BT/iv.log(V0); us = iv.exp(2/kap)
    lhs = (1 - us**-2) - kap*(iv.mpf(1)/4 - 1/(4*us**2) - iv.log(us)/(2*us**2))
    rhs = (BT-2)*((1+eta)/us**2 + BT/V0**2)
    return kap, us, lhs, rhs
for s in ['5.1e-5', '5e-5', '1e-5', '1e-8', '1e-12']:
    kap, us, lhs, rhs = check(s)
    print('sigma', s, 'kappa', kap, 'u*', us, 'u*<=V0', bool(us.b < (1+eta/iv.mpf(s)).a))
    print('   LHS', lhs, ' RHS', rhs, ' LHS>RHS:', bool(lhs.a > rhs.b))
