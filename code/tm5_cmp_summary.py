# Summary of the evidence for Conjecture 1 of Section 7 (the paragraph "The evidence: in 6,000 random draws ..."):
# reads tm5_cmp_1.json .. tm5_cmp_4.json, written by "python tm5_cmp.py SEED 1500" for SEED = 1, 2, 3, 4,
# and prints the number of draws, the share with mu > 0, the ranges of c_F and c_F/rho drawn, the number of draws
# that reverse a sign, and the smallest ratios (threshold in the draw)/(theta_P(S) or theta_E(S) of the limit family).
# Each record of the JSON files is [S, h, cF, rho, d, lam, dr, dg, tp, te, rp, re], where tp and te are the first
# grid points (80,001 points on [1, Bmax]) at which J_P and J_E are negative, and rp, re are tp and te divided by
# theta_P(S), theta_E(S) interpolated linearly on a grid of step 0.01 in S.
# Refinement: for the draws with the smallest ratios, theta_P(S) and theta_E(S) are recomputed at the draw's own S
# (tm5_lim.thP, thE: adaptive quadrature and a root finder), and the draw's own threshold is recomputed with the
# same functionals (tm5_thr.funcs) on a finer grid ending just beyond the old threshold, with the sign change
# located by linear interpolation between the two grid points around it.
import json, numpy as np
from tm5_thr import funcs
from tm5_lim import thP, thE

def load():
    rows = []
    for s in [1, 2, 3, 4]:
        rows += [(s, i, r) for i, r in enumerate(json.load(open('tm5_cmp_%d.json' % s)))]
    return rows

def refined_threshold(rec, which, n):
    S, h, cF, rho, d, lam, dr, dg, tp, te = rec[:10]
    t_old = tp if which == 'P' else te
    b, JP, JE = funcs(S, h, cF, rho, d, lam, dr, dg, Bmax=1.02 * t_old, n=n)
    J = JP if which == 'P' else JE
    i = np.where((J < 0) & (b > 1.01))[0]
    if not len(i): return np.inf
    i = i[0]
    return b[i - 1] + (b[i] - b[i - 1]) * J[i - 1] / (J[i - 1] - J[i])

if __name__ == '__main__':
    rows = load(); A = np.array([r for _, _, r in rows], dtype=float)
    S, h, cF, rho, d, lam = A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4], A[:, 5]
    tp, te, rp, re = A[:, 8], A[:, 9], A[:, 10], A[:, 11]
    print('number of draws:', len(A))
    print('share with mu > 0 (lam > 0): %d of %d = %.4f' % ((lam > 0).sum(), len(A), (lam > 0).mean()))
    print('c_F drawn: from %.4g to %.4g' % (cF.min(), cF.max()))
    print('c_F/rho drawn: from %.4g to %.4g' % ((cF / rho).min(), (cF / rho).max()))
    rev = np.isfinite(tp) | np.isfinite(te)
    print('draws that reverse a sign inside [1, Bmax]: %d  (P_M sign: %d, EPi sign: %d)' % (rev.sum(), np.isfinite(tp).sum(), np.isfinite(te).sum()))
    for name, R in [('P', rp), ('E', re)]:
        j = int(np.nanargmin(np.where(np.isfinite(R), R, np.inf)))
        print('smallest ratio %s: %.6f at S=%.6f (seed %d, draw %d)' % (name, R[j], S[j], rows[j][0], rows[j][1]))
    print('ratios below 1:')
    for name, R in [('P', rp), ('E', re)]:
        for j in np.where(R < 1)[0]:
            print('   %s ratio %.6f  seed %d draw %d  [S,h,cF,rho,d,lam,dr,dg,tp,te] = %s' % (
                name, R[j], rows[j][0], rows[j][1], ['%.6g' % v for v in A[j, :10]]))
    print()
    print('Refinement (theta at the draw\'s own S by quadrature and root finding; draw threshold on a finer grid)')
    for name, R, T, th in [('P', rp, tp, thP), ('E', re, te, thE)]:
        order = [j for j in np.argsort(np.where(np.isfinite(R), R, np.inf))[:10]]
        print('%s: seed draw  S          h           cF          mu>0  old ratio  old thr     theta(S) interp  theta(S) exact  thr n=400001  thr n=1000001  refined ratio' % name)
        for j in order:
            rec = A[j]; t_interp = T[j] / R[j]; t_exact = th(S[j])
            t4 = refined_threshold(rec, name, 400001); t10 = refined_threshold(rec, name, 1000001)
            print('   %d %4d  %.6f  %.4e  %.4e  %-5s %.6f   %.6f   %.8f       %.8f      %.8f     %.8f      %.7f' % (
                rows[j][0], rows[j][1], S[j], h[j], cF[j], bool(lam[j] > 0), R[j], T[j], t_interp, t_exact, t4, t10, t10 / t_exact))
