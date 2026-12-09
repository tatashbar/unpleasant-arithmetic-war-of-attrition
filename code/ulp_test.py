# The float64 interval certificates assume that numpy's log and exp are accurate to within 4 units in the last
# place (ulp).  This program tests that assumption on the machine at hand against mpmath at 200 bits.
# It is a test at random points, not a proof.  Output: ulp_test.out.
import platform
import numpy as np, mpmath as mp
mp.mp.prec = 200
rng = np.random.default_rng(3)
print('platform:', platform.platform(), '| python', platform.python_version(), '| numpy', np.__version__)
def ulp_err(fn, mfn, xs):
    ys = fn(xs); worst = 0.0
    for x, y in zip(xs, ys):
        t = mfn(mp.mpf(float(x)))
        u = float(np.spacing(abs(float(y)))) if y != 0 else 5e-324
        worst = max(worst, float(abs(mp.mpf(float(y)) - t) / u))
    return worst
n = 60000
xs_log = np.concatenate([np.exp(rng.uniform(-30, 30, n)), 1 + rng.uniform(-1e-3, 1e-3, n // 3), rng.uniform(1, 12, n)])
xs_exp = np.concatenate([rng.uniform(-700, 50, n), rng.uniform(-40, 5, n), rng.uniform(-1e-3, 1e-3, n // 3)])
print('max error of numpy.log (array call) in ulp over %d points: %.3f' % (len(xs_log), ulp_err(np.log, mp.log, xs_log)))
print('max error of numpy.exp (array call) in ulp over %d points: %.3f' % (len(xs_exp), ulp_err(np.exp, mp.exp, xs_exp)))
