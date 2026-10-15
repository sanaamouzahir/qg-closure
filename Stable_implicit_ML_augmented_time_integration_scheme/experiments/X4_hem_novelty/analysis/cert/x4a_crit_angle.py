"""X4A: refined critical half-angle of sum-stability for the locked E (numerical, not a certificate).
Bisection in the angle for |z_L| on a dense grid in [2.5, 6]; 4000 locus angles.  Usage: python -I x4a_crit_angle.py"""
import sys, os
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'inputs', 'novelty')))
from common import *
import numpy as np
num = numerators()
def co(xv): return [pev(c, xv) for c in (E_C, num['P'], num['W1'], num['W0'], num['Wm'], num['Wd'])]
def minRe(xv, n=4000):
    E, P, W1, W0, Wm, Wd = co(xv); best = np.inf
    for zz in np.exp(-1j * np.linspace(1e-9, 2 * np.pi, n, endpoint=False)):
        r = np.roots([-Wd, -(W1 - xv * Wd) - W0 * zz - Wm * zz ** 2, (E + xv * W1) - (P - xv * W0) * zz + xv * Wm * zz ** 2])
        best = min(best, r.real.min())
    return best
res = []
for y in np.linspace(2.5, 6.0, 71):
    lo, hi = 75.0, 82.0
    for _ in range(22):
        mid = (lo + hi) / 2
        if minRe(-y * np.exp(1j * np.radians(mid))) < -1e-10 * max(1, y): hi = mid
        else: lo = mid
    res.append((lo, y))
print('min critical angle %.3f deg at |x|=%.3f' % min(res))
