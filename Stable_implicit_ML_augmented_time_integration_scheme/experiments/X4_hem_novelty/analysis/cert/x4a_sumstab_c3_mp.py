"""X4A 2026-10-16, stage 2 of x4a_sumstab_c3.py: the float64 local maximisation in stage 1 chases roundoff at
|z_L| ~ 1e5-1e7 (its float maxima 1.03 / 1.007 recompute to 1 - 1e-12 / 1 - 1e-9 at 60 digits). Here the
objective itself is evaluated in mpmath (40 digits), so the optimiser cannot be fooled by cancellation:
   maximise  g = (max|zeta| - 1) / delta   over (phi in [0, 90] deg, log10 |z_L|, y), on the line s = -delta + i y,
for delta in {1e-9, 1e-6, 1e-3, 1e-1}. A witness needs g > 1e-9/delta > 0; g < 0 everywhere means no witness.
|z_L| clipped to [1e-6, 1e8] (beyond, the scheme is in its stiff limit, covered by the proof); working precision
30 + 5 log10|z_L| digits. Seeds: a log grid in |z_L| x phi (incl. 88-90 deg) x y. Usage: python -I x4a_sumstab_c3_mp.py
"""
import json, importlib.util, os, time
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.optimize import minimize

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('c3', os.path.join(here, 'x4a_sumstab_c3.py'))
c3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(c3)
mp.mp.dps = 40


def run(S, deltas=(1e-9, 1e-6, 1e-3, 1e-1)):
    out = {}
    for dl in deltas:
        def g(p):
            phi = min(90.0, max(0.0, p[0])); lr = min(8.0, max(-6.0, p[1]))
            with mp.workdps(30 + int(5 * max(0.0, lr))):      # guard cancellation: z_N = s - z_L, |z_L|^3 terms
                r = mp.mpf(10) ** mp.mpf(lr)
                zl = r * mp.expj(mp.radians(180 - mp.mpf(phi)))
                zn = mp.mpc(-dl, p[2]) - zl
                return float((S.rho_mp(zl, zn) - 1) / dl)
        best = (-np.inf, None); nseed = 0
        for phi in (0, 30, 60, 75, 80, 85, 88, 89, 89.5, 89.9, 90):
            for lr in (-3, -1, 0, 0.5, 1, 2, 4, 6):
                for y in (-30, -3, -1, -0.1, 0.1, 1, 3, 30):
                    nseed += 1
                    v0 = g([phi, lr, y])
                    if v0 < best[0] - 5 and nseed > 50:
                        continue
                    res = minimize(lambda p: -g(p), [phi, lr, y], method='Nelder-Mead',
                                   options=dict(xatol=1e-9, fatol=1e-12, maxiter=600))
                    if -res.fun > best[0]:
                        best = (-res.fun, [min(90.0, max(0.0, res.x[0])), 10 ** min(8.0, max(-6.0, res.x[1])), res.x[2]])
        phi, r, y = best[1]
        zl = mp.mpf(r) * mp.expj(mp.radians(180 - mp.mpf(phi)))
        with mp.workdps(100):
            rho = S.rho_mp(zl, mp.mpc(-dl, y) - zl)
        out[f'{dl:g}'] = dict(max_g=best[0], phi_deg=phi, r=r, y=y, rho_100digits=mp.nstr(rho, 25), seeds=nseed)
        print(dl, out[f'{dl:g}'], flush=True)
    return out


def main():
    t0 = time.time()
    from fractions import Fraction as Fr
    e_lane = Fr(-0.032761268057629855)
    rep = {}
    for name, e in (('cubic e=-1/32', sp.Rational(-1, 32)),
                    ('cubic lane e=-0.0327613', sp.Rational(e_lane.numerator, e_lane.denominator))):
        S = c3.Scheme(name, c3.numerators(c3.cubic_E(e), c3.DEG3))
        print(name, flush=True)
        rep[name] = run(S)
    rep['runtime_s'] = time.time() - t0
    with open(os.path.join(here, 'x4a_sumstab_c3_mp.json'), 'w') as fh:
        json.dump(rep, fh, indent=1, default=str)
    print('done', rep['runtime_s'])


if __name__ == '__main__':
    main()
