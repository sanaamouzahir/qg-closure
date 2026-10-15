"""C9: (A) constants of the Prothero-Robinson theorem vs the C2 measurements;
     (B) boundary-locus proof of A-stability in z_N for each real z_L (rational coefficients);
     (C) history robustness: abrupt step change x4 mid-run, HER vs EAM4 (exact phi)."""
import numpy as np, math
from common import *
import c2_pr_scaling as pr

# ---------------------------------------------------------------- (A) PR constants
print("=== (A) Prothero-Robinson theorem: predicted vs measured (T=2, g = cos t + 0.3 sin 2t) ===")
t = 2.0
g4 = np.cos(t) + 0.3 * 16 * np.sin(2 * t)        # g''''
g5 = -np.sin(t) + 0.3 * 32 * np.cos(2 * t)       # g^(5)
print("  Stiffness in N (lamL=0):  HER error ~ (7/180) h^3 |g5| / lam^2   [from e = -8 tau/z^2, tau = (7/1440) h^5 g5]")
for h, lam in [(0.05, -1e3), (0.05, -1e4), (0.1, -1e3)]:
    pred = (7 / 180) * h ** 3 * abs(g5) / lam ** 2
    meas = pr.run('HER', 0.0, lam, h)
    print("    h=%.3f lam=%.0e: predicted %.2e  measured %.2e  ratio %.2f" % (h, lam, pred, meas, meas / pred))
print("  Stiffness in L (lamN=0):  HER ~ h^2 |g4| /(6 lam^2) ;  EAM4 ~ h^3 |g4| /(4 |lam|)")
for h, lam in [(0.05, -1e3), (0.025, -1e3), (0.05, -1e4)]:
    pH = h ** 2 * abs(g4) / (6 * lam ** 2); pA = h ** 3 * abs(g4) / (4 * abs(lam))
    mH = pr.run('HER', lam, 0.0, h); mA = pr.run('EAM4', lam, 0.0, h)
    print("    h=%.3f lam=%.0e: HER pred %.2e meas %.2e (%.2f) | EAM4 pred %.2e meas %.2e (%.2f)" % (h, lam, pH, mH, mH / pH, pA, mA, mA / pA))

# ---------------------------------------------------------------- (B) boundary locus
print("\n=== (B) boundary locus in z_N for fixed real z_L: min Re z over the locus (>= 0 <=> A-stable in z_N) ===")
num = numerators()
def coeffs(x):
    return (pev(E_C, x), pev(num['P'], x), pev(num['W1'], x), pev(num['W0'], x), pev(num['Wm'], x), pev(num['Wd'], x))
def locus_min_re(x, nth=3600):
    E, P, W1, W0, Wm, Wd = coeffs(x)
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    zeta = np.exp(1j * th)
    # [E - z W1 - z(x+z) Wd] zeta^2 - [P + z W0] zeta - z Wm = 0  -> quadratic in z:
    # (-Wd zeta^2) z^2 + (-W1 zeta^2 - x Wd zeta^2 - W0 zeta - Wm) z + (E zeta^2 - P zeta) = 0
    a = -Wd * zeta ** 2
    b = -W1 * zeta ** 2 - x * Wd * zeta ** 2 - W0 * zeta - Wm
    c = E * zeta ** 2 - P * zeta
    d = np.sqrt(b * b - 4 * a * c + 0j)
    z1 = (-b + d) / (2 * a); z2 = (-b - d) / (2 * a)
    re = np.concatenate([z1.real, z2.real])
    # exclude the trivial point zeta=1 -> z=0 (theta=0) when reporting the minimum away from the origin
    return re.min(), np.abs(np.concatenate([z1, z2])).min()
for x in [0.0, -1e-2, -0.1, -0.5, -1, -2, -5, -10, -30, -100, -1e3, -1e4]:
    mn, _ = locus_min_re(x)
    print("  z_L=%-8.0e  min Re z on locus = %+.3e   %s" % (x, mn, "OK (locus in Re z >= 0)" if mn > -1e-9 else "VIOLATION"))
# interior check point
E, P, W1, W0, Wm, Wd = coeffs(-1.0); z = -1.0
a = E - z * W1 - z * (-1 + z) * Wd; b = -(P + z * W0); c = -z * Wm
r = np.roots([a, b, c]); print("  interior check z_L=-1, z_N=-1: |roots| =", np.abs(r))

# ---------------------------------------------------------------- (C) abrupt step change
print("\n=== (C) history robustness: step h for t<1, then 4h for t in [1,2]; stiffness in L (lamL=-1e3), exact phi ===")
def run_switch(scheme, lamL, h1, h2, T1=1.0, T=2.0):
    g, gp, gpp = pr.g, pr.gp, pr.gpp
    N = lambda uu, tt: gp(tt) - lamL * g(tt)                      # lamN = 0
    Nd = lambda uu, tt: gpp(tt) - lamL * gp(tt)
    def weights(h):
        x = h * lamL
        if scheme == 'HER':
            W = exact_weights(x); return [float(np.real(W[k])) for k in ('exp', 'W_m1', 'W_0', 'W_1', 'W_d')]
        else:
            ws = [float(np.real(w)) for w in pr.eam_weights(x, [-2, -1, 0, 1])]; return [float(np.real(phi(0, x)))] + ws
    # phase 1: constant step h1 from exact start
    n1 = int(round(T1 / h1)); ts = [i * h1 for i in range(n1 + 1)]
    us = [g(0.0), g(h1)] + ([g(2 * h1)] if scheme == 'EAM4' else [])
    k0 = len(us) - 1
    for i in range(k0, n1):
        tn, tp = ts[i], ts[i + 1]
        if scheme == 'HER':
            ex, Wm, W0, W1, Wd = weights(h1)
            us.append(ex * us[-1] + h1 * (W0 * N(0, tn) + Wm * N(0, ts[i - 1]) + W1 * N(0, tp)) + h1 * h1 * Wd * Nd(0, tp))
        else:
            ex, w0, w1, w2, w3 = weights(h1)
            us.append(ex * us[-1] + h1 * (w0 * N(0, ts[i - 2]) + w1 * N(0, ts[i - 1]) + w2 * N(0, tn) + w3 * N(0, tp)))
    # phase 2: step h2, history taken from the h1 run at the right spacing? No: realistic restart = reuse the last values
    # as if they were spaced h2 (what a code does if it ignores the ratio). Also test the proper variable-step weights for HER.
    n2 = int(round((T - T1) / h2)); t0 = T1
    hist_t = [T1 - h2 * j for j in range(3, -1, -1)]     # pretend spacing h2: need N at T1 - h2, T1 - 2h2 ...
    # values available from phase 1 only at multiples of h1; use the true g there (consistent history) at the WRONG spacing h1
    # -> the history is N at T1 - h1, T1 - 2h1 but used as if at T1 - h2, ... : this is the 'ignores the ratio' error
    err_ignore = None
    for mode in ['ignore', 'proper']:
        u = us[-1]; tcur = T1
        hist = {}
        for i in range(n2):
            tn = tcur; tp = tcur + h2
            if scheme == 'HER':
                if mode == 'proper' and i == 0:
                    # variable-step Hermite with omega = h1/h2 for the first new step
                    w = h1 / h2
                    from fractions import Fraction as Fr
                    conds = [[1, -w, w * w, -w ** 3], [1, 0, 0, 0], [1, 1, 1, 1], [0, 1, 2, 3]]
                    Minv = np.linalg.inv(np.array(conds, dtype=float))
                    x = h2 * lamL
                    Wv = []
                    for j in range(4):
                        a = Minv @ np.eye(4)[j]
                        Wv.append(float(np.real(sum(a[k] * math.factorial(k) * phi(k + 1, x) for k in range(4)))))
                    ex = float(np.real(phi(0, x)))
                    u = ex * u + h2 * (Wv[0] * N(0, tn - h1) + Wv[1] * N(0, tn) + Wv[2] * N(0, tp)) + h2 * h2 * Wv[3] * Nd(0, tp)
                else:
                    ex, Wm, W0, W1, Wd = weights(h2)
                    tprev = tn - (h1 if i == 0 else h2)        # 'ignore': uses N at tn-h1 as if at tn-h2
                    u = ex * u + h2 * (W0 * N(0, tn) + Wm * N(0, tprev) + W1 * N(0, tp)) + h2 * h2 * Wd * Nd(0, tp)
            else:
                ex, w0, w1, w2, w3 = weights(h2)
                if mode == 'proper':
                    # proper variable-step Adams with the actual node positions
                    nodes = [-(2 * h1) / h2, -h1 / h2, 0, 1] if i == 0 else ([-(h1 + h2) / h2, -1, 0, 1] if i == 1 else [-2, -1, 0, 1])
                    x = h2 * lamL
                    ws = [float(np.real(wv)) for wv in pr.eam_weights(x, nodes)]
                    tt = [tn + nd * h2 for nd in nodes]
                    u = ex * u + h2 * sum(wv * N(0, tv) for wv, tv in zip(ws, tt))
                else:
                    tm2 = tn - (2 * h1 if i == 0 else (h1 + h2 if i == 1 else 2 * h2))
                    tm1 = tn - (h1 if i == 0 else h2)
                    u = ex * u + h2 * (w0 * N(0, tm2) + w1 * N(0, tm1) + w2 * N(0, tn) + w3 * N(0, tp))
            tcur = tp
        e = abs(u - g(T))
        if mode == 'ignore': err_ignore = e
        else: err_proper = e
    return err_ignore, err_proper
for h1 in [0.0125, 0.025]:
    h2 = 4 * h1
    eH = run_switch('HER', -1e3, h1, h2); eA = run_switch('EAM4', -1e3, h1, h2)
    print("  h: %.4f -> %.3f   HER: ratio-ignored %.3e, proper %.3e   |   EAM4: ratio-ignored %.3e, proper %.3e" % (h1, h2, eH[0], eH[1], eA[0], eA[1]))
print("  (reference: constant-step errors at h2 from test D: HER %.2e, EAM4 %.2e at h=0.05)" % (pr.run('HER', -1e3, 0.0, 0.05), pr.run('EAM4', -1e3, 0.0, 0.05)))
