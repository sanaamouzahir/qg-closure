"""X3 item 5: order of the ramp + Taylor (ts1) start defect (spec X3 v1 section 6).  numpy / scipy, float64, laptop.

The locked step (LOCKED_SCHEME section 2; independent numpy rewrite of e8_formulas F8 / Lhs8, Horner in X = dt L):
  G(u) = sum_k X^k [E_k u - dt W1_k N(u) - dt^2 Wd_k Ndot(u)] - sum_k X^k [P_k u_n + dt Wn_k N_n + dt Wm_k N_{n-1}]
  N(u) = f(u) - L u,  Ndot(u) = J(u) f(u) - L f(u),  L = exact Jacobian of the stiff ('heat') part at u_n,
  history N re-formed with the step's L.  Coefficients: pe_pfloor (E27 results/O1/sets).  Solved tight (no E1: only
  the start is measured): P1 by exact Newton (dG/du by complex step on G); P2 by the production chord
  A = E(X) - dt EW1(X)(J - L) - dt^2 EWd(X)(J - L) J (re-formed every iterate, backtracking on |G|), switching to a
  central-difference dG/du after FD_NEWTON_AFTER passes; stop at |G| <= G_TOL |F| or update <= DU_TOL |u| (the residual
  of a stiff step carries Horner round-off ~ eps |x|^5 c_5); an unconverged step returns NaN (never reported as a number).
The ramp (e31_run.py:283-289, 902-913): sizes h_r, h_r, 2h_r, ..., dt/2 (K + 1 steps, sum dt), h_r = dt / 2^K,
  K = max(1, ceil(log2(M / 8))) under the production rule (M = dt / h_RK3);  first step: ts1 history
  u_{-1} = u_0 - h_r f_0, f_{-1} = f_0 - h_r J f_0  (N_{-1} = N_0 - h_r Ndot_0 exactly);  later ramp steps: history
  (u_0, f_0) and the previous ramp state (spacing = the step's size).
  'oracle' arm: the first step reads the EXACT history u(t_0 - h_r), f(u(t_0 - h_r)) -> isolates the ts1 contribution.
Measured: delta_start(dt) = |u_ramp(t_0 + dt) - u_ref(t_0 + dt)| (scheme norm: per-field max-scaled rms; scalar: abs),
  its order fitted over dt ladders for fixed K = 1, 2, 3 and for the production rule; beside it the one-step local error
  of the regular step from exact history (the 7/1440 dt^5 N^(4) scale).
Prediction (spec 6.1): delta_start ~ h_r W_{n-1}(x) (h_r^2 / 2) N''_0 = (1/96) h_r^3 N''_0 at x = 0.
Problems: P1 scalar Prothero-Robinson + eps u^2;  P2 1D periodic nonlinear heat kappa0 T^3 (production CENTRAL4 stencil)
  + 4th-order central advection.  References: scipy Radau (rtol REF_RTOL), convergence shown by the rtol/10 rerun.
Unit checks: (U1) scalar amplification P/E on u' = lam u; (U2) cubic exactness (u = t^J, J = 0..3, exact history) to
  1e-13 for x in {0, -1, -10, -100, -1000}; (U3) known answer: lam = 0, u' = g'(t): delta_start = h_r^3 g'''(0) / 96 +
  O(h_r^4) -> ratio -> 1 and fitted order 3 (the order-fit code path).
Usage: python x3_start.py  -> results/start_report.json
"""
import json
import math
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
X3 = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.dirname(X3)
OUT = os.path.join(HERE, "results")
SET = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json")

G_TOL = 1e-13            # chord-Newton stop |G| <= G_TOL |F|
NEWTON_MAX = 80
BACKTRACK_MAX = 40
FD_NEWTON_AFTER = 8     # P2: chord passes before switching to the central-difference Newton matrix
FD_NEWTON_H = 1e-6
DU_TOL = 1e-12          # ... or when the chord update is below DU_TOL |u| (round-off; the production E36 'update
                        # round-off' notion), whichever first
G_ACCEPT = 1e-12        # a step counts as solved when |G| <= G_ACCEPT |F| (else its state is NaN: not reported)
REF_RTOL = 1e-13         # Radau reference
REF_ATOL = 1e-15
H_RAMP = 8.0             # production K rule constant (e31_run.py H_RAMP)
CS = 1e-30               # complex step
RK3_STAB = 2.51          # E13 convention h_RK3 = 0.9 * min(dx / |a|, 2.51 / |lam|max)
RK3_SAFE = 0.9

W = json.load(open(SET))
EC, PC, W1, WN, WM, WD = (np.array(W[k], dtype=float) for k in ("E", "P", "Wnp1", "Wn", "Wnm1", "Wd"))


def K_rule(M):
    return max(1, int(math.ceil(math.log2(M / H_RAMP)))) if M > 0 else 1


def horner(Lop, vecs, dt):
    acc = vecs[-1]
    for v in vecs[-2::-1]:
        acc = v + dt * Lop(acc)
    return acc


def c(cs, k):
    return cs[k] if k < len(cs) else 0.0


class Problem:
    """f(u), J(u) (dense / scalar), Jl(u) (stiff-part Jacobian -> L), norm."""
    scalar = False


class P1(Problem):
    exact_newton = True
    """u' = lam (u - g(t)) + g'(t) + eps u^2 ; stiff part lam u (L = lam), N = g' - lam g + eps u^2 (non-autonomous:
    t carried as a state component with t' = 1 so f(u) is autonomous and Ndot includes the explicit t-dependence)."""
    scalar = True

    def __init__(self, lam, eps, g=np.sin, dg=np.cos):
        self.lam, self.eps, self.g, self.dg = lam, eps, g, dg

    def f(self, u):                       # u = [y, t]
        y, t = u[0], u[1]
        return np.array([self.lam * (y - self.g(t)) + self.dg(t) + self.eps * y * y, 1.0 + 0 * t])

    def J(self, u):
        y, t = u[0], u[1]
        # d/dt [lam (y - sin t) + cos t] = -lam cos t - sin t   (g = sin)
        return np.array([[self.lam + 2 * self.eps * y, -self.lam * self.dg(t) - self.g(t)], [0.0, 0.0]])

    def Jl(self, u):
        return np.array([[self.lam, 0.0], [0.0, 0.0]])

    def norm(self, e):                   # reported error: the y component
        return abs(e[0])

    def merit(self, e):                  # Newton merit / stop: ALL components (y and the carried t)
        return float(np.sqrt(np.sum(np.asarray(e, dtype=float) ** 2)))


class P2(Problem):
    fd_newton = True
    """1D periodic T_t = -a D T + d-( kappa(F T) G4 T )/dx, kappa = k0 T^3, the production CENTRAL4 heat stencil
    (face T with clamp, 4th-order face gradient, flux difference); D = 4th-order central first derivative."""

    def __init__(self, N, k0, a):
        self.N, self.k0, self.a = N, k0, a
        self.dx = 1.0 / N
        self.clamp = float(np.finfo(np.float64).eps)

    def heat(self, T):
        dx = self.dx
        tf = (-np.roll(T, 1) + 9 * T + 9 * np.roll(T, -1) - np.roll(T, -2)) / 16.0
        tf = np.where(np.real(tf) <= 0.0, self.clamp, tf)
        g = (np.roll(T, 1) - 27 * T + 27 * np.roll(T, -1) - np.roll(T, -2)) / (24 * dx)
        fl = self.k0 * tf ** 3 * g
        return (fl - np.roll(fl, 1)) / dx

    def adv(self, T):
        dx = self.dx
        return -self.a * (np.roll(T, 2) - 8 * np.roll(T, 1) + 8 * np.roll(T, -1) - np.roll(T, -2)) / (12 * dx)

    def f(self, T):
        return self.heat(T) + self.adv(T)

    def _jac(self, fun, T):
        n = len(T)
        Jm = np.zeros((n, n))
        for k in range(n):
            v = np.array(T, dtype=complex)
            v[k] += 1j * CS
            Jm[:, k] = np.imag(fun(v)) / CS
        return Jm

    def J(self, T):
        return self._jac(self.f, T)

    def Jl(self, T):
        return self._jac(self.heat, T)

    def norm(self, e):
        return float(np.sqrt(np.mean(e ** 2)))

    def merit(self, e):
        return self.norm(e)


# ---------------------------------------------------------------------------------------------------- the step
def step(prob, dt, un, fn, unm1, fnm1, u0=None):
    """One locked step from (u_{n-1}, f_{n-1}), (u_n, f_n) at spacing dt.  Returns (u_{n+1}, info)."""
    Lm = prob.Jl(un)
    Lop = lambda v: Lm @ v
    Nn = fn - Lop(un)
    Nm = fnm1 - Lop(unm1)
    F = horner(Lop, [c(PC, k) * un + dt * c(WN, k) * Nn + dt * c(WM, k) * Nm for k in range(5)], dt)
    nF = max(prob.merit(F), 1e-300)
    n = len(un)
    I = np.eye(n)
    X = dt * Lm

    def mpoly(cs):
        acc = cs[-1] * I
        for cc in cs[-2::-1]:
            acc = cc * I + X @ acc
        return acc
    Em, EW1m, EWdm = mpoly(EC), mpoly(W1), mpoly(WD)
    u = np.array(un if u0 is None else u0, dtype=float)

    def resid(u):
        fu = prob.f(u)
        Ju = prob.J(u)
        Nu = fu - Lop(u)
        Ndu = Ju @ fu - Lop(fu)
        Lhs = horner(Lop, [c(EC, k) * u - dt * c(W1, k) * Nu - dt ** 2 * c(WD, k) * Ndu for k in range(6)], dt)
        return Lhs - F, Ju
    G, Ju = resid(u)
    g = prob.merit(G)
    hist = [g / nF]
    nback = 0
    dsmall = False
    for it in range(NEWTON_MAX):
        if not np.isfinite(g):                             # L016: report, never pass a NaN on as a number
            break
        if g <= G_TOL * nF:
            break
        if getattr(prob, "exact_newton", False):          # P1: exact dG/du by complex step on G (2 x 2; the
            A = np.zeros((n, n))                           # chord drops the f'' term, which couples the carried t)
            for k in range(n):
                uc = np.array(u, dtype=complex)
                uc[k] += 1j * CS
                A[:, k] = np.imag(resid(uc)[0]) / CS
        elif getattr(prob, "fd_newton", False) and it >= FD_NEWTON_AFTER:   # P2: the chord stalls at large x
            A = np.zeros((n, n))                           # (f'' dropped): central-difference dG/du after
            for k in range(n):                             # FD_NEWTON_AFTER chord passes (G itself stays exact)
                hk = FD_NEWTON_H * (1.0 + abs(u[k]))
                up, um = u.copy(), u.copy()
                up[k] += hk
                um[k] -= hk
                A[:, k] = (resid(up)[0] - resid(um)[0]) / (2 * hk)
        else:
            A = Em - dt * EW1m @ (Ju - Lm) - dt ** 2 * EWdm @ ((Ju - Lm) @ Ju)
        du = np.linalg.solve(A, G)
        if prob.merit(du) <= DU_TOL * max(prob.merit(u), 1e-300):   # update at round-off: solved (|G| itself
            dsmall = True                                          # carries Horner round-off ~ eps |x|^5 c_5)
            break
        al = 1.0
        for _ in range(BACKTRACK_MAX):                     # backtracking on |G| (solve robustness, not the scheme)
            un_ = u - al * du
            Gn, Jn = resid(un_)
            gn = prob.merit(Gn)
            if np.isfinite(gn) and (gn < g or getattr(prob, "exact_newton", False)):
                break                                      # exact Newton (P1): full steps (the merit may rise
                                                           # once while the carried t is corrected)
            al *= 0.5
            nback += 1
        else:
            break
        u, G, Ju, g = un_, Gn, Jn, gn
        hist.append(g / nF)
    conv = bool(np.isfinite(hist[-1]) and (hist[-1] <= G_ACCEPT or dsmall))
    if not conv:
        return u * np.nan, {"its": it, "rel_res": float(hist[-1]), "converged": False, "backtracks": nback}
    return u, {"its": it, "rel_res": float(hist[-1]), "converged": True, "backtracks": nback, "update_roundoff": dsmall}


def ramp(prob, dt, K, u0, hist0=None):
    """Production ramp over [t0, t0 + dt]; hist0 = (u_{-1}, f_{-1}) exact for the oracle arm, else ts1."""
    hr = dt / 2 ** K
    f0 = prob.f(u0)
    if hist0 is None:
        Jf0 = prob.J(u0) @ f0
        um1, fm1 = u0 - hr * f0, f0 - hr * Jf0
    else:
        um1, fm1 = hist0
    sizes = [hr, hr] + [hr * 2 ** j for j in range(1, K)]
    assert abs(sum(sizes) - dt) <= 1e-14 * dt and len(sizes) == K + 1
    u, infos = u0, []
    u, inf = step(prob, sizes[0], u0, f0, um1, fm1)
    infos.append(dict(inf, u_first=u.copy()))             # state at t0 + h_r (spec 8.4 direct test)
    for h in sizes[1:]:
        u, inf = step(prob, h, u, prob.f(u), u0, f0)
        infos.append(inf)
    return u, infos


def fit_order(hs, es):
    hs, es = np.asarray(hs, float), np.asarray(es, float)
    m = np.isfinite(es) & (es > 0)
    if np.sum(m) < 2:
        return float("nan"), []
    p = np.polyfit(np.log(hs[m]), np.log(es[m]), 1)[0]
    pair = [float(np.log(es[i] / es[i + 1]) / np.log(hs[i] / hs[i + 1])) for i in range(len(hs) - 1)
            if m[i] and m[i + 1]]
    return float(p), pair


# ---------------------------------------------------------------------------------------------------- references
def ref_solve(prob, u0, t_end, rtol=REF_RTOL, t_eval=None):
    if prob.scalar:
        fun = lambda t, u: prob.f(u)
        jac = lambda t, u: prob.J(u)
    else:
        fun = lambda t, u: prob.f(u)
        jac = lambda t, u: prob.J(u)
    s = solve_ivp(fun, (0.0, t_end), u0, method="Radau", rtol=rtol, atol=REF_ATOL, jac=jac, t_eval=t_eval,
                  dense_output=True)
    assert s.success, s.message
    return s


# ---------------------------------------------------------------------------------------------------- unit checks
def unit_checks():
    out = {}
    # U1: u' = lam u (N = 0): one step = P/E (x) u_n
    worst = 0.0
    for x in (0.0, -0.5, -3.0, -40.0, -900.0):
        pr = P1(lam=x / 0.3, eps=0.0, g=lambda t: 0 * t, dg=lambda t: 0 * t)
        dt = 0.3
        un = np.array([1.0, 0.0])
        um1 = np.array([1.0, -dt])                        # N_{n-1} = 0 whatever u_{n-1} (f = lam u)
        u1, _ = step(pr, dt, un, pr.f(un), um1, pr.f(um1))
        R = np.polyval(PC[::-1], x) / np.polyval(EC[::-1], x)
        worst = max(worst, abs(u1[0] - R))
    out["U1_PE_amplification"] = worst
    print("U1 scalar amplification: |u1 - P/E(x)| max %.2e" % worst)
    assert worst < 1e-13
    # U2: cubic exactness from exact history (t carried as state: N(t) explicit through u[1])
    worst = 0.0
    for x in (0.0, -1.0, -10.0, -100.0, -1000.0):
        for Jp in range(4):
            dt = 0.37
            lam = x / dt
            ue = lambda t: t ** Jp
            due = lambda t: Jp * t ** (Jp - 1) if Jp else 0.0 * t
            d2ue = lambda t: Jp * (Jp - 1) * t ** (Jp - 2) if Jp > 1 else 0.0 * t
            pr = P1(lam=lam, eps=0.0, g=ue, dg=due)

            def Jfix(u, pr=pr, d2ue=d2ue, due=due, lam=lam):
                return np.array([[lam, -lam * due(u[1]) + d2ue(u[1])], [0.0, 0.0]])
            pr.J = Jfix
            t0 = 0.6
            un = np.array([ue(t0), t0])
            um1 = np.array([ue(t0 - dt), t0 - dt])
            u1, inf = step(pr, dt, un, pr.f(un), um1, pr.f(um1))
            worst = max(worst, abs(u1[0] - ue(t0 + dt)) / max(1.0, abs(ue(t0 + dt))))
    out["U2_cubic_exact"] = worst
    print("U2 cubic exactness (J = 0..3, x in {0,-1,-10,-100,-1000}): max rel err %.2e" % worst)
    assert worst < 1e-13
    # U3: known answer lam = 0, u' = g'(t), g = sin(t + 0.3): delta_start = h_r^3 g'''(t0) / 96 + O(h_r^4)
    g = lambda t: np.sin(t + 0.3)
    dg = lambda t: np.cos(t + 0.3)
    pr = P1(lam=0.0, eps=0.0, g=g, dg=dg)

    def J3(u):
        return np.array([[0.0, -np.sin(u[1] + 0.3)], [0.0, 0.0]])
    pr.J = J3
    hs, es, ratio = [], [], []
    for dt in (0.4, 0.2, 0.1, 0.05, 0.025):
        K = 1
        hr = dt / 2 ** K
        u, _ = ramp(pr, dt, K, np.array([g(0.0), 0.0]))
        e = u[0] - g(dt)
        pred = hr ** 3 * (-np.cos(0.3)) / 96.0             # g''' = -cos
        hs.append(dt)
        es.append(abs(e))
        ratio.append(float(e / pred))
    p, pair = fit_order(hs, es)
    out["U3_known_answer"] = {"dt": hs, "delta": es, "ratio_to_hr3_gddd_over_96": ratio, "order": p, "pair": pair}
    print("U3 known answer (lam = 0, K = 1): order %.3f pairs %s ratios to h_r^3 g'''/96 %s" % (
        p, ["%.3f" % v for v in pair], ["%.4f" % v for v in ratio]))
    assert abs(p - 3.0) < 0.05 and abs(ratio[-1] - 1.0) < 0.05
    return out


# ---------------------------------------------------------------------------------------------------- experiments
def run_P1():
    """Fixed x = dt lam families (lam ~ 1/dt: the problem stiffens as dt falls, and N = g' - lam g + eps u^2 carries lam,
    so N'' ~ lam and the ts1 defect h_r^3 N'' / 96 ~ h^2 at fixed x: an order statement uniform in stiffness) and
    fixed-lam families (classical order at fixed stiffness); eps = 0.5, g = sin(t + 0.3)."""
    res = {}
    g = lambda t: np.sin(t + 0.3)
    dg = lambda t: np.cos(t + 0.3)
    dts = (0.2, 0.1, 0.05, 0.025, 0.0125)
    fams = [("x=%g" % x, x, None) for x in (0.0, -1.0, -10.0, -100.0, -2000.0)] +            [("lam=%g" % l, None, l) for l in (-1e2, -1e4)]
    for key, x, lam_fixed in fams:
        row = {}
        for arm in ("K1", "K2", "K3", "oracle_K1", "oracle_K3"):
            K = int(arm[-1])
            hs, es, it_ok = [], [], True
            for dt in dts:
                lam = x / dt if lam_fixed is None else lam_fixed
                pr = P1(lam=lam, eps=0.5, g=g, dg=lambda t: np.cos(t + 0.3))

                def Jg(u, pr=pr, lam=lam):
                    return np.array([[lam + 2 * pr.eps * u[0], -lam * np.cos(u[1] + 0.3) - np.sin(u[1] + 0.3)],
                                     [0.0, 0.0]])
                pr.J = Jg
                # reference from t = -dt (so u(t0 - h_r) is available for the oracle) with u(-dt) = g(-dt)
                tm = -dt
                fun = lambda t, u: pr.f(u)
                s = solve_ivp(fun, (tm, dt), np.array([g(tm), tm]), method="Radau", rtol=REF_RTOL, atol=REF_ATOL,
                              jac=lambda t, u: pr.J(u), dense_output=True)
                s2 = solve_ivp(fun, (tm, dt), np.array([g(tm), tm]), method="Radau", rtol=REF_RTOL * 10,
                               atol=REF_ATOL * 10, jac=lambda t, u: pr.J(u), dense_output=True)
                u0 = s.sol(0.0)
                u0[1] = 0.0
                hr = dt / 2 ** K
                hist0 = None
                if arm.startswith("oracle"):
                    um1 = s.sol(-hr)
                    um1[1] = -hr
                    hist0 = (um1, pr.f(um1))
                u, infos = ramp(pr, dt, K, u0, hist0)
                it_ok &= all(i["converged"] for i in infos)
                ue = s.sol(dt)[0]
                refd = abs(s2.sol(dt)[0] - ue)
                hs.append(dt)
                es.append(abs(u[0] - ue))
                row.setdefault("ref_selfdiff_max", 0.0)
                row["ref_selfdiff_max"] = max(row["ref_selfdiff_max"], float(refd))
            p, pair = fit_order(hs, es)
            row[arm] = {"dt": hs, "delta": es, "order": p, "pair": pair, "newton_converged": bool(it_ok)}
        res[key] = row
        print("P1 %s: %s (ref self-diff max %.1e)" % (key, "  ".join(
            "%s order %.2f [%.1e..%.1e]" % (k, v["order"], v["delta"][0], v["delta"][-1])
            for k, v in row.items() if isinstance(v, dict)), row["ref_selfdiff_max"]))
    return res


def run_P2(N=64):
    """1D nonlinear heat + advection.  T0 = 1 + 0.5 exp(-(d/0.1)^2) evolved by the reference for t_s (developed); then
    the ramp from t_s.  Ladder in M = dt / h_RK3; arms: production K rule, fixed K = 1, 2, 3, oracle (production K)."""
    xg = (np.arange(N) + 0.5) / N
    d = np.minimum(np.abs(xg - 0.5), 1 - np.abs(xg - 0.5))
    T_init = 1.0 + 0.5 * np.exp(-(d / 0.1) ** 2)
    pr = P2(N, k0=2e-3, a=0.3)
    lam = np.linalg.eigvals(pr.Jl(T_init))
    lmax = float(np.max(np.abs(lam)))
    h_rk3 = RK3_SAFE * min(pr.dx / pr.a, RK3_STAB / lmax)
    Ms = (2, 4, 8, 16, 32, 64, 128)
    t_s = 0.05
    tmax = Ms[-1] * h_rk3
    s = ref_solve(pr, T_init, t_s + tmax)
    s2 = ref_solve(pr, T_init, t_s + tmax, rtol=REF_RTOL * 10)
    u0 = s.sol(t_s)
    res = {"N": N, "k0": pr.k0, "a": pr.a, "h_rk3": h_rk3, "lam_max": lmax, "t_s": t_s}
    for arm in ("prod", "K1", "K2", "K3", "oracle_prod", "oracle_K1"):
        hs, es, Ks, refd, x_max, ok = [], [], [], [], [], True
        for M in Ms:
            dt = M * h_rk3
            K = K_rule(M) if arm.endswith("prod") else int(arm[-1])
            hr = dt / 2 ** K
            hist0 = None
            if arm.startswith("oracle"):
                um1 = s.sol(t_s - hr)
                hist0 = (um1, pr.f(um1))
            u, infos = ramp(pr, dt, K, u0, hist0)
            ok &= all(i["converged"] for i in infos)
            ue = s.sol(t_s + dt)
            hs.append(dt)
            es.append(pr.norm(u - ue))
            Ks.append(K)
            refd.append(pr.norm(s2.sol(t_s + dt) - ue))
            x_max.append(dt * lmax)
        p, pair = fit_order(hs, es)
        res[arm] = {"M": list(Ms), "dt": hs, "K": Ks, "x_max": x_max, "delta": es, "order": p, "pair": pair,
                    "ref_selfdiff": refd, "newton_converged": bool(ok)}
        print("P2 %-11s order %.2f pairs %s delta %s (ref self-diff max %.1e)" % (
            arm, p, ["%.2f" % v for v in pair], ["%.2e" % v for v in es], max(refd)))
    # one regular step from exact history (local-error scale)
    loc = []
    for M in Ms:
        dt = M * h_rk3
        um1, un = s.sol(t_s - dt), s.sol(t_s)
        u1, _ = step(pr, dt, un, pr.f(un), um1, pr.f(um1))
        loc.append(pr.norm(u1 - s.sol(t_s + dt)))
    res["one_step_local"] = {"dt": [M * h_rk3 for M in Ms], "err": loc, "order": fit_order([M * h_rk3 for M in Ms],
                                                                                          loc)[0]}
    print("P2 one regular step (exact history): %s order %.2f" % (["%.2e" % v for v in loc],
                                                                  res["one_step_local"]["order"]))
    return res


# ---------------------------------------------------------------------------------------------------- spec 8.4 direct test
def Wm_ratio(x):
    """W_{n-1}(x) / W_{n-1}(0) = (EW_{n-1}(x) / E(x)) / (-1/48)."""
    return (np.polyval(WM[::-1], x) / np.polyval(EC[::-1], x)) / WM[0]


def direct_P1():
    """delta_1 = u_ts1(t0 + h_r) - u_oracle(t0 + h_r) (first ramp step only differs in the history) and the same
    difference at t0 + dt; prediction (1/96) h_r^3 N''_0 W(x_r)/W(0), x_r = lam h_r.  Families: non-stiff lam = 0
    (eps = 0.5: N'' carries the nonlinearity), lam = -1e2, -1e4 (stiff damping).  K = 1 and 3."""
    out = {}
    g = lambda t: np.sin(t + 0.3)
    for lam in (0.0, -1e2, -1e4):
        for K in (1, 3):
            rows = []
            for dt in (0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625):
                pr = P1(lam=lam, eps=0.5, g=g, dg=lambda t: np.cos(t + 0.3))

                def Jg(u, pr=pr, lam=lam):
                    return np.array([[lam + 2 * pr.eps * u[0], -lam * np.cos(u[1] + 0.3) - np.sin(u[1] + 0.3)],
                                     [0.0, 0.0]])
                pr.J = Jg
                hr = dt / 2 ** K
                tm = -dt
                s = solve_ivp(lambda t, u: pr.f(u), (tm, dt), np.array([g(tm), tm]), method="Radau", rtol=REF_RTOL,
                              atol=REF_ATOL, jac=lambda t, u: pr.J(u), dense_output=True)
                u0 = s.sol(0.0)
                u0[1] = 0.0
                um1 = s.sol(-hr)
                um1[1] = -hr
                ua, ia = ramp(pr, dt, K, u0)
                ub, ib = ramp(pr, dt, K, u0, (um1, pr.f(um1)))
                d1 = ia[0]["u_first"][0] - ib[0]["u_first"][0]
                dend = ua[0] - ub[0]
                y, t = u0[0], 0.0
                yp = pr.f(u0)[0]
                ypp = (lam + 2 * pr.eps * y) * yp + (-lam * np.cos(t + 0.3) - np.sin(t + 0.3))
                Ndd = -lam * (-np.sin(t + 0.3)) + (-np.cos(t + 0.3)) + pr.eps * (2 * yp * yp + 2 * y * ypp)
                xr = lam * hr
                pred = hr ** 3 * Ndd / 96.0 * Wm_ratio(xr)
                rows.append({"dt": dt, "h_r": hr, "x_r": xr, "delta_1": float(d1), "delta_end": float(dend),
                             "pred": float(pred), "ratio": float(d1 / pred) if pred != 0 else float("nan"),
                             "W_ratio": float(Wm_ratio(xr)), "Ndd0": float(Ndd),
                             "err_ts1_end": float(abs(ua[0] - s.sol(dt)[0])),
                             "err_oracle_end": float(abs(ub[0] - s.sol(dt)[0]))})
            hrs = [r["h_r"] for r in rows]
            p, pair = fit_order(hrs, [abs(r["delta_1"]) for r in rows])
            pw, _ = fit_order(hrs, [abs(r["delta_1"] / r["W_ratio"]) for r in rows])
            ok = abs(p - 3.0) <= 0.1 and abs(rows[-1]["ratio"] - 1.0) <= 0.1 if lam == 0.0 else None
            out["lam=%g,K=%d" % (lam, K)] = {"rows": rows, "order_delta1": p, "pairs": pair,
                                              "order_delta1_over_Wratio": pw, "pass_8_4": ok}
            print("direct P1 lam %g K %d: order(delta_1) %.3f, order(delta_1 / W-ratio) %.3f, ratio to prediction %s,"
                  " delta_end/delta_1 %s%s" % (lam, K, p, pw, ["%.4f" % r["ratio"] for r in rows],
                                               ["%.3f" % (r["delta_end"] / r["delta_1"]) for r in rows],
                                               "  PASS(8.4)" if ok else ("  FAIL(8.4)" if ok is False else "")))
    return out


def direct_P2(N=64):
    """The same on the 1D heat problem.  Vector prediction (leading order, chord coupling dropped):
    pred = E(X_r)^-1 h_r EW_{n-1}(X_r) (h_r^2 / 2) N''_0 ... with the sign of the ts1 defect, X_r = h_r L_0,
    N''_0 = d^2/dt^2 [f(u(t)) - L_0 u(t)] at t_s by a 4th-order central difference of the reference (eta = h_RK3 / 4 and
    h_RK3 / 2 compared).  Ladder: M in {1/16 .. 1} (x_r -> 0) and {2 .. 32}; K = 1 (production rule for M <= 16)."""
    xg = (np.arange(N) + 0.5) / N
    d = np.minimum(np.abs(xg - 0.5), 1 - np.abs(xg - 0.5))
    T_init = 1.0 + 0.5 * np.exp(-(d / 0.1) ** 2)
    pr = P2(N, k0=2e-3, a=0.3)
    lmax = float(np.max(np.abs(np.linalg.eigvals(pr.Jl(T_init)))))
    h_rk3 = RK3_SAFE * min(pr.dx / pr.a, RK3_STAB / lmax)
    t_s = 0.05
    Ms = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    s = ref_solve(pr, T_init, t_s + Ms[-1] * h_rk3 + 1e-3)
    u0 = s.sol(t_s)
    L0 = pr.Jl(u0)
    Nf = lambda t: pr.f(s.sol(t)) - L0 @ s.sol(t)

    def Ndd(eta):
        return (-Nf(t_s + 2 * eta) + 16 * Nf(t_s + eta) - 30 * Nf(t_s) + 16 * Nf(t_s - eta) - Nf(t_s - 2 * eta)) / (
            12 * eta * eta)
    N2a, N2b = Ndd(h_rk3 / 4), Ndd(h_rk3 / 2)
    fd_consist = float(np.linalg.norm(N2a - N2b) / np.linalg.norm(N2a))
    rows = []
    I = np.eye(N)
    for M in Ms:
        dt = M * h_rk3
        K = 1
        hr = dt / 2
        um1 = s.sol(t_s - hr)
        ua, ia = ramp(pr, dt, K, u0)
        ub, ib = ramp(pr, dt, K, u0, (um1, pr.f(um1)))
        d1 = ia[0]["u_first"] - ib[0]["u_first"]
        X = hr * L0

        def mp(cs):
            acc = cs[-1] * I
            for cc in cs[-2::-1]:
                acc = cc * I + X @ acc
            return acc
        pred = np.linalg.solve(mp(EC), hr * (mp(WM) @ (-(hr ** 2) / 2 * N2a)))
        cos = float(d1 @ pred / (np.linalg.norm(d1) * np.linalg.norm(pred)))
        ue = s.sol(t_s + dt)
        rows.append({"M": M, "h_r": hr, "x_r_max": hr * lmax, "delta_1": pr.norm(d1), "pred": pr.norm(pred),
                     "ratio": pr.norm(d1) / pr.norm(pred), "cos": cos, "delta_end": pr.norm(ua - ub),
                     "err_ts1_end": pr.norm(ua - ue), "err_oracle_end": pr.norm(ub - ue)})
    small = [r for r in rows if r["M"] <= 1.0]
    p, pair = fit_order([r["h_r"] for r in small], [r["delta_1"] for r in small])
    print("direct P2 (N %d): N'' FD self-consistency %.1e; order(delta_1) over M <= 1: %.3f pairs %s" % (
        N, fd_consist, p, ["%.3f" % v for v in pair]))
    for r in rows:
        print("   M %7.4f x_r %.3f |d1| %.3e pred %.3e ratio %.4f cos %.6f |d_end| %.3e  err(ts1) %.3e err(oracle) %.3e"
              % (r["M"], r["x_r_max"], r["delta_1"], r["pred"], r["ratio"], r["cos"], r["delta_end"],
                 r["err_ts1_end"], r["err_oracle_end"]))
    return {"rows": rows, "order_delta1_nonstiff": p, "pairs": pair, "Ndd_fd_selfconsistency": fd_consist,
            "h_rk3": h_rk3, "lam_max": lmax}


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {"set": "pe_pfloor", "unit_checks": unit_checks()}
    rep["P1"] = run_P1()
    rep["P2"] = run_P2()
    rep["direct_P1"] = direct_P1()
    rep["direct_P2"] = direct_P2()
    with open(os.path.join(OUT, "start_report.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    return rep


if __name__ == "__main__":
    main()
