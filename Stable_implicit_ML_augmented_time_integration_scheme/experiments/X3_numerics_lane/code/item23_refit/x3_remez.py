"""X3 items 3 + 2(b): ONE constrained Remez refit of the rational P/E of the locked step (spec X3 v1 section 5).

Family (unchanged from E27 O1): E(0) = 1, deg E = 5, P = trunc_4(E e^x) (the five Taylor conditions at 0), numerators by
the polynomial-exact family (o1_design.poly_exact_set, read-only import).  Free parameters: e_1..e_5 (5).

Problem:  min_E  sup_{x in (-inf, 0]} |R(x) - e^x|,   R = P/E,
  (C1) all zeros of E (the poles p_j of R) in the open right half plane;
  (C2) |R(iy)| <= 1 for every real y.
C2 is enforced EXACTLY (no y sampling): |P(iy)|^2 - |E(iy)|^2 is an even polynomial, Q(w) with w = y^2, deg 5.  The five
Taylor conditions make Q_0 = Q_1 = Q_2 = 0 identically (|R(iy)|^2 = 1 + O(y^6)), so
    Q(w) = w^3 q(w),  q(w) = q3 + q4 w + q5 w^2,  q5 = -e_5^2 < 0,
and C2 <=> q(w) <= 0 for all w >= 0 <=> c2(E) := max_{w>=0} q(w) = q3 - max(q4, 0)^2 / (4 q5) <= 0.
Active-set forms used by the Newton polish:  'q3' (q3 = 0, q4 <= 0: the y^6 term vanishes, contact at y = 0) or
'tan' (q4 > 0, q4^2 = 4 q3 q5: tangency at w* = -q4 / (2 q5) > 0).
Unconstrained (B): Remez = Newton on the alternation equations err(x_i) = s (-1)^i h (6 points), exchange on the extrema
of err over a dense mapped grid, until sup|err| = |h| to 1e-10 rel.
Constrained (C): scaled epigraph SLSQP (multistart) -> Newton on the full KKT system (alternation equations on the
active extrema + the active C2 equation + stationarity with multipliers; second derivatives by complex step), exchange
until sup|err| = t.  The KKT form is needed because the constrained optimum is DEGENERATE (fewer than 5 alternation
points: the plain 5-point + C2 Newton is singular there).  Optimality evidence: normalised KKT residual (NNLS) and
positive multipliers (`kkt_residual`).  Final numbers re-evaluated in mpmath (dps 40) at the alternation points and on a 1e6-point check grid in
float64 (x down to -1e7).
Pure numpy / scipy / mpmath; float64; no clipping.  Usage: python x3_remez.py  -> sets/ pe_x3r.json, pe_x3r0.json,
results/remez_report.json (+ stdout).
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
X3 = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.dirname(X3)
E27C = os.path.join(EXP, "E27_order4_recovery", "code")
SETS_E27 = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets")
OUT_SETS = os.path.join(HERE, "sets")
OUT_RES = os.path.join(HERE, "results")
sys.path.append(E27C)                                    # appended: read-only import of the O1 design toolkit
import o1_design as OD  # noqa: E402

# ---------------------------------------------------------------------------------------------------- named constants
N_ALT_UNC = 6                 # alternation points, unconstrained 5-parameter problem (n + 1)
N_ALT_CON = 5                 # alternation points with one active C2 equation
NEWTON_TOL = 1e-15            # Newton step size stop (coefficients are O(1e-4..1))
NEWTON_MAXIT = 60
REMEZ_MAXIT = 60
REMEZ_RTOL = 1e-10            # stop when (sup|err| - |h|) <= REMEZ_RTOL |h|
EXT_REL = 1e-3                # extrema below EXT_REL * max are round-off ripple (|err| ~ 1e-16 near x = 0)
FD_REL = 1e-7                 # relative step of the central differences of c2 (polynomial: verified vs complex step)
C2_TOL = 1e-12                # acceptance: max_y |R(iy)| <= 1 + C2_TOL on the dense y scan
TAYLOR_TOL = 1e-15            # |E e^x - P| coefficients 0..4
PEXACT_TOL = 1e-14            # poly_exact_set residual
MP_DPS = 40
SQ_PASSES = 10                # scaled-SLSQP reference-grid refresh passes
SQ_ES = 1e-4                  # error scale of the SLSQP epigraph (sup|err| ~ 1e-4)
SQ_QS = 1e-5                  # C2 polynomial value scale
ACTIVE_REL = 1e-3             # a C2 piece counts as active within ACTIVE_REL (relative) of 0 at the SLSQP start (polished to round-off by kkt_newton)
KKT_TOL = 1e-8                # acceptance: normalised KKT residual at the refit
C2ALG_TOL = 1e-10            # float64 Q(w) vs 40-digit direct |P|^2-|E|^2, relative to |E(iy)|^2 (cancellation of y^10 terms)

# Remez work grid (x <= 0): dense near 0, log tail;  check grid: 1e6 points via x = -s/(1-s) plus a log tail to -1e7.
XW = -np.unique(np.concatenate([np.linspace(0, 40, 400001)[1:], np.logspace(np.log10(40), 7, 200001)]))
_s = np.linspace(0, 1, 1_000_001)[1:-1]
XC = np.unique(np.concatenate([-_s / (1 - _s), -np.logspace(-6, 7, 100001)]))
YC = np.unique(np.concatenate([np.linspace(0, 60, 1_000_001), np.logspace(np.log10(60), 8, 100001)]))

FAC = [math.factorial(j) for j in range(16)]


def pv(c, x):
    return np.polyval(np.asarray(c)[::-1], x)


def T4(e):
    """P = trunc_4(E e^x) (complex-step safe)."""
    return np.array([sum(e[i] / FAC[k - i] for i in range(min(k, len(e) - 1) + 1)) for k in range(5)])


def err(e, x):
    return pv(T4(e), x) / pv(e, x) - np.exp(x)


def derr(e, x):
    """d err / d e_k, k = 1..5 (columns)."""
    Ex = pv(e, x)
    Px = pv(T4(e), x)
    cols = []
    for k in range(1, 6):
        dP = np.array([1.0 / FAC[j - k] if j >= k else 0.0 for j in range(5)])
        cols.append(pv(dP, x) / Ex - Px * x ** k / Ex ** 2)
    return np.array(cols).T


# ---------------------------------------------------------------------------------------------------- C2 algebra
def _even_odd_sq(c):
    """|C(iy)|^2 as coefficients in w = y^2 (C real-coefficient polynomial, complex-step safe)."""
    n = len(c)
    A = np.zeros(n, dtype=np.result_type(c[0], 1.0))       # A(w): sum_{k even} c_k (-1)^(k/2) w^(k/2)
    B = np.zeros(n, dtype=A.dtype)                         # y B(w): odd part, B(w) = sum_{k odd} c_k (-1)^((k-1)/2) w^((k-1)/2)
    for k in range(n):
        if k % 2 == 0:
            A[k // 2] += c[k] * (-1) ** (k // 2)
        else:
            B[(k - 1) // 2] += c[k] * (-1) ** ((k - 1) // 2)
    A2 = np.convolve(A, A)
    B2 = np.convolve(B, B)
    out = np.zeros(max(len(A2), len(B2) + 1), dtype=A.dtype)
    out[:len(A2)] += A2
    out[1:len(B2) + 1] += B2                               # y^2 B^2 = w B^2
    return out


def Qpoly(e):
    """Q(w) = |P(iw^.5)|^2 - |E(iw^.5)|^2, coefficients ascending in w (length 6 for deg E = 5)."""
    qp = _even_odd_sq(T4(e))
    qe = _even_odd_sq(np.asarray(e))
    n = max(len(qp), len(qe))
    Q = np.zeros(n, dtype=np.result_type(qp, qe))
    Q[:len(qp)] += qp
    Q[:len(qe)] -= qe
    return Q[:6]


def c2_parts(e):
    Q = Qpoly(e)
    return Q, Q[3], Q[4], Q[5]


def c2_margin(e):
    """max_{w >= 0} q(w); C2 holds iff <= 0 (requires q5 < 0, true for e_5 != 0)."""
    _, q3, q4, q5 = c2_parts(e)
    return float(q3 - max(q4, 0.0) ** 2 / (4.0 * q5))


def c2_eq(e, form):
    _, q3, q4, q5 = c2_parts(e)
    if form == "q3":                                       # dimensionless: q3 / |q5|
        return q3 / (-q5)
    if form == "tan":                                      # dimensionless discriminant (q4 > 0 in this form);
        return (q4 * q4 - 4.0 * q3 * q5) / (q4 * q4)       # sign = sign of c2_margin
    raise ValueError(form)


def dc2_eq(e, form):
    """Gradient of the active C2 equation w.r.t. e_1..e_5 by complex step (Q is polynomial in e)."""
    g = np.zeros(5)
    for k in range(1, 6):
        ec = np.array(e, dtype=complex)
        hk = 1e-30
        ec[k] += 1j * hk
        g[k - 1] = np.imag(c2_eq(ec, form)) / hk
    return g


# ---------------------------------------------------------------------------------------------------- diagnostics
def extrema(e, X=XW):
    r = err(e, X)
    a = np.abs(r)
    i = np.where((a[1:-1] >= a[:-2]) & (a[1:-1] >= a[2:]))[0] + 1
    m = np.isfinite(r[i]) & (a[i] > EXT_REL * np.nanmax(a))
    i = i[m]
    pts = []
    for j in i:
        if pts and np.sign(r[j]) == np.sign(r[pts[-1]]):
            if a[j] > a[pts[-1]]:
                pts[-1] = j
        else:
            pts.append(j)
    return X[pts], r[pts]


def refine_extrema(e, xe):
    """Polish each extremum location by a golden-section search on |err| in a bracket around the grid point."""
    out = []
    for x0 in xe:
        lo, hi = x0 * (1 + 1e-3) - 1e-4, x0 * (1 - 1e-3) + 1e-4
        g = (math.sqrt(5) - 1) / 2
        a, b = lo, hi
        f = lambda t: -abs(float(err(e, np.array([t]))[0]))
        c, d = b - g * (b - a), a + g * (b - a)
        fc, fd = f(c), f(d)
        for _ in range(200):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - g * (b - a)
                fc = f(c)
            else:
                a, c, fc = c, d, fd
                d = a + g * (b - a)
                fd = f(d)
        out.append(0.5 * (a + b))
    return np.array(out)


def imag_axis(e, Y=YC):
    P = T4(e)
    R = np.abs(pv(P, 1j * Y) / pv(e, 1j * Y))
    assert np.all(np.isfinite(R)), "non-finite |R(iy)| (pole on the imaginary axis?)"
    i = int(np.argmax(R))
    return float(R[i]), float(Y[i])


def alpha_angle(e, tol=1e-12):
    """A(alpha): largest alpha (deg) with |R| <= 1 + tol on the closed wedge |arg(-z)| <= alpha (bisection, rays)."""
    P = T4(e)
    r = np.logspace(-4, 5, 20001)

    def wmax(al):
        m = 0.0
        for t in np.linspace(0, al, 181):
            z = r * np.exp(1j * (np.pi - np.deg2rad(t)))
            m = max(m, float(np.max(np.abs(pv(P, z) / pv(e, z)))))
        return m
    if wmax(90.0) <= 1 + tol:
        return 90.0
    lo, hi = 0.0, 90.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if wmax(mid) <= 1 + tol:
            lo = mid
        else:
            hi = mid
    return lo


def poles(e):
    return np.roots(np.asarray(e, dtype=float)[::-1])


def taylor_resid(e):
    """max |coefficient k of E e^x - P|, k = 0..4 (in mpmath)."""
    import mpmath as mp
    mp.mp.dps = MP_DPS
    P = T4(e)
    worst = mp.mpf(0)
    for k in range(5):
        c = sum(mp.mpf(float(e[i])) / mp.factorial(k - i) for i in range(min(k, 5) + 1)) - mp.mpf(float(P[k]))
        worst = max(worst, abs(c))
    return float(worst)


def mp_err(e, xs):
    import mpmath as mp
    mp.mp.dps = MP_DPS
    P = [mp.mpf(float(v)) for v in T4(e)]
    E = [mp.mpf(float(v)) for v in e]
    out = []
    for x in xs:
        z = mp.mpf(float(x))
        out.append(float(mp.polyval(P[::-1], z) / mp.polyval(E[::-1], z) - mp.e ** z))
    return np.array(out)


def summary(e, name):
    sup_w = float(np.nanmax(np.abs(err(e, XC))))
    assert np.isfinite(sup_w), name
    xe, re_ = extrema(e)
    xr = refine_extrema(e, xe)
    rr = mp_err(e, xr)
    ymax, yat = imag_axis(e)
    pl = poles(e)
    S, res, rank = OD.poly_exact_set(np.asarray(e, dtype=float))
    ss = OD.sup_summary(S)
    w0 = {k: S[k][0] for k in ("Wnp1", "Wn", "Wnm1", "Wd")}
    Q, q3, q4, q5 = c2_parts(e)
    return {
        "name": name, "E": [float(v) for v in e], "P": [float(v) for v in T4(e)],
        "sup_err_checkgrid_1e6": sup_w,
        "alternation_points": [float(v) for v in xr], "alternation_values_mp": [float(v) for v in rr],
        "n_alternation": int(len(xr)),
        "equioscillation_spread": float((np.max(np.abs(rr)) - np.min(np.abs(rr))) / np.max(np.abs(rr))),
        "max_abs_R_iy": ymax, "argmax_y": yat, "c2_margin": c2_margin(e),
        "Q_w_coeffs": [float(v) for v in Q], "q3_q4_q5": [float(q3), float(q4), float(q5)],
        "A_alpha_deg": alpha_angle(e),
        "poles": [[float(p.real), float(p.imag)] for p in pl], "pole_moduli": sorted(float(abs(p)) for p in pl),
        "min_pole_real_part": float(np.min(pl.real)),
        "taylor_resid": taylor_resid(e),
        "poly_exact_resid": res, "poly_exact_rank": rank, "weights_at_0": w0, "sup_summary": ss,
        "set": S,
    }


# ---------------------------------------------------------------------------------------------------- Remez
def newton(e, xs, s, form=None):
    """Solve err(x_i) - s (-1)^i h = 0 (i < len(xs)) [+ c2_eq(e, form) = 0] for (e_1..e_5, h)."""
    n = len(xs)
    sg = s * (-1.0) ** np.arange(n)
    h = float(np.mean(err(e, xs) * sg))
    e = np.array(e, dtype=float)
    for it in range(NEWTON_MAXIT):
        r = err(e, xs) - sg * h
        J = np.hstack([derr(e, xs), -sg[:, None]])
        if form is not None:
            r = np.r_[r, c2_eq(e, form)]
            J = np.vstack([J, np.r_[dc2_eq(e, form), 0.0]])
        d = np.linalg.solve(J, -r)
        e[1:] += d[:5]
        h += d[5]
        if not np.all(np.isfinite(e)):
            raise FloatingPointError("Newton diverged")
        if np.max(np.abs(d)) < NEWTON_TOL:
            break
    return e, h, it


def pick(xe, re_, n):
    """n consecutive alternating extrema maximising the smallest |err| (contains the global max if possible)."""
    if len(xe) == n:
        return xe, re_
    best = None
    for st in range(len(xe) - n + 1):
        v = float(np.min(np.abs(re_[st:st + n])))
        if best is None or v > best[0]:
            best = (v, st)
    return xe[best[1]:best[1] + n], re_[best[1]:best[1] + n]


def remez(e, xs, form=None, log=print):
    n = N_ALT_CON if form else N_ALT_UNC
    xs = np.asarray(xs, dtype=float)
    s = float(np.sign(err(e, xs[:1])[0])) or 1.0
    hist = []
    for k in range(REMEZ_MAXIT):
        e, h, nit = newton(e, xs, s, form)
        Ex = pv(e, XW)
        if np.any(Ex <= 0):
            raise ValueError("E has a zero on x <= 0")
        sup = float(np.nanmax(np.abs(err(e, XW))))
        xe, re_ = extrema(e)
        hist.append({"it": k, "h": h, "sup": sup, "n_ext": int(len(xe)), "newton_its": nit})
        log("   remez it %2d: |h| = %.10e sup = %.10e n_ext = %d" % (k, abs(h), sup, len(xe)))
        if sup - abs(h) <= REMEZ_RTOL * abs(h):
            return e, h, hist
        if len(xe) < n:
            raise ValueError("fewer than %d alternating extrema" % n)
        xs, rs = pick(xe, re_, n)
        s = float(np.sign(rs[0]))
    raise RuntimeError("Remez did not converge")


def kkt_residual(e, xs, form=None):
    """First-order optimality measure of the minimax at e on the active set: min || sum_i lam_i n_i + mu n_c || over
    lam >= 0, sum lam = 1, mu >= 0, with n_i = sign_i grad err_i / |.| and n_c = grad(active C2 eq) / |.| (NNLS).
    0 <=> no direction lowers every active extreme error while keeping C2 to first order (Kolmogorov / KKT)."""
    from scipy.optimize import nnls
    sg = np.sign(err(e, xs))
    G = derr(e, xs) * sg[:, None]
    cols = [g / np.linalg.norm(g) for g in G]
    if form is not None:
        gc = dc2_eq(e, form)
        cols.append(gc / np.linalg.norm(gc))
    A = np.vstack([np.array(cols).T, np.r_[np.ones(len(xs)), np.zeros(len(cols) - len(xs))]])
    lam, res = nnls(A, np.r_[np.zeros(5), 1.0])
    return float(res), [float(v) for v in lam]


def _hess_err(e, xs):
    """d^2 err_i / de_j de_k by complex step on derr (analytic in e)."""
    H = np.zeros((len(xs), 5, 5))
    for k in range(1, 6):
        ec = np.array(e, dtype=complex)
        ec[k] += 1j * 1e-30
        H[:, :, k - 1] = np.imag(derr(ec, xs)) / 1e-30
    return H


def _hess_c2(e, form):
    H = np.zeros((5, 5))
    for k in range(1, 6):
        h = FD_REL * abs(e[k])
        ep, em = np.array(e, float), np.array(e, float)
        ep[k] += h
        em[k] -= h
        H[:, k - 1] = (dc2_eq(ep, form) - dc2_eq(em, form)) / (2 * h)
    return H


def kkt_newton(e, xs, form):
    """Newton on the KKT system of  min t  s.t.  s_i err_i(e) <= t (i on the active alternation set), c(e) <= 0:
        sum_i lam_i s_i grad err_i + mu grad c = 0 (5),  sum lam = 1,  s_i err_i = t (n),  c = 0     [n + 7 unknowns].
    Unlike the plain alternation Newton this does not assume n + 1 active points (the constrained optimum found is
    degenerate: 4 alternation points + the tangency, all multipliers positive).  Exchange: constrained_polish."""
    from scipy.optimize import nnls
    e = np.array(e, dtype=float)
    s = np.sign(err(e, xs))
    n = len(xs)
    G = derr(e, xs) * s[:, None]
    g = dc2_eq(e, form)
    A = np.vstack([np.c_[G.T, g], np.r_[np.ones(n), 0.0]])
    lam = nnls(A, np.r_[np.zeros(5), 1.0])[0]
    l, mu = lam[:n].copy(), float(lam[n])
    t = float(np.mean(s * err(e, xs)))
    m = n + 7
    for it in range(NEWTON_MAXIT):
        G = derr(e, xs) * s[:, None]
        g = dc2_eq(e, form)
        H = _hess_err(e, xs)
        Fv = np.r_[G.T @ l + mu * g, l.sum() - 1.0, s * err(e, xs) - t, c2_eq(e, form)]
        J = np.zeros((m, m))
        J[:5, :5] = np.einsum("i,ijk->jk", l * s, H) + mu * _hess_c2(e, form)
        J[:5, 6:6 + n] = G.T
        J[:5, m - 1] = g
        J[5, 6:6 + n] = 1.0
        J[6:6 + n, :5] = G
        J[6:6 + n, 5] = -1.0
        J[m - 1, :5] = g
        d = np.linalg.lstsq(J, -Fv, rcond=None)[0]
        e[1:] += d[:5]
        t += d[5]
        l += d[6:6 + n]
        mu += d[m - 1]
        if not np.all(np.isfinite(e)):
            raise FloatingPointError("KKT Newton diverged")
        if np.max(np.abs(d[:6])) < NEWTON_TOL:
            break
    return e, t, l, mu, it


def _dq(e):
    J = np.zeros((3, 5))
    for k in range(1, 6):
        ec = np.array(e, dtype=complex)
        ec[k] += 1j * 1e-30
        J[:, k - 1] = np.imag(Qpoly(ec)[3:6]) / 1e-30
    return J


def sq_constrained(e0, passes=None, log=print):
    """Scaled epigraph SLSQP (variables e_k / |e0_k|, errors / SQ_ES, C2 values / SQ_QS, analytic Jacobians):
    min t s.t. |err| <= t on a reference grid (refreshed with the dense worst points each pass), q(w) <= 0 on a w grid
    (q is quadratic in w; the tangency is made exact by kkt_newton).  Start for constrained_polish."""
    passes = SQ_PASSES if passes is None else passes
    sc = np.abs(np.asarray(e0[1:], dtype=float)) + 1e-12
    e = np.array(e0, dtype=float)
    xg = np.unique(np.concatenate([-np.linspace(0, 40, 801)[1:], -np.logspace(np.log10(40), 6, 401)]))
    wg = np.unique(np.r_[np.linspace(0, 60, 301), np.logspace(np.log10(60), 5, 100)])
    Ef = lambda u: np.r_[1.0, u[:5] * sc]
    for p in range(passes):
        z0 = np.r_[e[1:] / sc, float(np.max(np.abs(err(e, xg)))) / SQ_ES]

        def cerr(z):
            r = err(Ef(z), xg) / SQ_ES
            return np.r_[z[5] - r, z[5] + r]

        def jerr(z):
            Gm = derr(Ef(z), xg) * sc / SQ_ES
            o = np.ones((len(xg), 1))
            return np.vstack([np.hstack([-Gm, o]), np.hstack([Gm, o])])

        def cq(z):
            Q = Qpoly(Ef(z))
            return -(Q[3] + Q[4] * wg + Q[5] * wg ** 2) / SQ_QS

        def jq(z):
            Jd = _dq(Ef(z)) * sc
            Mq = Jd[0][None, :] + wg[:, None] * Jd[1][None, :] + (wg ** 2)[:, None] * Jd[2][None, :]
            return np.hstack([-Mq / SQ_QS, np.zeros((len(wg), 1))])
        r = minimize(lambda z: z[5], z0, jac=lambda z: np.r_[np.zeros(5), 1.0], method="SLSQP",
                     constraints=[{"type": "ineq", "fun": cerr, "jac": jerr}, {"type": "ineq", "fun": cq, "jac": jq}],
                     options={"maxiter": 2000, "ftol": 1e-15})
        en = Ef(r.x)
        if not np.all(np.isfinite(en)) or np.any(pv(en, XW) <= 0):
            break
        e = en
        ed = err(e, XW)
        xg = np.unique(np.r_[xg, XW[np.argsort(-np.abs(ed))[:40]]])
    log("   sq: sup %.8e c2_margin %.3e minRe(pole) %.3f" % (float(np.nanmax(np.abs(err(e, XW)))), c2_margin(e),
                                                             float(np.min(poles(e).real))))
    return e


def active_form(e):
    """Which C2 piece binds at e: 'tan' (q4 > 0: interior tangency), 'q3' (q4 <= 0, contact at y = 0), None (slack)."""
    _, q3, q4, q5 = c2_parts(e)
    if q4 > 0:
        cm = q3 - q4 * q4 / (4 * q5)
        return "tan" if abs(cm) <= ACTIVE_REL * abs(q3) else None
    return "q3" if abs(q3) <= ACTIVE_REL * abs(q4) else None


def constrained_polish(e1, log=print):
    """Exchange loop around kkt_newton (C2 active) or the plain 6-point Remez (C2 slack at the start)."""
    form = active_form(e1)
    e = e1
    if form is None:
        xe, re_ = extrema(e)
        en, h, _ = remez(e, pick(xe, re_, N_ALT_UNC)[0], log=lambda *a: None)
        return en, abs(h), None, None, None
    for rnd in range(REMEZ_MAXIT):
        xs = refine_extrema(e, extrema(e)[0])
        e, t, l, mu, nit = kkt_newton(e, xs, form)
        if np.any(pv(e, XW) <= 0):
            raise ValueError("E has a zero on x <= 0")
        sup = float(np.nanmax(np.abs(err(e, XW))))
        log("   kkt round %d: t = %.12e sup = %.12e c2_margin %.2e n_ext %d" % (rnd, t, sup, c2_margin(e),
                                                                             len(extrema(e)[0])))
        if sup - t <= REMEZ_RTOL * t:
            return e, t, form, [float(v) for v in l], float(mu)
    raise RuntimeError("KKT exchange did not converge")


def E_from_layout(p, layout):
    if layout == "cc r":
        ps = [p[0] + 1j * p[1], p[0] - 1j * p[1], p[2] + 1j * p[3], p[2] - 1j * p[3], p[4]]
    elif layout == "c rrr":
        ps = [p[0] + 1j * p[1], p[0] - 1j * p[1], p[2], p[3], p[4]]
    else:
        ps = list(p)
    return OD.E_from_poles(ps)


# ---------------------------------------------------------------------------------------------------- unit checks
def unit_checks(log=print):
    """(i) pipeline: pe_pfloor's spec-section-1 numbers; (ii) C2 algebra vs a direct y scan on pe_pfloor and random E;
    (iii) derr and dc2 vs central differences; (iv) Remez on a problem with a known answer (Chebyshev polynomial
    equioscillation: best degree-n polynomial approx of x^(n+1) on [-1, 1] has error 2^-n, n + 2 points) -- the same
    newton/exchange code driven through a generic interface."""
    out = {}
    S0 = json.load(open(os.path.join(SETS_E27, "pe_pfloor.json")))
    e0 = np.array(S0["E"])
    assert np.max(np.abs(T4(e0) - np.array(S0["P"]))) < 1e-15, "pe_pfloor P != trunc4(E e^x)"
    sup0 = float(np.nanmax(np.abs(err(e0, XC))))
    xe, re_ = extrema(e0)
    xr = refine_extrema(e0, xe)
    ym, ya = imag_axis(e0)
    al = alpha_angle(e0)
    out["pfloor"] = {"sup": sup0, "extrema_x": [float(v) for v in xr], "extrema": [float(v) for v in mp_err(e0, xr)],
                     "max_R_iy": ym, "at_y": ya, "alpha": al, "taylor_resid": taylor_resid(e0)}
    log("U1 pe_pfloor: sup %.5e (spec 1.4694e-4), extrema %s, max|R(iy)| %.6f at %.4f (spec 1.127244 at 4.5812), "
        "A(alpha) %.2f (spec 88.83), Taylor resid %.1e" % (sup0, ["%.3f:%+.3e" % t for t in zip(xr, mp_err(e0, xr))],
                                                          ym, ya, al, taylor_resid(e0)))
    assert abs(sup0 - 1.4694e-4) < 5e-8 and abs(ym - 1.127244) < 1e-6 and abs(ya - 4.5812) < 2e-3
    assert abs(al - 88.83) < 0.02 and len(xr) == 5
    # (ii) C2 algebra
    rng = np.random.default_rng(11)
    worst = 0.0
    for t in range(20):
        e = e0 if t == 0 else e0 * (1 + 0.2 * rng.standard_normal(6)) * np.r_[0, np.ones(5)] + np.r_[1, np.zeros(5)]
        Q = Qpoly(e)
        import mpmath as mp
        mp.mp.dps = MP_DPS
        Pm = [mp.mpf(float(v)) for v in T4(e)][::-1]
        Em = [mp.mpf(float(v)) for v in e][::-1]
        for yv in np.linspace(0.05, 20, 120):                # direct |P(iy)|^2 - |E(iy)|^2 in 40 digits
            z = mp.mpc(0, float(yv))
            dm = abs(mp.polyval(Pm, z)) ** 2 - abs(mp.polyval(Em, z)) ** 2
            via = mp.mpf(float(pv(Q, yv ** 2)))
            worst = max(worst, float(abs(dm - via) / abs(mp.polyval(Em, z)) ** 2))
        assert np.max(np.abs(Q[:3])) < 1e-15, Q[:3]
    out["c2_algebra_maxdiff"] = worst
    log("U2 C2 algebra: |P|^2-|E|^2 polynomial in w (float64) vs direct mpmath (40 digits) max rel diff %.2e; Q0..Q2 = 0 to 1e-15" % worst)
    assert worst < C2ALG_TOL
    _, q3, q4, q5 = c2_parts(e0)
    log("   pe_pfloor q3 = %.4e (> 0: |R(iy)| > 1 for small y, spec section 1), q4 = %.4e, q5 = %.4e" % (q3, q4, q5))
    assert q3 > 0
    # (iii) derivatives
    xs = np.array([-0.7, -3.0, -11.0, -60.0])
    J = derr(e0, xs)
    Jfd = np.zeros_like(J)
    for k in range(1, 6):
        h = 1e-6 * abs(e0[k])
        ep, em = e0.copy(), e0.copy()
        ep[k] += h
        em[k] -= h
        Jfd[:, k - 1] = (err(ep, xs) - err(em, xs)) / (2 * h)
    dj = float(np.max(np.abs(J - Jfd)) / np.max(np.abs(J)))
    gfd = np.zeros(5)
    for k in range(1, 6):
        h = FD_REL * abs(e0[k])
        ep, em = e0.copy(), e0.copy()
        ep[k] += h
        em[k] -= h
        gfd[k - 1] = (c2_eq(ep, "tan") - c2_eq(em, "tan")) / (2 * h)
    dg = float(np.max(np.abs(gfd - dc2_eq(e0, "tan"))) / np.max(np.abs(gfd)))
    out["derr_vs_fd"], out["dc2_vs_fd"] = dj, dg
    log("U3 derivatives: derr vs FD %.1e, d c2 (complex step) vs FD %.1e" % (dj, dg))
    assert dj < 1e-6 and dg < 1e-6
    # (iv) known-answer Remez (polynomial, linear): best deg-n approx to x^(n+1) on [-1,1]: error 2^-n (Chebyshev)
    n = 4
    X = np.linspace(-1, 1, 200001)
    xs = np.cos(np.linspace(0, np.pi, n + 2)) * 0.9
    for _ in range(20):
        V = np.hstack([np.vander(xs, n + 1, increasing=True), (-1.0) ** np.arange(n + 2)[:, None]])
        z = np.linalg.solve(V, xs ** (n + 1))
        r = X ** (n + 1) - pv(z[:n + 1], X)
        ar = np.abs(r)
        i = np.where((ar[1:-1] >= ar[:-2]) & (ar[1:-1] >= ar[2:]))[0] + 1
        i = np.r_[0, i, len(X) - 1]
        pts = []
        for j in i:                                         # merge same-sign neighbours (keep the larger)
            if pts and np.sign(r[j]) == np.sign(r[pts[-1]]):
                if ar[j] > ar[pts[-1]]:
                    pts[-1] = j
            else:
                pts.append(j)
        xs, _ = pick(X[pts], r[pts], n + 2)
    hk = float(np.max(np.abs(X ** (n + 1) - pv(z[:n + 1], X))))
    out["known_answer_cheb"] = {"sup": hk, "exact": 2.0 ** -n}
    log("U4 known answer: best deg-4 approx of x^5 on [-1,1] by the exchange: %.12f vs 2^-4 = %.12f" % (hk, 2.0 ** -n))
    assert abs(hk - 2.0 ** -n) < 1e-9
    return out


# ---------------------------------------------------------------------------------------------------- main
def write_set(rep, name, design):
    S = dict(rep["set"])
    S.update({"name": name, "order": 4, "queue": False,
              "poles": rep["poles"], "design": design})
    os.makedirs(OUT_SETS, exist_ok=True)
    p = os.path.join(OUT_SETS, name + ".json")
    with open(p, "w", newline=chr(10)) as fh:            # LF: the deployed copy's sha must survive git checkout
        json.dump(S, fh, indent=1)
    return p


def main():
    os.makedirs(OUT_RES, exist_ok=True)
    rep = {"unit_checks": unit_checks()}
    S0 = json.load(open(os.path.join(SETS_E27, "pe_pfloor.json")))
    e0 = np.array(S0["E"])
    rep["A_pfloor"] = summary(e0, "pe_pfloor")
    # (B) unconstrained Remez per pole layout (starts: pe_pfloor; best Nelder-Mead start per layout from E27 b2_pfloor)
    print("(B) unconstrained Remez")
    B = []
    starts = [("pe_pfloor", e0, np.array([-1.9, -5.0, -11.0, -26.0, -117.0, -600.0]))]
    b2 = os.path.join(EXP, "E27_order4_recovery", "results", "B", "route2_P_floor.json")
    if os.path.exists(b2):
        d = json.load(open(b2))
        for lay, v in d.items():
            starts.append(("b2:" + lay, np.array(v["E"]), None))
    for nm, es, xs in starts:
        if xs is None:
            xe, re_ = extrema(es)
            if len(xe) < N_ALT_UNC:
                xe = np.r_[xe, np.linspace(xe[-1] * 2, xe[-1] * 20, N_ALT_UNC - len(xe))]
            xs = pick(xe, err(es, xe), N_ALT_UNC)[0] if len(xe) >= N_ALT_UNC else xe
        try:
            e, h, hist = remez(es, xs)
            B.append((abs(h), nm, e))
            print("  start %s -> |h| %.6e poles %s" % (nm, abs(h), np.round(poles(e), 4)))
        except Exception as ex:
            print("  start %s failed: %s" % (nm, ex))
    fin = [t for t in B if np.isfinite(t[0])]
    assert fin, "no unconstrained Remez converged"
    fin.sort(key=lambda t: t[0])
    eB = fin[0][2]
    rep["B_unconstrained"] = summary(eB, "pe_x3r0")
    rep["B_starts"] = [{"start": nm, "h": float(h), "poles": [[float(p.real), float(p.imag)] for p in poles(e)]}
                       for h, nm, e in fin]
    rep["B_unconstrained"]["kkt_residual"], rep["B_unconstrained"]["kkt_multipliers"] = kkt_residual(
        eB, np.array(rep["B_unconstrained"]["alternation_points"]))
    # (C) constrained: SLSQP start(s) -> active-set Newton-Remez with 5 points + active C2 equation
    print("(C) constrained Remez (C1 poles RHP, C2 |R(iy)| <= 1 exact algebraic form)")
    C = []
    cstarts = [("pe_pfloor", e0), ("B", eB)]
    rng = np.random.default_rng(5)
    for t in range(12):
        lay = ("cc r", "c rrr", "rrrrr")[t % 3]
        if lay == "cc r":
            p = [rng.uniform(0.5, 4), rng.uniform(0.5, 6), rng.uniform(0.5, 4), rng.uniform(0.5, 6), rng.uniform(1, 6)]
        elif lay == "c rrr":
            p = [rng.uniform(0.5, 4), rng.uniform(0.5, 6)] + list(rng.uniform(1, 8, 3))
        else:
            p = list(rng.uniform(1, 8, 5))
        cstarts.append(("rand%d:%s" % (t, lay), E_from_layout(p, lay)))
    for nm, es in cstarts:
        try:
            print("  start %s" % nm)
            e1 = sq_constrained(es)
            e, h, form, lam, mu = constrained_polish(e1)
            pl = poles(e)
            ok = bool(np.min(pl.real) > 0) and c2_margin(e) <= 1e-14 and imag_axis(e)[0] <= 1 + C2_TOL
            C.append((abs(h), nm, e, form, ok))
            print("  start %s -> sup %.10e form %s C1 %s c2 %.2e" % (nm, abs(h), form, np.min(pl.real) > 0,
                                                                    c2_margin(e)))
        except Exception as ex:
            print("  start %s failed: %s: %s" % (nm, type(ex).__name__, ex))
    okC = sorted([t for t in C if t[4] and np.isfinite(t[0])], key=lambda t: t[0])
    assert okC, "no feasible constrained solution"
    hC, nmC, eC, formC, _ = okC[0]
    rep["C_constrained"] = summary(eC, "pe_x3r")
    rep["C_constrained"]["active_form"] = formC
    rk, lk = kkt_residual(eC, np.array(rep["C_constrained"]["alternation_points"]), formC)
    rep["C_constrained"]["kkt_residual"], rep["C_constrained"]["kkt_multipliers"] = rk, lk
    _, q3, q4, q5 = c2_parts(eC)
    rep["C_constrained"]["tangency_y"] = float(np.sqrt(-q4 / (2 * q5))) if formC == "tan" else (0.0 if formC else None)
    assert rk <= KKT_TOL and min(lk) > 0, (rk, lk)
    rep["C_starts"] = [{"start": nm, "h": float(h), "form": f, "feasible": bool(ok),
                        "poles": [[float(p.real), float(p.imag)] for p in poles(e)]} for h, nm, e, f, ok in C]
    # acceptance checks of the refit (spec 5.3)
    c = rep["C_constrained"]
    assert c["taylor_resid"] <= TAYLOR_TOL, c["taylor_resid"]
    assert c["poly_exact_resid"] <= PEXACT_TOL, c["poly_exact_resid"]
    w0 = c["weights_at_0"]
    for k, v in (("Wnp1", 29 / 48), ("Wn", 5 / 12), ("Wnm1", -1 / 48), ("Wd", -1 / 8)):
        assert abs(w0[k] - v) < 1e-15, (k, w0[k])
    assert c["max_abs_R_iy"] <= 1 + C2_TOL, c["max_abs_R_iy"]
    assert c["min_pole_real_part"] > 0
    write_set(rep["C_constrained"], "pe_x3r",
                       "X3 item 3+2b: polynomial-exact family (E D_J == 0, J = 0..3, x->0 values), denominator = "
                       "constrained Remez minimiser of sup_(-inf,0] |P/E - e^x| subject to poles in Re > 0 and "
                       "|P/E(iy)| <= 1 (exact algebraic form); sup %.4e" % c["sup_err_checkgrid_1e6"])
    write_set(rep["B_unconstrained"], "pe_x3r0",
                   "X3 diagnostic only (NOT for runs): unconstrained Remez of sup|P/E - e^x| in the same family; "
                   "violates |P/E(iy)| <= 1; sup %.4e" % rep["B_unconstrained"]["sup_err_checkgrid_1e6"])
    rep["gain_A_over_C"] = rep["A_pfloor"]["sup_err_checkgrid_1e6"] / c["sup_err_checkgrid_1e6"]
    with open(os.path.join(OUT_RES, "remez_report.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    for k in ("A_pfloor", "B_unconstrained", "C_constrained"):
        r = rep[k]
        print("%-16s sup %.5e  n_alt %d spread %.1e  max|R(iy)| %.6f at y=%.3f  A(alpha) %.2f  poles %s  |p|min %.3f"
              % (k, r["sup_err_checkgrid_1e6"], r["n_alternation"], r["equioscillation_spread"], r["max_abs_R_iy"],
                 r["argmax_y"], r["A_alpha_deg"], ["%.4f%+.4fi" % tuple(p) for p in r["poles"]], r["pole_moduli"][0]))
    print("gain (A)/(C) = %.3f ; KKT residual (B) %.2e (C) %.2e ; C multipliers %s ; tangency y* %s" % (
        rep["gain_A_over_C"], rep["B_unconstrained"]["kkt_residual"], rep["C_constrained"]["kkt_residual"],
        rep["C_constrained"]["kkt_multipliers"], rep["C_constrained"]["tangency_y"]))
    return rep


if __name__ == "__main__":
    main()
