"""X4 scheme lane unit checks (numpy + scipy, jax-free, < 200 MB).  Every scheme step below is formed by the PRODUCTION
step formulas (E8 e8_formulas.F8 / Lhs8 / horner / eest2_vec, the code the GPU step runs) with the weights swapped
exactly as the runner swaps them; L is a scalar or a small dense matrix.

  K1  HEMS at x = 0 is the Obreshkov / Pade(2,2) step u1 = u0 + h/2 (N0 + N1) + h^2/12 (Ndot0 - Ndot1)
      (random data, L = 0) + the defining conditions of the numerators (both sets).
  K2  order 4 of the HEMS start: (a) scalar stiff nonlinear u' = lam u - u^3 + 1, (b) 1-D u_t = D u_xx - u^3 + s(x)
      (periodic, 32 points, L = the exact diffusion matrix); local error of the start step and global error at T of
      HEMS start + rHEM2 march (pe_pfloor numerators), against Radau rtol 1e-13; oracle-start march alongside.
  K3  the embedded estimator at x = 0: h (7/60) alpha == (7/1440) h D4(step-1 form) identically (random data); equal
      to the steps>=2 form on quartic data; with the numerics lane's EW_om the x = 0 factor is EW_om(0)/(7/60).
  K4  the estimator tracks the true local error on a stiff LINEAR test (N independent of u, exact history):
      (a) scalar, fixed x = h lam in {0 .. -2000}, h halving; (b) 1-D forced heat equation, all modes at once.
      ratio = |estimate| / |true local error| for the embedded estimate and for the 7/1440 one.
    python x4s_checks.py  -> ../checks/x4s_checks.json, ../checks/x4s_checks.log (stdout)
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x4s_switch as X  # noqa: E402

EXP = X.EXP
SETS = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets")
FM = X._formulas()
W = FM.W
OUT = {}


def finite_max(xs):
    v = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    if not v:
        raise ValueError("no finite entry")
    return max(v)


class weights:
    def __init__(self, E, P, W1, W0, Wm, Wd):
        self.new = dict(ECO=E, PCO=P, WNP1=W1, WN=W0, WNM1=Wm, WD=Wd)

    def __enter__(self):
        self.old = {k: getattr(W, k) for k in self.new}
        for k, v in self.new.items():
            setattr(W, k, tuple(float(x) for x in v))

    def __exit__(self, *a):
        for k, v in self.old.items():
            setattr(W, k, v)


def set_weights(name):
    d = json.load(open(os.path.join(SETS, name + ".json")))
    return weights(d["E"], d["P"], d["Wnp1"], d["Wn"], d["Wnm1"], d["Wd"]), d


def hems_weights(name):
    c, info = X.load_hems(name, SETS)
    return weights(c["E"], c["P"], c["W1"], c["W0"], c["Wd0"], c["Wd"]), c, info


def pev(c, x):
    r = 0.0
    for a in reversed(c):
        r = r * x + a
    return r


# ------------------------------------------------------------------------------------------------ K1
def k1():
    out = {}
    rng = np.random.default_rng(1)
    for name in ("pe_pfloor", "pe_run"):
        wc, c, info = hems_weights(name)
        worst = 0.0
        with wc:
            L = (lambda v: 0.0 * v)
            for _ in range(200):
                u0, N0, N1, Nd0, Nd1 = rng.standard_normal(5)
                h = rng.uniform(0.01, 2.0)
                F_ = FM.F8(L, h, u0, N0, h * Nd0)          # history slot: N_{n-1} := h Ndot0
                c0 = FM.Lhs8(L, h, 0.0, N1, Nd1)
                e1 = FM.Lhs8(L, h, 1.0, 0.0, 0.0)
                u1 = (F_ - c0) / e1
                ob = u0 + 0.5 * h * (N0 + N1) + h * h / 12.0 * (Nd0 - Nd1)
                worst = max(worst, abs(u1 - ob) / max(1.0, abs(ob)))
        out[name] = {"hems_source": info["hems_source"], "max_rel_diff_vs_obreshkov": worst,
                     "conditions": info["conditions"], "pass": bool(worst <= 1e-14 and info["conditions"]["ok"])}
    return out


# ------------------------------------------------------------------------------------------------ step solvers
def newton(G, u, tol=1e-15, maxit=40):
    """Newton with a finite-difference Jacobian (only the convergence rate depends on it)."""
    u = np.array(u, dtype=float)
    n = u.size
    for it in range(maxit):
        g = G(u)
        Jm = np.empty((n, n))
        for i in range(n):
            e = 1e-7 * max(1.0, abs(u[i]))
            up = u.copy()
            up[i] += e
            Jm[:, i] = (G(up) - g) / e
        d = np.linalg.solve(Jm, -g)
        u = u + d
        if np.max(np.abs(d)) <= tol * max(1.0, np.max(np.abs(u))):
            return u, it + 1
    return u, maxit


class Problem:
    """u' = Lm u + N(u, t), N = -u^3 + s(t) (s smooth in t); L frozen = the exact linear part; Ndot along the flow
    = N_u f + N_t = -3 u^2 f(u, t) + s'(t).  The start state u0 is put ON the slow manifold by integrating from
    t = -T0 (Radau, rtol 1e-13), so the test measures the smooth-solution order, not a transient."""

    def __init__(self, Lm, s0, s1, w=1.3):
        self.Lm, self.s0, self.s1, self.w = np.atleast_2d(Lm), np.atleast_1d(s0), np.atleast_1d(s1), w

    def s(self, t):
        return self.s0 + self.s1 * np.sin(self.w * t)

    def ds(self, t):
        return self.s1 * self.w * np.cos(self.w * t)

    def L(self, v):
        return self.Lm @ v

    def N(self, u, t):
        return -u ** 3 + self.s(t)

    def f(self, u, t):
        return self.L(u) + self.N(u, t)

    def Nd(self, u, t):
        return -3.0 * u ** 2 * self.f(u, t) + self.ds(t)

    def ref(self, u0, ta, tb):
        from scipy.integrate import solve_ivp
        jac = lambda t, u: self.Lm + np.diag(-3.0 * u ** 2)
        r = solve_ivp(lambda t, u: self.f(u, t), (ta, tb), u0, method="Radau", rtol=1e-13, atol=1e-15, jac=jac)
        assert r.success, r.message
        return r.y[:, -1]


def hems_step(pb, u0, t0, h, wc):
    with wc:
        F_ = FM.F8(pb.L, h, u0, pb.N(u0, t0), h * pb.Nd(u0, t0))      # history slot N_{n-1} := h Ndot0
        G = lambda u: FM.Lhs8(pb.L, h, u, pb.N(u, t0 + h), pb.Nd(u, t0 + h)) - F_
        u1, _ = newton(G, u0)
    return u1


def hem2_step(pb, um, un, tn, h, wc):
    with wc:
        F_ = FM.F8(pb.L, h, un, pb.N(un, tn), pb.N(um, tn - h))
        G = lambda u: FM.Lhs8(pb.L, h, u, pb.N(u, tn + h), pb.Nd(u, tn + h)) - F_
        u1, _ = newton(G, un)
    return u1


def march(pb, u0, u1, t0, h, nsteps, wc):
    um, un = u0, u1
    for k in range(1, nsteps):
        um, un = un, hem2_step(pb, um, un, t0 + k * h, h, wc)
    return un


def orders(hs, es):
    return [math.log(es[i] / es[i + 1]) / math.log(hs[i] / hs[i + 1]) if (es[i] > 0 and es[i + 1] > 0) else None
            for i in range(len(hs) - 1)]


def k2_case(pb, u0, T, hs, wh1, wset):
    uT = pb.ref(u0, 0.0, T)
    loc, glo, glo_or = [], [], []
    for h in hs:
        u1 = hems_step(pb, u0, 0.0, h, wh1)
        u1r = pb.ref(u0, 0.0, h)
        loc.append(float(np.max(np.abs(u1 - u1r))))
        n = int(round(T / h))
        glo.append(float(np.max(np.abs(march(pb, u0, u1, 0.0, h, n, wset) - uT))))
        glo_or.append(float(np.max(np.abs(march(pb, u0, u1r, 0.0, h, n, wset) - uT))))
    return {"h": hs, "local_err_start": loc, "local_order": orders(hs, loc), "global_err_hems_start": glo,
            "global_order_hems": orders(hs, glo), "global_err_oracle_start": glo_or,
            "global_order_oracle": orders(hs, glo_or), "hems_over_oracle_global": [a / b for a, b in zip(glo, glo_or)]}


# ------------------------------------------------------------------------------------------------ K2
def k2():
    out = {}
    wset, _ = set_weights("pe_pfloor")
    wh1, _, _ = hems_weights("pe_pfloor")
    sc = []
    for lam in (-1.0, -100.0, -1e4):                  # x = h lam up to -2000
        pb = Problem(np.array([[lam]]), [1.0], [0.5])
        u0 = pb.ref(np.array([0.3]), -20.0 / min(1.0, abs(lam)) - 5.0, 0.0)
        r = k2_case(pb, u0, 0.8, [0.2, 0.1, 0.05, 0.025, 0.0125], wh1, wset)
        r.update(lam=lam, x_range=[lam * 0.2, lam * 0.0125])
        sc.append(r)
    out["scalar"] = sc
    n = 32                                            # 1-D periodic, D = 2: h |lam_max| 21 .. 2.6
    xg = 2 * np.pi * np.arange(n) / n
    dx = xg[1]
    D = 2.0
    Lm = D * (np.roll(np.eye(n), 1, 1) - 2 * np.eye(n) + np.roll(np.eye(n), -1, 1)) / dx ** 2
    lmax = float(np.max(np.abs(np.linalg.eigvalsh(Lm))))
    pb = Problem(Lm, np.cos(xg), 0.5 * np.sin(2 * xg) + 0.3)
    u0 = pb.ref(0.5 + 0.3 * np.sin(xg), -10.0, 0.0)
    hs = [0.1, 0.05, 0.025, 0.0125]
    r = k2_case(pb, u0, 1.0, hs, wh1, wset)
    r.update(n=n, D=D, lambda_max=lmax, h_lambda_max=[h * lmax for h in hs])
    out["pde1d"] = r
    return out


# ------------------------------------------------------------------------------------------------ K3
def k3():
    rng = np.random.default_rng(2)
    worst_id, worst_q = 0.0, 0.0
    for _ in range(500):
        h = rng.uniform(0.01, 1.0)
        N1, Nd1, Nn, Nn1, Ndn = rng.standard_normal(5)
        al = X.alpha_vec(h, N1, Nd1, Nn, Nn1, Ndn)
        emb = h * (7.0 / 60.0) * al
        old, _ = FM.eest2_vec(h, N1, Nd1, Nn, Nn1, Ndn=Ndn)
        worst_id = max(worst_id, abs(emb - old) / max(abs(old), 1e-300))
    for _ in range(200):                               # quartic N(t), nodes t_{n-2..n+1}
        h = rng.uniform(0.05, 1.0)
        a = rng.standard_normal(5)
        N = lambda t: sum(a[k] * t ** k for k in range(5))
        dN = lambda t: sum(k * a[k] * t ** (k - 1) for k in range(1, 5))
        al = X.alpha_vec(h, N(h), dN(h), N(0.0), N(-h), dN(0.0))
        emb = h * (7.0 / 60.0) * al
        old, _ = FM.eest2_vec(h, N(h), dN(h), N(0.0), N(-h), Nn2=N(-2 * h))
        worst_q = max(worst_q, abs(emb - old) / max(abs(old), 1e-300))
    ew, info = X.load_ewom("pe_pfloor", SETS)
    return {"identity_vs_step1_form_max_rel": worst_id, "quartic_vs_steps2_form_max_rel": worst_q,
            "numerics_EWom_x0_factor": info["ratio_to_7_60_at_0"],
            "pass": bool(worst_id <= 1e-12 and worst_q <= 1e-9)}


# ------------------------------------------------------------------------------------------------ K4
def k4():
    wset, d = set_weights("pe_pfloor")
    E = [float(v) for v in d["E"]]
    ew, einfo = X.load_ewom("pe_pfloor", SETS)
    wb = einfo["W_bound_sup_x_le_0"]
    us = lambda t: np.exp(0.5 * t) + np.sin(1.3 * t)
    dus = lambda t: 0.5 * np.exp(0.5 * t) + 1.3 * np.cos(1.3 * t)
    d2us = lambda t: 0.25 * np.exp(0.5 * t) - 1.69 * np.sin(1.3 * t)
    sc = []
    with wset:
        for x in (0.0, -0.1, -1.0, -10.0, -100.0, -1000.0, -2000.0):
            row = {"x": x, "h": [], "true": [], "ratio_emb": [], "ratio_bound": [], "ratio_7_1440": []}
            for h in (0.2, 0.1, 0.05, 0.025):
                lam = x / h
                t0 = 0.4
                L = (lambda v, lam=lam: lam * v)
                N = lambda t, lam=lam: dus(t) - lam * us(t)
                dN = lambda t, lam=lam: d2us(t) - lam * dus(t)
                F_ = FM.F8(L, h, us(t0), N(t0), N(t0 - h))
                c0 = FM.Lhs8(L, h, 0.0, N(t0 + h), dN(t0 + h))
                e1 = FM.Lhs8(L, h, 1.0, 0.0, 0.0)
                u1 = (F_ - c0) / e1
                true = u1 - us(t0 + h)
                al = X.alpha_vec(h, N(t0 + h), dN(t0 + h), N(t0), N(t0 - h), dN(t0))
                emb = h * pev(ew, x) / pev(E, x) * al
                old, _ = FM.eest2_vec(h, N(t0 + h), dN(t0 + h), N(t0), N(t0 - h), Nn2=N(t0 - 2 * h))
                row["h"].append(h)
                row["true"].append(float(abs(true)))
                row["ratio_emb"].append(float(abs(emb) / abs(true)))
                row["ratio_bound"].append(float(wb * h * abs(al) / abs(true)))
                row["ratio_7_1440"].append(float(abs(old) / abs(true)))
            sc.append(row)
    # (b) 1-D forced heat equation, exact semi-discrete solution u*(t) = sum of 3 smooth modes; N = g(t) (u-free)
    n = 32
    xg = 2 * np.pi * np.arange(n) / n
    dx = xg[1]
    D = 0.5
    Lm = D * (np.roll(np.eye(n), 1, 1) - 2 * np.eye(n) + np.roll(np.eye(n), -1, 1)) / dx ** 2
    lmax = float(np.max(np.abs(np.linalg.eigvalsh(Lm))))
    modes = [np.sin(xg), np.cos(2 * xg), np.sin(5 * xg + 0.3), np.cos(13 * xg)]
    tf = [(lambda t: np.cos(t), lambda t: -np.sin(t), lambda t: -np.cos(t)),
          (lambda t: np.exp(0.3 * t), lambda t: 0.3 * np.exp(0.3 * t), lambda t: 0.09 * np.exp(0.3 * t)),
          (lambda t: np.sin(2 * t), lambda t: 2 * np.cos(2 * t), lambda t: -4 * np.sin(2 * t)),
          (lambda t: np.cos(0.7 * t), lambda t: -0.7 * np.sin(0.7 * t), lambda t: -0.49 * np.cos(0.7 * t))]
    U = lambda t, k=0: sum(m * f[k](t) for m, f in zip(modes, tf))
    I = np.eye(n)
    Lf = (lambda v: Lm @ v)
    pde = []
    with wset:
        for h in (0.2, 0.1, 0.05, 0.025, 0.0125):
            t0 = 0.4
            Nf = lambda t: U(t, 1) - Lm @ U(t, 0)
            dNf = lambda t: U(t, 2) - Lm @ U(t, 1)
            F_ = FM.F8(Lf, h, U(t0), Nf(t0), Nf(t0 - h))
            c0 = FM.Lhs8(Lf, h, np.zeros(n), Nf(t0 + h), dNf(t0 + h))
            Emat = np.column_stack([FM.Lhs8(Lf, h, I[:, i], 0 * I[:, i], 0 * I[:, i]) for i in range(n)])
            u1 = np.linalg.solve(Emat, F_ - c0)
            true = u1 - U(t0 + h)
            al = X.alpha_vec(h, Nf(t0 + h), dNf(t0 + h), Nf(t0), Nf(t0 - h), dNf(t0))
            v = FM.horner(Lf, [c * al for c in ew], h)                    # EW_om(X) alpha
            emb = h * np.linalg.solve(Emat, v)                             # E(X)^{-1}: dense here (runner: factors)
            old, _ = FM.eest2_vec(h, Nf(t0 + h), dNf(t0 + h), Nf(t0), Nf(t0 - h), Nn2=Nf(t0 - 2 * h))
            nt = float(np.linalg.norm(true))
            pde.append({"h": h, "h_lambda_max": h * lmax, "true": nt, "ratio_emb": float(np.linalg.norm(emb)) / nt,
                        "ratio_bound": wb * h * float(np.linalg.norm(al)) / nt,
                        "ratio_7_1440": float(np.linalg.norm(old)) / nt,
                        "cos_angle_emb_true": float(np.dot(emb, true) / (np.linalg.norm(emb) * nt))})
    return {"scalar": sc, "pde1d": pde, "pde1d_lambda_max": lmax, "W_bound": wb,
            "claim_old_over_true_vs_x3_over_35": [{"x": r["x"], "old_over_true_finest_h": r["ratio_7_1440"][-1],
                                                    "abs_x3_over_35": abs(r["x"]) ** 3 / 35.0} for r in sc]}


# ------------------------------------------------------------------------------------------------ K5 (P10 predictor)
def hpred_uP(L, h, un, Nn, Nn1, hNdn):
    """The +hpred formula through the production formulas: u^P = E^-1 [F + h EW_{n+1} N^P + h EW_d (h Ndot^P)]."""
    NP, hNdP = X.hpred_vectors(Nn, Nn1, hNdn)
    F_ = FM.F8(L, h, un, Nn, Nn1)
    rhs = F_ + FM.horner(L, [h * FM._c(W.WNP1, k) * NP + h * FM._c(W.WD, k) * hNdP for k in range(6)], h)
    return rhs, NP, hNdP


def k5():
    out = {}
    wset, _ = set_weights("pe_pfloor")
    rng = np.random.default_rng(5)
    worst_v = 0.0
    for _ in range(200):                              # (a) the extrapolation is exact on quadratics in t
        a, b, c = rng.standard_normal(3)
        h = rng.uniform(0.01, 1.0)
        N = lambda s: a + b * s + c * s * s           # s = (t - t_n)/h
        NP, hNdP = X.hpred_vectors(N(0.0), N(-1.0), b)
        worst_v = max(worst_v, abs(NP - N(1.0)), abs(hNdP - (b + 2 * c)))
    worst_u = 0.0                                     # (a') u^P = u(t_{n+1}) exactly for u = t^k, k <= 2, every x
    with wset:
        for x in (0.0, -0.5, -1.0, -10.0, -100.0, -1000.0, -1e4):
            for J in range(3):
                h, t0 = 0.37, 0.6
                lam = x / h
                L = (lambda v, lam=lam: lam * v)
                u = lambda t, J=J: t ** J
                du = lambda t, J=J: J * t ** (J - 1) if J else 0.0
                d2u = lambda t, J=J: J * (J - 1) * t ** (J - 2) if J > 1 else 0.0
                N = lambda t, lam=lam: du(t) - lam * u(t)
                dN = lambda t, lam=lam: d2u(t) - lam * du(t)
                rhs, _, _ = hpred_uP(L, h, u(t0), N(t0), N(t0 - h), h * dN(t0))
                e1 = FM.Lhs8(L, h, 1.0, 0.0, 0.0)
                uP = rhs / e1
                worst_u = max(worst_u, abs(uP - u(t0 + h)) / max(1.0, abs(u(t0 + h))))
    out["quadratic_extrapolation_max_abs"] = worst_v
    out["uP_exact_on_t^k_k<=2_all_x_max_rel"] = worst_u
    out["exact_pass"] = bool(worst_v <= 1e-13 and worst_u <= 1e-12)
    # (b) first-pass residual and Newton passes vs SBDF2 and u_n on the 1-D nonlinear mirror (K2 problem, stiffer D)
    n = 32
    xg = 2 * np.pi * np.arange(n) / n
    dx = xg[1]
    rows = []
    for D, h in ((7.0, 0.05), (7.0, 0.0125), (2.0, 0.025)):
        Lm = D * (np.roll(np.eye(n), 1, 1) - 2 * np.eye(n) + np.roll(np.eye(n), -1, 1)) / dx ** 2
        lmax = float(np.max(np.abs(np.linalg.eigvalsh(Lm))))
        pb = Problem(Lm, np.cos(xg), 0.5 * np.sin(2 * xg) + 0.3)
        u0 = pb.ref(0.5 + 0.3 * np.sin(xg), -10.0, 0.0)
        u1 = pb.ref(u0, 0.0, h)
        I = np.eye(n)
        res = {"hpred": [], "sbdf2": [], "u_n": []}
        its = {"hpred": [], "sbdf2": [], "u_n": []}
        um, un, tn = u0, u1, h
        with wset:
            Emat = np.column_stack([FM.Lhs8(pb.L, h, I[:, i], 0 * I[:, i], 0 * I[:, i]) for i in range(n)])
            for k in range(6):
                Nn, Nn1 = pb.N(un, tn), pb.N(um, tn - h)
                F_ = FM.F8(pb.L, h, un, Nn, Nn1)
                G = lambda u: FM.Lhs8(pb.L, h, u, pb.N(u, tn + h), pb.Nd(u, tn + h)) - F_
                rhs, _, _ = hpred_uP(pb.L, h, un, Nn, Nn1, h * pb.Nd(un, tn))
                cand = {"hpred": np.linalg.solve(Emat, rhs),
                        "sbdf2": np.linalg.solve(I - (2.0 / 3.0) * h * Lm,
                                                 (2.0 / 3.0) * (2.0 * un - 0.5 * um + h * (2.0 * Nn - Nn1))),
                        "u_n": un}
                g_ref = float(np.linalg.norm(G(un)))
                for kk, uP in cand.items():
                    res[kk].append(float(np.linalg.norm(G(uP))) / g_ref)
                    u_, m = uP.copy(), 0                  # Newton (FD Jacobian) to |G| <= 1e-10 |G(u_n)|
                    while float(np.linalg.norm(G(u_))) > 1e-10 * g_ref and m < 20:
                        u_, _ = newton(G, u_, tol=0.0, maxit=1)
                        m += 1
                    its[kk].append(m)
                unew = newton(G, un)[0]
                um, un, tn = un, unew, tn + h
        rows.append({"D": D, "h": h, "h_lambda_max": h * lmax,
                     "G_uP_over_G_un_mean": {k: float(np.mean(v)) for k, v in res.items()},
                     "newton_passes_mean": {k: float(np.mean(v)) for k, v in its.items()}})
    out["mirror"] = rows
    return out



def main():
    OUT["K1"] = k1()
    print("K1", json.dumps(OUT["K1"]))
    OUT["K3"] = k3()
    print("K3", json.dumps(OUT["K3"]))
    OUT["K4"] = k4()
    for r in OUT["K4"]["scalar"]:
        print("K4 scalar x=%8.1f true %s  emb/true %s  bound/true %s  7/1440/true %s" % (
            r["x"], ["%.2e" % v for v in r["true"]], ["%.4f" % v for v in r["ratio_emb"]],
            ["%.3g" % v for v in r["ratio_bound"]], ["%.3g" % v for v in r["ratio_7_1440"]]))
    for r in OUT["K4"]["pde1d"]:
        print("K4 pde1d h=%.4f h|lam|max=%7.1f true %.2e emb/true %.4f cos %.6f bound/true %.3g 7/1440/true %.3g" % (
            r["h"], r["h_lambda_max"], r["true"], r["ratio_emb"], r["cos_angle_emb_true"], r["ratio_bound"],
            r["ratio_7_1440"]))
    OUT["K2"] = k2()
    for r in OUT["K2"]["scalar"]:
        print("K2 scalar lam=%g local %s ord %s | global hems %s ord %s | oracle %s ord %s" % (
            r["lam"], ["%.2e" % v for v in r["local_err_start"]], ["%.2f" % v for v in r["local_order"] if v],
            ["%.2e" % v for v in r["global_err_hems_start"]], ["%.2f" % v for v in r["global_order_hems"] if v],
            ["%.2e" % v for v in r["global_err_oracle_start"]], ["%.2f" % v for v in r["global_order_oracle"] if v]))
    p = OUT["K2"]["pde1d"]
    print("K2 pde1d h|lam|max %s local %s ord %s | global hems %s ord %s | oracle %s ord %s | hems/oracle %s" % (
        ["%.0f" % v for v in p["h_lambda_max"]], ["%.2e" % v for v in p["local_err_start"]],
        ["%.2f" % v for v in p["local_order"] if v], ["%.2e" % v for v in p["global_err_hems_start"]],
        ["%.2f" % v for v in p["global_order_hems"] if v], ["%.2e" % v for v in p["global_err_oracle_start"]],
        ["%.2f" % v for v in p["global_order_oracle"] if v], ["%.3f" % v for v in p["hems_over_oracle_global"]]))
    OUT["K5"] = k5()
    print("K5", json.dumps({k: v for k, v in OUT["K5"].items() if k != "mirror"}))
    for r in OUT["K5"]["mirror"]:
        print("K5 mirror h|lam|max %6.1f  |G(uP)|/|G(u_n)| %s  Newton passes %s" % (
            r["h_lambda_max"], {k: "%.2e" % v for k, v in r["G_uP_over_G_un_mean"].items()},
            r["newton_passes_mean"]))
    os.makedirs(os.path.join(HERE, "..", "checks"), exist_ok=True)
    json.dump(OUT, open(os.path.join(HERE, "..", "checks", "x4s_checks.json"), "w"), indent=1)
    allfin = finite_max([v for r in OUT["K4"]["scalar"] for v in r["ratio_emb"]])
    print("K4 max emb/true over the scalar grid (finite):", allfin)


if __name__ == "__main__":
    main()
