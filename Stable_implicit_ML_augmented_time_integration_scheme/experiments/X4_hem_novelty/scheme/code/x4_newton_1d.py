"""X4N laptop checks, numpy + scipy only (< 300 MB): the Newton corrector after the Hermite predictor, through the
PRODUCTION step formulas (e8_formulas F8 / Lhs8 / horner via x4s_checks, weights swapped exactly as the runner swaps
them), on a 1-D periodic nonlinear heat problem with a non-heat reaction term:
    f(u, t) = d/dx( kap(u) du/dx ) + r(u) + s(x, t),   kap = k0 u^3,  r = -0.3 (u - 1)^2,  s = s0(x)(1 + 0.5 sin 1.3 t)
L = the exact Jacobian of the HEAT term at u_n (as in 3-D: L is the heat block only); N = f - L u;
Ndot(u) = (J(u) - L) f(u) + s_t;  exact tangent of the left side:
    A_ex v = E v - h EW_{n+1}(J - L) v - h^2 EW_d [ f''[f, v] + (J - L) J v ]       (J, f'' analytic, checked by FD)
Variants per step (every one from the SAME Hermite predictor u^P = E^-1[F + h EW_{n+1} N^P + h EW_d h Ndot^P]):
    full       exact-tangent Newton to |d| <= 1e-13 (the implicit solution)
    hp0        predictor only (no correction)
    one_ex     ONE correction, exact tangent (with f'')
    one_noH    ONE correction, tangent at u^P without f''[f, .]
    one_chS    ONE correction, production S-family chord (frozen at u_n, both products, no f'')
    one_chH    ONE correction, production H-family chord (frozen at u_n, item 3: no h^2 EW_d term at all)
    two_ex     TWO corrections, exact tangent
    ad_ex      ADAPTIVE (Sanaa's mode): correct until |d_k| <= 0.1 e_est, exact tangent (e_est = the embedded
               rational estimator h |E^-1 EW_om alpha| at the current iterate), cap 8
    ad_noH     the same without f''
    pr_ex      ADAPTIVE on the PRECONDITIONED residual (the 3-D +e1r clause): after correction k accept when
               |E(X)^-1 G(u_k)| <= 0.1 e_est(u_k) (E^-1 = the heat-block preconditioner of the step; it predicts the
               NEXT update); exact tangent, cap 8
    pr_noH     the same without f''
Cases: 'heater' (u in [1, 1.5], kap contrast 3.4x), 'hotspot' (u0 = 1 + 3 exp(-(x-pi)^2/0.3): 64x contrast at the
start).  Oracle history (u(t0), u(t0+h) from Radau rtol 1e-12), march to T, global max-abs error vs Radau.
Also: LINEAR test (f = Lm u + B u + s, B constant): one exact correction == the full linear solve to round-off;
tangent check (nested f'' vs central FD of J f); post-correction residual vs e_est per step at the stiff rungs.
    python x4_newton_1d.py  -> ../checks/x4n_1d.json (+ stdout log)
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x4s_checks as K  # noqa: E402  (production formulas + weight swap; jax-free)
import x4s_switch as X  # noqa: E402

FM, W = K.FM, K.W
CHK = os.path.join(HERE, "..", "checks")
EWOM = {"pe_pfloor": os.path.join(HERE, "..", "sets", "numerics_lf", "rHEM2_estimator_EWomega_v1.json"),
        "pe_deg3": os.path.join(HERE, "..", "sets", "numerics_lf", "rHEM2_Edeg3_numerators_v2.json")}


def rms(v):
    return float(np.sqrt(np.mean(np.asarray(v) ** 2)))


class Heat1D:
    def __init__(self, n, k0, s_amp, linear=False):
        self.n = n
        self.x = 2 * np.pi * np.arange(n) / n
        self.dx = self.x[1]
        self.k0 = k0
        self.s0 = s_amp * (1.0 + 0.5 * np.cos(self.x)) * np.exp(-((self.x - 2.0) ** 2) / 0.8)
        self.linear = linear
        I = np.eye(n)
        self.Dp = (np.roll(I, -1, 0) - I) / self.dx            # (D+ u)_i = (u_{i+1} - u_i)/dx  (face i+1/2)
        self.Av = 0.5 * (np.roll(I, -1, 0) + I)                 # face average
        self.Dm = (I - np.roll(I, 1, 0)) / self.dx              # (D- F)_i = (F_{i+1/2} - F_{i-1/2})/dx
        if linear:
            self.Lm = k0 * self.Dm @ self.Dp
            rng = np.random.default_rng(3)
            B = rng.standard_normal((n, n)) / n
            self.B = -0.5 * np.eye(n) + 0.3 * (B - B.T) + 0.1 * B

    def s(self, t):
        return self.s0 * (1.0 + 0.5 * np.sin(1.3 * t))

    def st(self, t):
        return self.s0 * 0.65 * np.cos(1.3 * t)

    # heat term and its derivatives (analytic)
    def kap(self, w):
        return self.k0 * w ** 3

    def dkap(self, w):
        return 3.0 * self.k0 * w ** 2

    def d2kap(self, w):
        return 6.0 * self.k0 * w

    def heat(self, u):
        if self.linear:
            return self.Lm @ u
        w = self.Av @ u
        return self.Dm @ (self.kap(w) * (self.Dp @ u))

    def Jheat(self, u):
        if self.linear:
            return self.Lm
        w = self.Av @ u
        g = self.Dp @ u
        return self.Dm @ (np.diag(self.dkap(w) * g) @ self.Av + np.diag(self.kap(w)) @ self.Dp)

    def H2heat(self, u, a, b):
        """heat''(u)[a, b]."""
        if self.linear:
            return 0.0 * u
        w = self.Av @ u
        g = self.Dp @ u
        wa, wb, ga, gb = self.Av @ a, self.Av @ b, self.Dp @ a, self.Dp @ b
        return self.Dm @ (self.d2kap(w) * wa * wb * g + self.dkap(w) * (wa * gb + wb * ga))

    def react(self, u):
        return self.B @ u if self.linear else -0.3 * (u - 1.0) ** 2

    def Jreact(self, u):
        return self.B if self.linear else np.diag(-0.6 * (u - 1.0))

    def H2react(self, u, a, b):
        return 0.0 * u if self.linear else -0.6 * a * b

    def f(self, u, t):
        return self.heat(u) + self.react(u) + self.s(t)

    def J(self, u):
        return self.Jheat(u) + self.Jreact(u)

    def H2(self, u, a, b):
        return self.H2heat(u, a, b) + self.H2react(u, a, b)

    def ref(self, u0, ta, tb):
        from scipy.integrate import solve_ivp
        r = solve_ivp(lambda t, u: self.f(u, t), (ta, tb), u0, method="Radau", rtol=1e-12, atol=1e-14,
                      jac=lambda t, u: self.J(u))
        assert r.success, r.message
        return r.y[:, -1]


def mat(fn, n):
    I = np.eye(n)
    return np.column_stack([fn(I[:, i]) for i in range(n)])


class Step:
    """One rHEM2 step from (u_{n-1}, u_n) at t_n with the swapped weights (call inside the weights context)."""

    def __init__(self, pb, um, un, tn, h, ewom):
        self.pb, self.h, self.t1 = pb, h, tn + h
        n = pb.n
        self.Lm = pb.Jheat(un)
        self.L = lambda v: self.Lm @ v
        self.Jn = pb.J(un)
        Nn = pb.f(un, tn) - self.L(un)
        Nn1 = pb.f(um, tn - h) - self.L(um)
        Ndn = (self.Jn - self.Lm) @ pb.f(un, tn) + pb.st(tn)
        self.Nn, self.Nn1, self.Ndn = Nn, Nn1, Ndn
        self.F = FM.F8(self.L, h, un, Nn, Nn1)
        self.Emat = mat(lambda v: FM.Lhs8(self.L, h, v, 0 * v, 0 * v), n)
        NP, hNdP = X.hpred_vectors(Nn, Nn1, h * Ndn)
        rhs = self.F + FM.horner(self.L, [h * FM._c(W.WNP1, k) * NP + h * FM._c(W.WD, k) * hNdP for k in range(6)], h)
        self.uP = np.linalg.solve(self.Emat, rhs)
        self.ewom = ewom
        self.EWm = mat(lambda v: FM.horner(self.L, [c * v for c in ewom], h), n)

    def NNd(self, u):
        fu = self.pb.f(u, self.t1)
        return fu - self.L(u), (self.pb.J(u) - self.Lm) @ fu + self.pb.st(self.t1), fu

    def G(self, u):
        N, Nd, _ = self.NNd(u)
        return FM.Lhs8(self.L, self.h, u, N, Nd) - self.F

    def A(self, u, kind):
        h, L, pb = self.h, self.L, self.pb
        if kind in ("ex", "noH"):
            Ju = pb.J(u)
            fu = pb.f(u, self.t1)

            def av(v):
                Jv = Ju @ v
                h2 = Ju @ Jv - L(Jv) + (pb.H2(u, fu, v) if kind == "ex" else 0.0)
                return FM.Lhs8(L, h, v, Jv - L(v), h2)
        elif kind == "chS":
            def av(v):
                Jv = self.Jn @ v
                return FM.Lhs8(L, h, v, Jv - L(v), self.Jn @ Jv - L(Jv))
        elif kind == "chH":
            def av(v):
                return FM.Lhs8(L, h, v, self.Jn @ v - L(v), 0 * v)
        return mat(av, pb.n)

    def eest(self, u):
        N1, Nd1, _ = self.NNd(u)
        al = X.alpha_vec(self.h, N1, Nd1, self.Nn, self.Nn1, self.Ndn)
        return self.h * rms(np.linalg.solve(self.Emat, self.EWm @ al))

    def correct(self, u, kind):
        g = self.G(u)
        d = -np.linalg.solve(self.A(u, kind), g)
        return u + d, d, g

    def run(self, mode):
        """mode: ('fixed', kind, k) | ('adapt', kind) | ('full',).  Returns u, info."""
        u = self.uP.copy()
        info = {"corr": 0, "G": [rms(self.G(u))], "e": [self.eest(u)], "d": []}
        if mode[0] == "full":
            for _ in range(40):
                u, d, _ = self.correct(u, "ex")
                info["corr"] += 1
                if rms(d) <= 1e-13 * max(1.0, rms(u)):
                    break
            return u, info
        if mode[0] == "fixed":
            for _ in range(mode[2]):
                u, d, _ = self.correct(u, mode[1])
                info["corr"] += 1
                info["d"].append(rms(d))
                info["G"].append(rms(self.G(u)))
                info["e"].append(self.eest(u))
            return u, info
        for _ in range(8):                                # adaptive: until |d_k| (or |E^-1 G(u_k)|) <= 0.1 e_est(u_k)
            u, d, _ = self.correct(u, mode[1])
            info["corr"] += 1
            info["d"].append(rms(d))
            e = self.eest(u)
            g = self.G(u)
            info["e"].append(e)
            info["G"].append(rms(g))
            crit = rms(np.linalg.solve(self.Emat, g)) if mode[0] == "adapt_pr" else rms(d)
            if crit <= 0.1 * e:
                break
        return u, info


MODES = {"full": ("full",), "hp0": ("fixed", "ex", 0), "one_ex": ("fixed", "ex", 1), "one_noH": ("fixed", "noH", 1),
         "one_chS": ("fixed", "chS", 1), "one_chH": ("fixed", "chH", 1), "two_ex": ("fixed", "ex", 2),
         "ad_ex": ("adapt", "ex"), "ad_noH": ("adapt", "noH"), "pr_ex": ("adapt_pr", "ex"),
         "pr_noH": ("adapt_pr", "noH")}


def march(pb, u0, u1, h, nsteps, setname, mode):
    wc, _ = K.set_weights(setname)
    ewom = [float(v) for v in json.load(open(EWOM[setname]))["EW_om"]]
    um, un = u0, u1
    corr, ratio1 = [], []
    with wc:
        for k in range(1, nsteps):
            st = Step(pb, um, un, k * h, h, ewom)
            u, info = st.run(MODES[mode])
            corr.append(info["corr"])
            if mode == "one_ex":                          # caveat diagnostic: |G(u_1)| and the NEXT update vs e_est
                d2 = rms(np.linalg.solve(st.A(u, "ex"), st.G(u)))
                pg1 = rms(np.linalg.solve(st.Emat, st.G(u)))
                ratio1.append({"G1_over_e": info["G"][1] / info["e"][1], "d2_over_e": d2 / info["e"][1],
                               "d1_over_e": info["d"][0] / info["e"][1], "PG1_over_e": pg1 / info["e"][1]})
            um, un = un, u
    return un, corr, ratio1


def orders(hs, es):
    return [math.log(es[i] / es[i + 1]) / math.log(hs[i] / hs[i + 1]) if (es[i] > 0 and es[i + 1] > 0) else None
            for i in range(len(hs) - 1)]


def case_run(name, pb, u0, T, hs, setname, modes):
    uT = pb.ref(u0, 0.0, T)
    lam = float(np.max(np.abs(np.linalg.eigvals(pb.Jheat(u0)))))
    out = {"case": name, "set": setname, "h": hs, "x_max_at_t0": [h * lam for h in hs], "err": {}, "order": {},
           "corr_mean": {}, "corr_max": {}, "caveat_one_ex": {}}
    for m in modes:
        es, cm, cx, cav = [], [], [], []
        for h in hs:
            n = int(round(T / h))
            u1 = pb.ref(u0, 0.0, h)
            un, corr, r1 = march(pb, u0, u1, h, n, setname, m)
            es.append(float(np.max(np.abs(un - uT))))
            cm.append(float(np.mean(corr)) if corr else 0.0)
            cx.append(int(max(corr)) if corr else 0)
            if r1:
                cav.append({"G1_over_e_max": max(x["G1_over_e"] for x in r1),
                            "d2_over_e_max": max(x["d2_over_e"] for x in r1),
                            "d1_over_e_max": max(x["d1_over_e"] for x in r1),
                            "frac_steps_G1_le_0.1e": float(np.mean([x["G1_over_e"] <= 0.1 for x in r1])),
                            "frac_steps_d2_le_0.1e": float(np.mean([x["d2_over_e"] <= 0.1 for x in r1])),
                            "PG1_over_e_max": max(x["PG1_over_e"] for x in r1),
                            "frac_steps_PG1_le_0.1e": float(np.mean([x["PG1_over_e"] <= 0.1 for x in r1])),
                            "PG1_over_d2_max": max(x["PG1_over_e"] / x["d2_over_e"] for x in r1 if x["d2_over_e"] > 0),
                            "PG1_over_d2_min": min(x["PG1_over_e"] / x["d2_over_e"] for x in r1 if x["d2_over_e"] > 0)})
        out["err"][m], out["order"][m], out["corr_mean"][m], out["corr_max"][m] = es, orders(hs, es), cm, cx
        if cav:
            out["caveat_one_ex"] = cav
        print("  %s %s %-8s err %s ord %s corr %s" % (name, setname, m, ["%.2e" % e for e in es],
                                                      ["%.2f" % o if o else None for o in orders(hs, es)], cm),
              flush=True)
    return out


def tangent_check():
    """L008: nested analytic f''[f, v] + J J v against a central FD of u -> J(u) f(u) (independent path)."""
    pb = Heat1D(32, 0.5, 1.0)
    rng = np.random.default_rng(7)
    u = 1.0 + 0.5 * np.exp(-((pb.x - 3) ** 2) / 0.4) + 0.05 * rng.standard_normal(32)
    v = rng.standard_normal(32)
    t = 0.3
    Jf = lambda w: pb.J(w) @ pb.f(w, t)
    an = pb.H2(u, pb.f(u, t), v) + pb.J(u) @ (pb.J(u) @ v)
    worst = []
    for e in (1e-4, 1e-5):
        fd = (Jf(u + e * v) - Jf(u - e * v)) / (2 * e)
        worst.append(float(np.linalg.norm(fd - an) / np.linalg.norm(an)))
    Jfd = (pb.f(u + 1e-6 * v, t) - pb.f(u - 1e-6 * v, t)) / 2e-6
    return {"rel_err_vs_central_fd": worst, "J_rel_err": float(np.linalg.norm(Jfd - pb.J(u) @ v) /
                                                               np.linalg.norm(Jfd)),
            "pass": bool(min(worst) <= 1e-7)}


def linear_check():
    """f = Lm u + B u + s: one exact correction from the Hermite predictor == the full linear solve (round-off)."""
    pb = Heat1D(32, 1.0, 1.0, linear=True)
    u0 = 1.0 + 0.3 * np.sin(pb.x)
    out = []
    for setname in ("pe_deg3", "pe_pfloor"):
        wc, _ = K.set_weights(setname)
        ewom = [float(v) for v in json.load(open(EWOM[setname]))["EW_om"]]
        with wc:
            for h in (0.5, 0.05, 0.005):
                u1 = pb.ref(u0, 0.0, h)
                st = Step(pb, u0, u1, h, h, ewom)
                uo, _ = st.run(MODES["one_ex"])
                Am = st.A(st.uP, "ex")
                ul = np.linalg.solve(Am, Am @ st.uP - st.G(st.uP))        # the linear step solved directly
                lam = float(np.max(np.abs(np.linalg.eigvals(pb.Lm))))
                out.append({"set": setname, "h": h, "x_max": h * lam,
                            "one_vs_direct_rel": float(np.max(np.abs(uo - ul)) / np.max(np.abs(ul))),
                            "residual_after_one_rel": rms(st.G(uo)) / max(rms(st.G(st.uP)), 1e-300),
                            "residual_after_one_over_F": rms(st.G(uo)) / rms(st.F),
                            "cond_A": float(np.linalg.cond(Am))})
    for r in out:                                         # round-off scale of a dense solve: cond(A) eps
        r["roundoff_bound"] = 10.0 * np.finfo(float).eps * r["cond_A"]
    return {"rows": out, "pass": all(r["one_vs_direct_rel"] <= max(1e-13, r["roundoff_bound"]) for r in out)}


def main():
    t0 = time.time()
    res = {"tangent": tangent_check()}
    print("tangent", res["tangent"], flush=True)
    res["linear"] = linear_check()
    print("linear", res["linear"]["pass"], [("%s %.3g %.2e" % (r["set"], r["x_max"], r["one_vs_direct_rel"]))
                                            for r in res["linear"]["rows"]], flush=True)
    n = 48
    modes = list(MODES)
    rows = []
    # heater: k0 = 2, u in ~[1, 1.5]; x_max = h |lam_max| from ~650 down to ~20
    pbh = Heat1D(n, 2.0, 2.0)
    u0h = pbh.ref(1.0 + 0.2 * np.sin(pbh.x), -3.0, 0.0)          # developed (forced) state
    for setname in ("pe_deg3", "pe_pfloor"):
        rows.append(case_run("heater", pbh, u0h, 1.6, [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125], setname, modes))
    # hot spot: 64x conductivity contrast at the start (u from 1 to 4, kap ~ u^3), weak source
    pbs = Heat1D(n, 0.05, 0.2)
    u0s = 1.0 + 3.0 * np.exp(-((pbs.x - np.pi) ** 2) / 0.3)
    for setname in ("pe_deg3",):
        rows.append(case_run("hotspot", pbs, u0s, 1.6, [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125], setname, modes))
    res["cases"] = rows
    res["wall_s"] = time.time() - t0
    os.makedirs(CHK, exist_ok=True)
    json.dump(res, open(os.path.join(CHK, "x4n_1d.json"), "w"), indent=1)
    print("done %.0f s" % res["wall_s"])


if __name__ == "__main__":
    main()
