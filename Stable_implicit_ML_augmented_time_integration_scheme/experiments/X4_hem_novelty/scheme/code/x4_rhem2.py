"""X4R: rHEM2(E3) in W-form -- the step of inputs/RHEM2_DEPLOY_SPEC.md (sha256 38a7bc92...) sections 1-7, backend-generic.

Pure python at import (numpy only).  Arrays may be numpy or jax.numpy: every array operation goes through the
problem object (prob.xp, prob.dot, prob.norm, prob.L*, prob.f ...), so the 1-D laptop mirror (x4_rbench1d.py) and the
3-D adapter (x4_re31.py) run THIS step code.

Formula (spec section 1, W-form; the E-form is NOT implemented here):
    u_{n+1} - dt W1(X) N(u_{n+1}) - dt^2 Wd(X) Ndot(u_{n+1}) = (P/E)(X) u_n + dt W0(X) N_n + dt Wm(X) N_{n-1}
    X = dt L,  W = EW / E,  N(u) = f(u,t) - L u,  Ndot(u) = J(u) f(u) + f_t(u) - L f(u)
Every weighted vector = E(X)^-1 [ sum_* EW_*(X) v_* ]: one Horner pass of L-applications + ONE partial-fraction action
    E(X)^-1 v = c1 (I - g1 dt L)^-1 v + 2 Re[ c2 (I - g2 dt L)^-1 v ]                     (3 solves; complex = 2 real)
Option 'polewise' (OFF by default, NOT the spec's route, a declared alternative for the large-|x| study): the same 3
solves with the per-pole right sides  E^-1 EW(X) v = sum_k c_k EW(rho_k) (I - g_k X)^-1 v  (valid because every EW_* has
degree < 3; no Horner, no x^2-amplified right side inside the inexact solves).

Step (spec section 4), stop rule (section 5), embedded estimate (section 6), one-step start (section 7).  Choices the
spec does not fix are listed in DECLARED and recorded in every run.
"""
import math
import time
from fractions import Fraction as Fr


# ------------------------------------------------------------------------------------------------ coefficients (exact)
EX = {
    "E": [Fr(1), Fr(-11, 16), Fr(5, 24), Fr(-1, 32)],
    "P": [Fr(1), Fr(5, 16), Fr(1, 48)],
    "EW1": [Fr(29, 48), Fr(-5, 24), Fr(1, 32)],
    "EW0": [Fr(5, 12), Fr(1, 48)],
    "EWm": [Fr(-1, 48)],
    "EWd": [Fr(-1, 8), Fr(1, 32)],
    "EWom": [Fr(7, 48)],
    # one-step member (spec section 7)
    "S_P": [Fr(1), Fr(5, 16), Fr(1, 48)],
    "S_W1": [Fr(1, 2), Fr(-5, 24), Fr(1, 32)],
    "S_W0": [Fr(1, 2), Fr(1, 48)],
    "S_Wd0": [Fr(1, 12)],
    "S_Wd1": [Fr(-1, 12), Fr(1, 32)],
}
C = {k: [float(x) for x in v] for k, v in EX.items()}

DECLARED = {
    "start_predictor": "one-step start: explicit predictor of the same family, N(u1) ~ N0 + dt Ndot0, Ndot(u1) ~ Ndot0, "
                       "u^P = E^-1[P u0 + dt EW0s N0 + dt^2 EWd0 Ndot0 + dt EW1s (N0 + dt Ndot0) + dt^2 EWd1 Ndot0] "
                       "(1 action); guard: admissible else u0; then L <- L(u^P) (spec section 7 fixes neither)",
    "first_steps_tight": "the start step AND the first two-step step after it are solved to |du| <= 1e-9 (1 + |u|) "
                         "(section 7 / section 5; e_prev does not exist before the first two-step estimate)",
    "backtracking": "tight solves: residual backtracking lambda <- lambda/2 while |G(u + lambda du)| > (1 - 1e-4 lambda)"
                    " |G(u)|, at most 8 halvings",
    "gmres": "unpreconditioned GMRES, no restart, modified Gram-Schmidt with one re-orthogonalisation pass, rtol 1e-9 "
             "on the Arnoldi residual estimate, x0 = 0, at most GMRES_MAX vectors; 'stagnation' = GMRES_MAX reached "
             "with relative residual > GMRES_STAG",
    "inner_product": "prob.dot (1-D: plain Euclidean; 3-D: the run's fixed field-weighted product, the same weights as "
                     "prob.norm)",
    "ft": "f_t enters Ndot only through prob.ft (1-D heater: analytic; 3-D: f is autonomous, f_t = 0)",
    "tcyc": "option: tangent shifted solves by a fixed number of stationary MG cycles (linear operator; outer GMRES "
            "unchanged); residual / predictor / estimate solves converged",
    "hessian_term": "default ON (spec section 6 tangent); option nohess drops it (spec section 8: allowed option)",
}

GMRES_MAX = 60
GMRES_STAG = 1e-6
NEWTON_MAX = 10
THETA = 0.1
TIGHT = 1e-9


def _pf():
    """Poles / residues / shifts / weights of 1/E in float64 (numpy roots + 3 Newton polishes on E; no extra
    dependency on the cluster).  Checked against the spec's printed 9-digit values (SPEC_PF below, |dev| <= 1e-8) and
    against 40-digit mpmath values in x4_rspec_checks.py."""
    import numpy as np
    E = [float(x) for x in EX["E"]]
    Ef = lambda x: E[0] + E[1] * x + E[2] * x ** 2 + E[3] * x ** 3          # noqa: E731
    Ep = lambda x: E[1] + 2 * E[2] * x + 3 * E[3] * x ** 2                  # noqa: E731
    roots = np.roots(E[::-1])
    re_ = [complex(r) for r in roots if abs(r.imag) < 1e-12]
    up = [complex(r) for r in roots if r.imag > 1e-12]
    assert len(re_) == 1 and len(up) == 1, roots
    out = []
    for r in (re_[0].real, up[0]):
        for _ in range(3):
            r = r - Ef(r) / Ep(r)
        A = 1.0 / Ep(r)
        out.append({"rho": complex(r), "A": complex(A), "g": complex(1.0 / r), "c": complex(-A / r)})
    return out


SPEC_PF = {"rho1": 2.885665842, "A1": -3.762201808, "g1": 0.346540471, "c1": 1.303755193,
           "rho2": complex(1.890500411, 2.741405338), "A2": complex(1.881100904, -0.682863844),
           "g2": complex(0.170479758, -0.247211868), "c2": complex(-0.151877595, 0.581444933)}


PF = _pf()
G1, C1 = PF[0]["g"].real, PF[0]["c"].real
G2, C2 = PF[1]["g"], PF[1]["c"]
RHO1, RHO2 = PF[0]["rho"].real, PF[1]["rho"]
_DEV = max(abs(complex(v) - SPEC_PF[k]) for k, v in (("rho1", RHO1), ("A1", PF[0]["A"]), ("g1", G1), ("c1", C1),
                                                    ("rho2", RHO2), ("A2", PF[1]["A"]), ("g2", G2), ("c2", C2)))
assert _DEV <= 1e-8, ("rHEM2(E3) partial fractions differ from the spec's printed values", _DEV)


def pev(c, x):
    return sum(ci * x ** i for i, ci in enumerate(c))


class StepFail(Exception):
    pass


# ------------------------------------------------------------------------------------------------ counters
class Counters:
    KEYS = ("n_f", "n_J", "n_H", "n_L", "n_S_real", "n_S_cplx", "n_actions", "n_krylov", "n_corr", "n_resid")

    def __init__(self):
        self.d = {k: 0 for k in self.KEYS}
        self.vcyc = []                         # per shifted solve: (kind, cycles or None)

    def snap(self):
        return dict(self.d), len(self.vcyc)

    def diff(self, s0):
        d0, n0 = s0
        out = {k: self.d[k] - d0[k] for k in self.KEYS}
        out["n_S"] = out["n_S_real"] + 2 * out["n_S_cplx"]
        out["cost_C"] = out["n_f"] + out["n_J"] + 0.5 * out["n_L"] + 5 * out["n_S"]
        vc = self.vcyc[n0:]
        out["vcycles"] = [c for _, c in vc]
        cyc = [c for _, c in vc if c is not None]
        out["vcycles_total"] = int(sum(cyc)) if cyc else None
        out["vcycles_max"] = int(max(cyc)) if cyc else None
        return out


# ------------------------------------------------------------------------------------------------ the scheme
class RHEM2:
    """prob interface (all arrays in prob's backend):
         xp, dot(a, b) -> float, norm(a) -> float, admissible(u) -> bool,
         f(u, t), jvp(u, v, t) = J(u) v, hvp(u, v, w, t) = d/de J(u + e v) w, ft(u, t),
         Lmake(u) -> object with .apply(v) (L v) and .solve(gamma, v, dt) -> (w, cycles|None) for (I - gamma dt L) w = v
       counters are kept here (prob's own counters, if any, are independent: L008 cross-check in the drivers)."""

    def __init__(self, prob, nohess=False, polewise=False, theta=THETA, gmres_max=GMRES_MAX, tcyc=None,
                 nopred=False, embnd=False, gstop=False):
        self.p = prob
        # ablations (OFF by default; each is ONE change vs the spec, spec section 8 / X4N arms):
        #   nopred  u^P = u_n (no Hermite predictor; hence L at u_n)        -- spec section 8 'L at u_n'
        #   embnd   e_est = dt EW_om(0) |alpha| (bound form, no action)     -- spec section 5 'do not' (ablation only)
        #   gstop   stop when |G(u)| <= theta e_prev before a correction   -- X4N alternative stop (ablation only)
        self.nopred, self.embnd, self.gstop = bool(nopred), bool(embnd), bool(gstop)
        self.nohess, self.polewise, self.theta, self.gmres_max = bool(nohess), bool(polewise), float(theta), gmres_max
        # tcyc: None = every shifted solve converged (spec 3(1)); m = the TANGENT's shifted solves use a fixed count of
        # m stationary multigrid cycles (a fixed LINEAR operator, so the outer GMRES stays valid); residual, predictor
        # and estimate keep converged solves (they define the solution).  Spec 3(1) fallback when cycles > ~8.
        self.tcyc = None if tcyc is None else int(tcyc)
        self.cnt = Counters()
        self.L = None
        self.Lpoint = None

    # -- counted primitives
    def f(self, u, t):
        self.cnt.d["n_f"] += 1
        return self.p.f(u, t)

    def jvp(self, u, v, t):
        self.cnt.d["n_J"] += 1
        return self.p.jvp(u, v, t)

    def hvp(self, u, v, w, t):
        self.cnt.d["n_J"] += 1
        self.cnt.d["n_H"] += 1
        return self.p.hvp(u, v, w, t)

    def Lap(self, v):
        self.cnt.d["n_L"] += 1
        return self.L.apply(v)

    def setL(self, u):
        self.L = self.p.Lmake(u)
        self.Lpoint = u

    def solve(self, g, v, dt, tan=False):
        if tan and self.tcyc is not None:
            w, cyc = self.L.solve(g, v, dt, cycles=self.tcyc)
        else:
            w, cyc = self.L.solve(g, v, dt)
        cplx = isinstance(g, complex) and g.imag != 0.0
        self.cnt.d["n_S_cplx" if cplx else "n_S_real"] += 1
        self.cnt.vcyc.append(("c" if cplx else "r", cyc))
        return w

    # -- the rational action
    def einv(self, v, dt, tan=False):
        """E(X)^-1 v (3 solves)."""
        self.cnt.d["n_actions"] += 1
        xp = self.p.xp
        w1 = self.solve(G1, v, dt, tan)
        w2 = self.solve(G2, v, dt, tan)
        return C1 * w1 + 2.0 * xp.real(C2 * w2)

    def weighted(self, terms, dt, extra=None, tan=False):
        """E(X)^-1 [ sum_* s_* EW_*(X) v_* + extra ]  (terms: list of (poly, s, v); extra: a vector already formed,
        e.g. r).  Default: grouped by power of X, one Horner pass, ONE action."""
        if self.polewise:
            assert extra is None or isinstance(extra, list), "polewise: extra must be a term list"
            return self._polewise(terms + (extra or []), dt, tan)
        deg = max(len(p) for p, _, _ in terms) - 1
        V = []
        for k in range(deg + 1):
            acc = None
            for p, s, v in terms:
                if k < len(p) and p[k] != 0.0:
                    acc = (s * p[k]) * v if acc is None else acc + (s * p[k]) * v
            V.append(acc)
        acc = V[deg]
        for k in range(deg - 1, -1, -1):
            acc = dt * self.Lap(acc) if V[k] is None else V[k] + dt * self.Lap(acc)
        if extra is not None:
            acc = acc + extra
        return self.einv(acc, dt, tan)

    def horner(self, terms, dt):
        """sum_* s_* EW_*(X) v_* (no action): the vector r of spec section 4 step 3."""
        deg = max(len(p) for p, _, _ in terms) - 1
        V = []
        for k in range(deg + 1):
            acc = None
            for p, s, v in terms:
                if k < len(p) and p[k] != 0.0:
                    acc = (s * p[k]) * v if acc is None else acc + (s * p[k]) * v
            V.append(acc)
        acc = V[deg]
        for k in range(deg - 1, -1, -1):
            acc = dt * self.Lap(acc) if V[k] is None else V[k] + dt * self.Lap(acc)
        return acc

    def _polewise(self, terms, dt, tan=False):
        self.cnt.d["n_actions"] += 1
        xp = self.p.xp
        r1 = r2 = None
        for p, s, v in terms:
            a1 = s * C1 * pev(p, RHO1)
            a2 = s * C2 * pev(p, RHO2)
            r1 = a1 * v if r1 is None else r1 + a1 * v
            r2 = a2 * v if r2 is None else r2 + a2 * v
        w1 = self.solve(G1, r1, dt, tan)
        w2 = self.solve(G2, r2, dt, tan)
        return w1 + 2.0 * xp.real(w2)

    # -- residual / tangent (W-form)
    def resid(self, u, t1, dt, r, W1, Wd):
        """G(u) = u - E^-1 [ r + dt EW1 N(u) + dt^2 EWd Ndot(u) ];  returns (G, pieces)."""
        self.cnt.d["n_resid"] += 1
        fu = self.f(u, t1)
        Jf = self.jvp(u, fu, t1) + self.p.ft(u, t1)
        N = fu - self.Lap(u)
        Nd = Jf - self.Lap(fu)
        rhs = self._rhs_terms(r, [(W1, dt, N), (Wd, dt * dt, Nd)], dt)
        return u - rhs, {"fu": fu, "Jf": Jf, "N": N, "Nd": Nd}

    def _rhs_terms(self, r, terms, dt):
        if self.polewise:
            return self.weighted(terms, dt, extra=r)          # r is a term list in polewise mode
        return self.weighted(terms, dt, extra=r)

    def tangent(self, u, fu, t1, dt, W1, Wd):
        def A(v):
            Jv = self.jvp(u, v, t1)
            hh = Jv - self.Lap(v)
            JJv = self.jvp(u, Jv, t1)
            q = JJv - self.Lap(Jv)
            if not self.nohess:
                q = q + self.hvp(u, v, fu, t1)
            return v - self.weighted([(W1, dt, hh), (Wd, dt * dt, q)], dt, tan=True)
        return A

    # -- GMRES (unpreconditioned, no restart)
    def gmres(self, A, b, rtol):
        import numpy as np
        p = self.p
        bn = p.norm(b)
        if not (bn > 0.0) or not math.isfinite(bn):
            return 0.0 * b, {"its": 0, "rel": 0.0 if bn == 0.0 else float("nan"), "status": "zero_rhs" if bn == 0.0
                             else "nonfinite_rhs"}
        m = self.gmres_max
        V = [b / bn]
        H = np.zeros((m + 1, m))
        g = np.zeros(m + 1)
        g[0] = bn
        cs, sn = np.zeros(m), np.zeros(m)
        k_used, rel, status = 0, 1.0, "maxit"
        for k in range(m):
            self.cnt.d["n_krylov"] += 1
            w = A(V[k])
            for _ in range(2):                                # MGS + one re-orthogonalisation pass
                for i in range(k + 1):
                    hij = p.dot(V[i], w)
                    H[i, k] += hij
                    w = w - hij * V[i]
            hn = p.norm(w)
            H[k + 1, k] = hn
            for i in range(k):                                # apply previous Givens rotations
                a, bb = H[i, k], H[i + 1, k]
                H[i, k], H[i + 1, k] = cs[i] * a + sn[i] * bb, -sn[i] * a + cs[i] * bb
            a, bb = H[k, k], H[k + 1, k]
            den = math.hypot(a, bb)
            cs[k], sn[k] = (a / den, bb / den) if den > 0 else (1.0, 0.0)
            H[k, k], H[k + 1, k] = cs[k] * a + sn[k] * bb, 0.0
            g[k + 1] = -sn[k] * g[k]
            g[k] = cs[k] * g[k]
            k_used = k + 1
            rel = abs(g[k + 1]) / bn
            if not math.isfinite(rel):
                status = "nonfinite"
                break
            if rel <= rtol:
                status = "ok"
                break
            if hn == 0.0:
                status = "breakdown"
                break
            V.append(w / hn)
        y = np.linalg.solve(np.triu(H[:k_used, :k_used]), g[:k_used]) if k_used else np.zeros(0)
        x = None
        for i in range(k_used):
            x = float(y[i]) * V[i] if x is None else x + float(y[i]) * V[i]
        if status == "maxit" and rel > GMRES_STAG:
            status = "stagnation"
        return x, {"its": k_used, "rel": float(rel), "status": status}

    # -- Newton (spec sections 4 step 7 and 5)
    def newton(self, u0, t1, dt, r, W1, Wd, tight, e_prev, crate):
        p = self.p
        u = u0
        G, pc = self.resid(u, t1, dt, r, W1, Wd)
        gn = p.norm(G)
        hist = []
        dprev = None
        crate_new = crate
        for k in range(1, NEWTON_MAX + 1):
            if not math.isfinite(gn):
                raise StepFail("nonfinite residual at correction %d" % k)
            if self.gstop and not tight and gn <= self.theta * e_prev:
                return u, {"corr": hist, "stop": "gstop", "crate": crate_new, "G_final": gn}
            A = self.tangent(u, pc["fu"], t1, dt, W1, Wd)
            d, gi = self.gmres(A, -G, 1e-9)
            if gi["status"] in ("stagnation", "nonfinite", "nonfinite_rhs"):
                raise StepFail("gmres %s at correction %d (rel %.3g)" % (gi["status"], k, gi["rel"]))
            self.cnt.d["n_corr"] += 1
            dn = p.norm(d)
            lam = 1.0
            if tight and dn <= TIGHT * (1.0 + p.norm(u)):      # converged: full step, no line search needed
                u = u + d
                hist.append({"k": k, "du": dn, "rate": (dn / dprev) if dprev else 0.0, "gmres_its": gi["its"],
                             "gmres_rel": gi["rel"], "gmres_status": gi["status"], "G_before": gn, "lam": 1.0})
                if not p.admissible(u):
                    raise StepFail("inadmissible iterate at correction %d" % k)
                if k == 2:
                    crate_new = max(0.3 * crate, hist[-1]["rate"])
                return u, {"corr": hist, "stop": "tight", "crate": crate_new, "G_final": None}
            if tight:                                          # residual backtracking (tight solves only)
                for _ in range(9):
                    un_ = u + lam * d
                    if p.admissible(un_):
                        Gn, pcn = self.resid(un_, t1, dt, r, W1, Wd)
                        gnn = p.norm(Gn)
                        if math.isfinite(gnn) and gnn <= (1.0 - 1e-4 * lam) * gn:
                            break
                    lam *= 0.5
                else:
                    # no decrease along d: the residual is at its round-off floor.  Keep u (not updated) if that
                    # floor is small; a genuinely unconverged solve fails.
                    if gn <= 1e-6 * (1.0 + p.norm(u)):
                        hist.append({"k": k, "du": dn, "rate": None, "gmres_its": gi["its"], "gmres_rel": gi["rel"],
                                     "gmres_status": gi["status"], "G_before": gn, "lam": 0.0, "floor": True})
                        return u, {"corr": hist, "stop": "tight_floor", "crate": crate_new, "G_final": gn}
                    raise StepFail("backtracking failed at correction %d (|G| %.3g)" % (k, gn))
                u, G, pc, gn = un_, Gn, pcn, gnn
            else:
                u = u + d
                if not p.admissible(u):
                    raise StepFail("inadmissible iterate at correction %d" % k)
            step = lam * dn
            if k == 1:
                rate = min(1.0, crate)
            else:
                rate = step / dprev if dprev > 0 else 0.0
            if k == 2:
                crate_new = max(0.3 * crate, rate)
            hist.append({"k": k, "du": step, "rate": rate, "gmres_its": gi["its"], "gmres_rel": gi["rel"],
                         "gmres_status": gi["status"], "G_before": gn if not tight else None, "lam": lam})
            dprev = step
            if tight:
                if step <= TIGHT * (1.0 + p.norm(u)):
                    return u, {"corr": hist, "stop": "tight", "crate": crate_new, "G_final": gn}
            else:
                if rate * step <= self.theta * e_prev:
                    return u, {"corr": hist, "stop": "theta", "crate": crate_new}
                G, pc = self.resid(u, t1, dt, r, W1, Wd)
                gn = p.norm(G)
        raise StepFail("no convergence in %d corrections" % NEWTON_MAX)

    # -- one two-step step (spec section 4)
    def step(self, S, dt, tight=False):
        """S: {u, um, f, fm, Jf (= Jf + f_t at u), t, e_prev, crate}.  Returns (new S, record)."""
        p, xp = self.p, self.p.xp
        s0 = self.cnt.snap()
        t0w = time.perf_counter()
        un, um, fn, fm, Jfn, t = S["u"], S["um"], S["f"], S["fm"], S["Jf"], S["t"]
        t1 = t + dt
        # 1-3 at L(u_n)
        self.setL(un)
        Nn, Nm, Ndn = fn - self.Lap(un), fm - self.Lap(um), Jfn - self.Lap(fn)
        rterms = [(C["P"], 1.0, un), (C["EW0"], dt, Nn), (C["EWm"], dt, Nm)]
        # 4 predictor (1 action)
        NP = Nm + 2.0 * dt * Ndn
        hNP = 2.0 * Nm - 2.0 * Nn + 3.0 * dt * Ndn
        uP = self.weighted(rterms + [(C["EW1"], dt, NP), (C["EWd"], dt, hNP)], dt)
        guard = "hermite"
        lim = 3.0 * p.norm(un - um) + 0.5 * p.norm(un)
        if self.nopred:
            uP, guard = un, "nopred_u_n"
        elif not p.admissible(uP) or not (p.norm(uP - un) <= lim):
            ul = 2.0 * un - um
            if p.admissible(ul):
                uP, guard = ul, "linear"
            else:
                uP, guard = un, "u_n"
        # 5 re-form at L(u^P)
        self.setL(uP)
        Nn, Nm, Ndn = fn - self.Lap(un), fm - self.Lap(um), Jfn - self.Lap(fn)
        rterms = [(C["P"], 1.0, un), (C["EW0"], dt, Nn), (C["EWm"], dt, Nm)]
        r = rterms if self.polewise else self.horner(rterms, dt)
        # 6-7 Newton
        u1, ninfo = self.newton(uP, t1, dt, r, C["EW1"], C["EWd"], tight, S.get("e_prev"), S.get("crate", 1.0))
        # 8 estimate + cache
        f1 = self.f(u1, t1)
        Jf1 = self.jvp(u1, f1, t1) + p.ft(u1, t1)
        N1, Nd1 = f1 - self.Lap(u1), Jf1 - self.Lap(f1)
        alpha = dt * Ndn + 0.25 * Nm + Nn - 1.25 * N1 + 0.5 * dt * Nd1
        if self.embnd:
            e_est = dt * C["EWom"][0] * p.norm(alpha)
        else:
            ev = self.weighted([(C["EWom"], 1.0, alpha)], dt)
            e_est = dt * p.norm(ev)
        crate = ninfo["crate"] if not tight or not ninfo["corr"] else (ninfo["corr"][1]["du"] / ninfo["corr"][0]["du"]
                                                   if len(ninfo["corr"]) >= 2 and ninfo["corr"][0]["du"] > 0 else 1.0)
        rec = {"t": t1, "dt": dt, "guard": guard, "tight": tight, "e_est": e_est, "newton": ninfo,
               "n_corr_step": len(ninfo["corr"]), "krylov_per_corr": [c["gmres_its"] for c in ninfo["corr"]],
               "wall_s": time.perf_counter() - t0w}
        rec.update(self.cnt.diff(s0))
        S2 = {"u": u1, "um": un, "f": f1, "fm": fn, "Jf": Jf1, "t": t1, "e_prev": e_est, "crate": crate}
        return S2, rec

    # -- one-step start (spec section 7)
    def start(self, u0, t0, dt):
        p = self.p
        s0 = self.cnt.snap()
        t0w = time.perf_counter()
        t1 = t0 + dt
        f0 = self.f(u0, t0)
        Jf0 = self.jvp(u0, f0, t0) + p.ft(u0, t0)
        self.setL(u0)
        N0, Nd0 = f0 - self.Lap(u0), Jf0 - self.Lap(f0)
        uP = self.weighted([(C["S_P"], 1.0, u0), (C["S_W0"], dt, N0), (C["S_Wd0"], dt * dt, Nd0),
                            (C["S_W1"], dt, N0 + dt * Nd0), (C["S_Wd1"], dt * dt, Nd0)], dt)
        guard = "family_predictor"
        if not p.admissible(uP):
            uP, guard = u0, "u0"
        self.setL(uP)
        N0, Nd0 = f0 - self.Lap(u0), Jf0 - self.Lap(f0)
        rterms = [(C["S_P"], 1.0, u0), (C["S_W0"], dt, N0), (C["S_Wd0"], dt * dt, Nd0)]
        r = rterms if self.polewise else self.horner(rterms, dt)
        u1, ninfo = self.newton(uP, t1, dt, r, C["S_W1"], C["S_Wd1"], True, None, 1.0)
        f1 = self.f(u1, t1)
        Jf1 = self.jvp(u1, f1, t1) + p.ft(u1, t1)
        rec = {"t": t1, "dt": dt, "guard": guard, "tight": True, "start": "one-step", "e_est": None, "newton": ninfo,
               "n_corr_step": len(ninfo["corr"]), "krylov_per_corr": [c["gmres_its"] for c in ninfo["corr"]],
               "wall_s": time.perf_counter() - t0w}
        rec.update(self.cnt.diff(s0))
        S = {"u": u1, "um": u0, "f": f1, "fm": f0, "Jf": Jf1, "t": t1, "e_prev": None, "crate": 1.0}
        return S, rec


def march(sch, u0, t0, T, N, exact_u1=None, max_halvings=4, on_step=None):
    """Constant dt = T/N from t0 to t0 + T.  exact_u1: callable t -> u(t) for an exact-history start (spec section 9
    'from exact history'); otherwise the one-step start.  On StepFail: halve dt, restart from the last accepted state
    with the one-step start (spec section 4 step 7)."""
    p = sch.p
    recs = []
    dt = T / N
    t_end = t0 + T
    halvings = 0
    u_acc, t_acc = u0, t0
    first = True
    while True:
        S = None
        try:
            if first and exact_u1 is not None:
                u1 = exact_u1(t0 + dt)
                f0, f1 = sch.f(u0, t0), sch.f(u1, t0 + dt)
                Jf1 = sch.jvp(u1, f1, t0 + dt) + p.ft(u1, t0 + dt)
                S = {"u": u1, "um": u0, "f": f1, "fm": f0, "Jf": Jf1, "t": t0 + dt, "e_prev": None, "crate": 1.0}
                recs.append({"t": t0 + dt, "start": "exact"})
            else:
                S, rec = sch.start(u_acc, t_acc, dt)
                recs.append(rec)
            first_two = True
            while S["t"] < t_end - 0.5 * dt:
                S_new, rec = sch.step(S, dt, tight=first_two)
                S = S_new
                first_two = False
                recs.append(rec)
                if on_step is not None:
                    on_step(S, rec)
            return S, recs, {"halvings": halvings, "dt_final": dt}
        except StepFail as ex:
            recs.append({"fail": str(ex), "t_last_accepted": S["t"] if S is not None else t_acc, "dt": dt})
            if halvings >= max_halvings:
                raise
            halvings += 1
            if S is not None and S["t"] > t_acc:
                u_acc, t_acc = S["u"], S["t"]
            dt *= 0.5
            first = False
            exact_u1 = None
