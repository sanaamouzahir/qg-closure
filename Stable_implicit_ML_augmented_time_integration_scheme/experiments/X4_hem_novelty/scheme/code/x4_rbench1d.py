"""X4R laptop identity cells for rHEM2(E3) (spec inputs/RHEM2_DEPLOY_SPEC.md section 9), all through x4_rhem2.RHEM2.

  a      L = 0 heater vs an INDEPENDENT Enright k=2 implementation (dense Newton, assembled Jacobian), target 1e-14
  b      linear amplification: max|zeta| of the 4x4 real step map obtained by running RHEM2.step on u' = (zL + zN) u
         (complex scalar as a real 2-vector), compared with the companion-polynomial value (x4_rspec_checks.py) and with
         the spec's table
  c      1-D heater mirror P1a, N = 16 / 32 / 64, exact-history start (and the one-step start), vs Radau rtol 1e-12
  d      hot spot P1b, N = 16 / 32 / 64
  order  Prothero-Robinson u' = lam (u - sin t) + cos t, lam = -10, -1e4 (L = lam), dt halving
  wfef   W-form vs E-form at large |x|: one hot-spot step at dt = T/4 (|x|max ~ 2.7e3) and M = 512 (|x|max ~ 4e4); both
         systems solved by the same unpreconditioned Newton-GMRES (rtol 1e-9); distance to the dense direct solution
  pw     the same large-|x| step with INEXACT shifted solves (relative residual 1e-10, residual in the worst direction),
         Horner route (spec) vs pole-wise route (declared alternative)

Run:  python -I x4_rbench1d.py <cell> <out.json>        (numpy / scipy only; peak RAM < 1 GB)
"""
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x4_rhem2 as R  # noqa: E402

TWO_PI = 2.0 * math.pi


# ------------------------------------------------------------------------------------------------ 1-D conduction problem
class Cond1D:
    """u_t = (u^3 u_x)_x + S g(x)(1 - exp(-t/tau)), periodic, M cells, flux form kappa_{i+1/2} = (u_i^3 + u_{i+1}^3)/2."""

    xp = np

    def __init__(self, M=128, S=50.0, tau=0.05, kind="heater", Lzero=False):
        self.M, self.S, self.tau, self.kind, self.Lzero = M, S, tau, kind, Lzero
        self.dx = TWO_PI / M
        self.x = (np.arange(M) + 0.5) * self.dx
        self.g = np.exp(-((self.x - math.pi) / 0.4) ** 2)
        if kind == "hotspot":
            self.S = 0.0
        self.nsolve_direct = 0

    def u0(self):
        return np.ones(self.M) if self.kind == "heater" else 1.0 + 3.0 * self.g

    # -- operators
    def cond(self, u):
        k = 0.5 * (u ** 3 + np.roll(u, -1) ** 3)
        fl = k * (np.roll(u, -1) - u)
        return (fl - np.roll(fl, 1)) / self.dx ** 2

    def src(self, t):
        return self.S * self.g * (1.0 - math.exp(-t / self.tau))

    def f(self, u, t):
        return self.cond(u) + self.src(t)

    def ft(self, u, t):
        return self.S * self.g * math.exp(-t / self.tau) / self.tau

    def jvp(self, u, w, t=None):
        up, wp = np.roll(u, -1), np.roll(w, -1)
        k = 0.5 * (u ** 3 + up ** 3)
        dk = 1.5 * (u ** 2 * w + up ** 2 * wp)
        fl = dk * (up - u) + k * (wp - w)
        return (fl - np.roll(fl, 1)) / self.dx ** 2

    def hvp(self, u, v, w, t=None):
        """d/de J(u + e v) w by the complex step (J w is a polynomial in u with real coefficients: exact to O(e^2))."""
        e = 1e-100
        return np.imag(self.jvp(u + 1j * e * v, w)) / e

    def Jmat(self, u):
        M, dx2 = self.M, self.dx ** 2
        up, um = np.roll(u, -1), np.roll(u, 1)
        kp = 0.5 * (u ** 3 + up ** 3)          # k_{i+1/2}
        km = 0.5 * (um ** 3 + u ** 3)          # k_{i-1/2}
        d_i = (1.5 * u ** 2 * (up - u) - kp - 1.5 * u ** 2 * (u - um) - km) / dx2
        d_p = (1.5 * up ** 2 * (up - u) + kp) / dx2          # d/du_{i+1}
        d_m = (-1.5 * um ** 2 * (u - um) + km) / dx2         # d/du_{i-1}
        i = np.arange(M)
        rows = np.concatenate([i, i, i])
        cols = np.concatenate([i, (i + 1) % M, (i - 1) % M])
        return sps.csc_matrix((np.concatenate([d_i, d_p, d_m]), (rows, cols)), shape=(M, M))

    def dot(self, a, b):
        return float(np.real(np.vdot(a, b)))

    def norm(self, a):
        return float(np.sqrt(np.real(np.vdot(a, a))))

    def admissible(self, u):
        return bool(np.all(np.isfinite(u)) and np.all(u > 0.0))

    def Lmake(self, u):
        return LDirect(self, None if self.Lzero else self.Jmat(u))


class LDirect:
    """Shifted solves by sparse LU (exact; 'cycles' = None).  Optional inexact mode for the pw cell."""

    def __init__(self, prob, Lm, inexact=None):
        self.p, self.Lm, self.inexact = prob, Lm, inexact
        self.cache = {}

    def apply(self, v):
        return 0.0 * v if self.Lm is None else self.Lm @ v

    def solve(self, g, v, dt):
        if self.Lm is None:
            return (v.astype(complex) if isinstance(g, complex) else v.copy()), None
        key = (complex(g), float(dt))
        if key not in self.cache:
            A = sps.identity(self.Lm.shape[0], format="csc", dtype=complex) - complex(g) * dt * self.Lm
            self.cache[key] = (spla.splu(A.tocsc()), A)
        lu, A = self.cache[key]
        w = lu.solve(np.asarray(v, dtype=complex))
        if self.inexact is not None:                     # residual of relative size eps in the worst direction
            w = w + self.inexact(A, lu, v)
        return (w if isinstance(g, complex) else np.real(w)), None


class LMG1D(LDirect):
    """1-D geometric multigrid for (I - g dt L) w = v (complex for g2): cell-centred linear P (as x3_heatpc), R = P^T/2,
    Galerkin coarse operators, damped Jacobi omega 0.8, 2 + 2 sweeps, exact solve at 8 cells.  cycles=None: right-
    preconditioned GMRES (one V-cycle per iteration) to TRUE relative residual 1e-10, cycles = iterations; cycles=m:
    m stationary V-cycles from 0 (a fixed linear operator)."""

    OMEGA, NU, NC, TOL = 0.8, 2, 8, 1e-10

    def __init__(self, prob, Lm):
        LDirect.__init__(self, prob, Lm)
        self.h = {}

    @staticmethod
    def _P(n):
        """coarse n -> fine 2n (periodic, cell-centred)."""
        i = np.arange(n)
        rows = np.concatenate([2 * i, 2 * i, 2 * i + 1, 2 * i + 1])
        cols = np.concatenate([i, (i - 1) % n, i, (i + 1) % n])
        vals = np.concatenate([0.75 * np.ones(n), 0.25 * np.ones(n), 0.75 * np.ones(n), 0.25 * np.ones(n)])
        return sps.csr_matrix((vals, (rows, cols)), shape=(2 * n, n))

    def _hier(self, g, dt):
        key = (complex(g), float(dt))
        if key not in self.h:
            A = (sps.identity(self.Lm.shape[0], dtype=complex) - complex(g) * dt * self.Lm).tocsr()
            levs = [A]
            Ps = []
            while levs[-1].shape[0] > self.NC:
                n = levs[-1].shape[0] // 2
                P = self._P(n)
                levs.append((0.5 * P.T @ levs[-1] @ P).tocsr())
                Ps.append(P)
            self.h[key] = (levs, Ps, [l.diagonal() for l in levs], np.linalg.inv(levs[-1].toarray()))
        return self.h[key]

    def vcycle(self, H, r, l=0):
        levs, Ps, ds, Ainv = H
        if l == len(levs) - 1:
            return Ainv @ r
        A, d = levs[l], ds[l]
        x = self.OMEGA * r / d
        for _ in range(self.NU - 1):
            x = x + self.OMEGA * (r - A @ x) / d
        x = x + Ps[l] @ self.vcycle(H, 0.5 * (Ps[l].T @ (r - A @ x)), l + 1)
        for _ in range(self.NU):
            x = x + self.OMEGA * (r - A @ x) / d
        return x

    def solve(self, g, v, dt, cycles=None):
        H = self._hier(g, dt)
        A = H[0][0]
        b = np.asarray(v, dtype=complex)
        if cycles is not None:
            x = np.zeros_like(b)
            for _ in range(cycles):
                x = x + self.vcycle(H, b - A @ x)
            k = cycles
        else:
            bn = np.linalg.norm(b)
            if bn == 0.0:
                x, k = np.zeros_like(b), 0
            else:
                V, Z = [b / bn], []
                Hh = np.zeros((61, 60), dtype=complex)
                gg = np.zeros(61, dtype=complex)
                gg[0] = bn
                for k in range(60):
                    z = self.vcycle(H, V[k])
                    Z.append(z)
                    w = A @ z
                    for _ in range(2):
                        for i in range(k + 1):
                            hh = np.vdot(V[i], w)
                            Hh[i, k] += hh
                            w = w - hh * V[i]
                    Hh[k + 1, k] = np.linalg.norm(w)
                    y = np.linalg.lstsq(Hh[:k + 2, :k + 1], gg[:k + 2], rcond=None)[0]
                    x = sum(yi * zi for yi, zi in zip(y, Z))
                    if np.linalg.norm(b - A @ x) <= self.TOL * bn or Hh[k + 1, k] == 0.0:
                        break
                    V.append(w / Hh[k + 1, k])
                k = k + 1
        return (x if isinstance(g, complex) else np.real(x)), k


def reference(prob, T, t_eval):
    u0 = prob.u0()
    sol = solve_ivp(lambda t, u: prob.f(u, t), (0.0, T), u0, method="Radau", rtol=1e-12, atol=1e-14,
                    jac=lambda t, u: prob.Jmat(u), t_eval=sorted(set(t_eval)), dense_output=False)
    assert sol.success, sol.message
    return {float(t): sol.y[:, i].copy() for i, t in enumerate(sol.t)}


def run_ladder(kind, Ns, T, start="exact", nohess=False, mg=False, tcyc=None, **abl):
    prob = Cond1D(kind=kind)
    if mg:
        prob.Lmake = lambda u, _p=prob: LMG1D(_p, _p.Jmat(u))
    tev = [T] + [T / N for N in Ns]
    ref = reference(prob, T, tev)
    out = []
    for N in Ns:
        dt = T / N
        sch = R.RHEM2(prob, nohess=nohess, tcyc=tcyc, **abl)
        ex = (lambda t, _r=ref, _dt=dt: _r[min(_r, key=lambda s: abs(s - _dt))]) if start == "exact" else None
        t1 = time.perf_counter()
        S, recs, info = R.march(sch, prob.u0(), 0.0, T, N, exact_u1=ex)
        wall = time.perf_counter() - t1
        uref = ref[min(ref, key=lambda s: abs(s - T))]
        err = float(np.linalg.norm(S["u"] - uref) / np.linalg.norm(uref))
        steps = [r for r in recs if "n_S" in r]
        two = [r for r in steps if r.get("start") is None]
        regular = [r for r in two if not r["tight"]]
        sps_all = float(np.mean([r["n_S"] for r in two])) if two else None
        out.append({"N": N, "dt": dt, "error_relL2": err, "steps_counted": len(two),
                    "solves_per_step_all_twostep": sps_all,
                    "solves_per_step_regular": float(np.mean([r["n_S"] for r in regular])) if regular else None,
                    "corr_per_step_all": float(np.mean([r["n_corr_step"] for r in two])) if two else None,
                    "corr_per_step_regular": float(np.mean([r["n_corr_step"] for r in regular])) if regular else None,
                    "krylov_per_corr_regular": float(np.mean([k for r in regular for k in r["krylov_per_corr"]]))
                    if regular else None,
                    "cost_C_per_step_all": float(np.mean([r["cost_C"] for r in two])) if two else None,
                    "counters_total": {k: int(sum(r[k] for r in steps)) for k in ("n_f", "n_J", "n_H", "n_L", "n_S",
                                                                                  "n_actions", "n_krylov", "n_corr")},
                    "guards": sorted(set(r.get("guard") for r in two)), "halvings": info["halvings"],
                    "e_est_last": two[-1]["e_est"] if two else None, "wall_s": wall,
                    "vcycles_per_solve_mean": (float(np.mean([c for r in two for c in r["vcycles"] if c is not None]))
                                               if mg else None),
                    "vcycles_per_solve_max": (int(max(c for r in two for c in r["vcycles"] if c is not None))
                                              if mg else None),
                    "fails": [r for r in recs if "fail" in r]})
    return out


# ------------------------------------------------------------------------------------------------ cell a
def enright2_independent(prob, T, N, u1):
    """Enright k=2 written separately: u_{n+1} - h 29/48 f_{n+1} + h^2/8 f'_{n+1} = u_n + h(5/12 f_n - 1/48 f_{n-1}),
    f' = J f + f_t; dense Newton with the assembled Jacobian I - h 29/48 J + h^2/8 (J J + H[.] f + f_t,u = 0)."""
    h = T / N
    um, u = prob.u0(), u1
    t = h
    M = prob.M
    for _ in range(N - 1):
        rhs = u + h * (5.0 / 12.0 * prob.f(u, t) - 1.0 / 48.0 * prob.f(um, t - h))
        t1 = t + h
        y = u.copy()
        for it in range(30):
            fy = prob.f(y, t1)
            Jm = prob.Jmat(y).toarray()
            fp = Jm @ fy + prob.ft(y, t1)
            G = y - h * 29.0 / 48.0 * fy + h * h / 8.0 * fp - rhs
            Hm = np.column_stack([prob.hvp(y, np.eye(M)[j], fy) for j in range(M)])
            A = np.eye(M) - h * 29.0 / 48.0 * Jm + h * h / 8.0 * (Jm @ Jm + Hm)
            d = np.linalg.solve(A, -G)
            y = y + d
            if np.linalg.norm(d) <= 1e-15 * (1 + np.linalg.norm(y)):
                break
        um, u, t = u, y, t1
    return u


def cell_a():
    T = 0.3
    out = []
    for N in (32, 64):
        prob = Cond1D(kind="heater", Lzero=True)
        ref = reference(Cond1D(kind="heater"), T, [T / N])
        u1 = ref[min(ref, key=lambda s: abs(s - T / N))]
        old = R.TIGHT
        R.TIGHT = 1e-15
        try:
            sch = R.RHEM2(prob, gmres_max=prob.M + 8)    # L = 0: tangent ~ (h J)^2 / 8, GMRES needs up to M vectors
            # every step tight (the identity is about the formula, not the stop rule)
            S = {"u": u1, "um": prob.u0(), "f": prob.f(u1, T / N), "fm": prob.f(prob.u0(), 0.0),
                 "Jf": prob.jvp(u1, prob.f(u1, T / N)) + prob.ft(u1, T / N), "t": T / N, "e_prev": None, "crate": 1.0}
            for _ in range(N - 1):
                S, rec = sch.step(S, T / N, tight=True)
        finally:
            R.TIGHT = old
        ue = enright2_independent(prob, T, N, u1)
        d = float(np.max(np.abs(S["u"] - ue)))
        out.append({"N": N, "max_abs_diff": d, "rel_diff": d / float(np.max(np.abs(ue))), "pass_1e-14": d <= 1e-14 *
                    max(1.0, float(np.max(np.abs(ue))))})
    return {"cell": "a", "rows": out, "pass": all(r["pass_1e-14"] for r in out)}


# ------------------------------------------------------------------------------------------------ cell b
class Scalar2:
    """u' = (zL + zN) u with complex z, u in C stored as a real 2-vector; L = zL (real)."""

    xp = np

    def __init__(self, zL, zN):
        self.zL, self.z = float(np.real(zL)), complex(zL) + complex(zN)
        a, b = self.z.real, self.z.imag
        self.Z = np.array([[a, -b], [b, a]])

    def f(self, u, t):
        return self.Z @ u

    def jvp(self, u, v, t=None):
        return self.Z @ v

    def hvp(self, u, v, w, t=None):
        return 0.0 * v

    def ft(self, u, t):
        return 0.0 * u

    def dot(self, a, b):
        return float(np.dot(a, b))

    def norm(self, a):
        return float(np.linalg.norm(a))

    def admissible(self, u):
        return bool(np.all(np.isfinite(u)))

    def Lmake(self, u):
        zl = self.zL

        class Ls:
            def apply(self, v):
                return zl * v

            def solve(self, g, v, dt):
                w = np.asarray(v, dtype=complex) / (1.0 - complex(g) * dt * zl)
                return (w if isinstance(g, complex) else np.real(w)), None
        return Ls()


def cell_b():
    sys.path.insert(0, HERE)
    import x4_rspec_checks as SC
    rows = []
    for (zl, zn), want in SC.SPEC_9B:
        prob = Scalar2(zl, zn)
        amps = {}
        for pw in (False, True):
            sch = R.RHEM2(prob, polewise=pw)
            Mx = np.zeros((4, 4))
            stops = []
            for j in range(4):
                e = np.zeros(4)
                e[j] = 1.0
                un, um = e[:2], e[2:]
                S = {"u": un, "um": um, "f": prob.f(un, 0), "fm": prob.f(um, 0), "Jf": prob.jvp(un, prob.f(un, 0)),
                     "t": 0.0, "e_prev": None, "crate": 1.0}
                S2, rec = sch.step(S, 1.0, tight=True)
                stops.append(rec["newton"]["stop"])
                Mx[:, j] = np.concatenate([S2["u"], S2["um"]])
            amps[pw] = (float(np.max(np.abs(np.linalg.eigvals(Mx)))), stops)
        amp_step, stops = amps[False]
        # companion polynomial (closed form, independent algebra)
        x, s = complex(zl), complex(zn)
        a = R.pev(R.C["E"], x) - s * R.pev(R.C["EW1"], x) - s * (x + s) * R.pev(R.C["EWd"], x)
        b = -(R.pev(R.C["P"], x) + s * R.pev(R.C["EW0"], x))
        c = -s * R.pev(R.C["EWm"], x)
        amp_poly = float(max(abs(np.roots([a, b, c]))))
        rows.append({"zL": str(zl), "zN": str(zn), "max_zeta_step_code": amp_step, "max_zeta_companion": amp_poly,
                     "max_zeta_step_code_polewise": amps[True][0], "newton_stops": stops,
                     "polewise_vs_companion_rel": abs(amps[True][0] - amp_poly) / amp_poly,
                     "spec_table": want, "step_vs_companion_rel": abs(amp_step - amp_poly) / amp_poly,
                     "step_vs_spec_abs": abs(amp_step - want)})
    return {"cell": "b", "rows": rows,
            "step_code_equals_companion_1e-5": all(r["step_vs_companion_rel"] < 1e-5 for r in rows),
            "polewise_equals_companion_1e-8": all(r["polewise_vs_companion_rel"] < 1e-8 for r in rows),
            "matches_spec_table_6digits": [abs(r["step_vs_spec_abs"]) < 2e-6 for r in rows]}


# ------------------------------------------------------------------------------------------------ cells c, d
SPEC_C = {16: (2.47e-5, 48, 1.9), 32: (2.00e-6, 25.5, 1.0), 64: (1.41e-7, 24, 1.0)}
SPEC_D = {16: 1.67e-4, 32: 3.76e-5, 64: 8.25e-6}


def cell_cd(kind):
    T = 0.3 if kind == "heater" else 0.1
    Ns = (16, 32, 64)
    ex = run_ladder(kind, Ns, T, "exact")
    one = run_ladder(kind, Ns, T, "onestep")
    noh = run_ladder(kind, Ns, T, "exact", nohess=True)
    rows = []
    for r, o, nh in zip(ex, one, noh):
        N = r["N"]
        want = SPEC_C[N] if kind == "heater" else (SPEC_D[N], None, None)
        rows.append({"N": N, "err_exact_start": r["error_relL2"], "err_onestep_start": o["error_relL2"],
                     "err_nohess": nh["error_relL2"], "spec_err": want[0],
                     "err_ratio_vs_spec": r["error_relL2"] / want[0],
                     "match_2digits": abs(r["error_relL2"] / want[0] - 1.0) <= 0.01,   # spec prints 3 digits
                     "solves_per_step": r["solves_per_step_all_twostep"],
                     "solves_per_step_regular": r["solves_per_step_regular"], "spec_solves": want[1],
                     "solves_within_20pct": (abs(r["solves_per_step_all_twostep"] / want[1] - 1) <= 0.2)
                     if want[1] else None,
                     "corr_per_step": r["corr_per_step_all"], "spec_corr": want[2],
                     "krylov_per_corr_regular": r["krylov_per_corr_regular"], "cost_C_per_step": r["cost_C_per_step_all"],
                     "cost_C_nohess": nh["cost_C_per_step_all"], "guards": r["guards"], "halvings": r["halvings"],
                     "counters_total": r["counters_total"], "onestep_counters_total": o["counters_total"],
                     "fails": r["fails"] + o["fails"]})
    errs = [r["err_exact_start"] for r in rows]
    order = [math.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]
    return {"cell": "c" if kind == "heater" else "d", "kind": kind, "T": T, "rows": rows, "observed_order": order}


# ------------------------------------------------------------------------------------------------ order (Prothero-Robinson)
class PR:
    xp = np

    def __init__(self, lam):
        self.lam = float(lam)

    def f(self, u, t):
        return self.lam * (u - math.sin(t)) + math.cos(t)

    def jvp(self, u, v, t=None):
        return self.lam * v

    def hvp(self, u, v, w, t=None):
        return 0.0 * v

    def ft(self, u, t):
        return -self.lam * math.cos(t) - math.sin(t)

    dot = staticmethod(lambda a, b: float(np.dot(a, b)))
    norm = staticmethod(lambda a: float(np.linalg.norm(a)))
    admissible = staticmethod(lambda u: bool(np.all(np.isfinite(u))))

    def Lmake(self, u):
        lam = self.lam

        class Ls:
            def apply(self, v):
                return lam * v

            def solve(self, g, v, dt):
                w = np.asarray(v, dtype=complex) / (1.0 - complex(g) * dt * lam)
                return (w if isinstance(g, complex) else np.real(w)), None
        return Ls()


def cell_order():
    out = {}
    for lam in (-10.0, -1e4):
        errs = []
        for k in range(3, 9):
            N = 2 ** k
            prob = PR(lam)
            sch = R.RHEM2(prob)
            S, recs, info = R.march(sch, np.array([0.0]), 0.0, 1.0, N)
            errs.append({"N": N, "err": float(abs(S["u"][0] - math.sin(1.0)))})
        out[str(lam)] = {"rows": errs, "order": [math.log2(errs[i]["err"] / errs[i + 1]["err"])
                                                 for i in range(len(errs) - 1)]}
    return {"cell": "order", "start": "one-step (production)", **out}


# ------------------------------------------------------------------------------------------------ wfef / pw (large |x|)
def _one_step_systems(M, N):
    prob = Cond1D(kind="hotspot", M=M)
    T = 0.1
    dt = T / N
    ref = reference(prob, T, [dt, 2 * dt])
    u0 = prob.u0()
    u1 = ref[min(ref, key=lambda s: abs(s - dt))]
    return prob, dt, u0, u1


def _dense_W_solution(prob, dt, un, um, t1):
    """Direct dense Newton on the W-form with exact dense rational functions (independent of RHEM2): reference."""
    Lm = prob.Jmat(un).toarray()                   # L at u_n (fixed for this comparison: the predictor is not the topic)
    I = np.eye(prob.M)
    X = dt * Lm
    # dense W = EW/E in resolvent form  W = sum_k c_k EW(rho_k) (I - g_k X)^-1  (every resolvent has cond ~ |g x|;
    # forming E(X)^-1 directly would carry cond(E(X)) ~ |x|^3 into the reference).  Cross-checked against the direct
    # E(X)^-1 EW(X) form at small |x| (row 'ref_forms_rel' below).
    Rk = [np.linalg.inv(I - R.G1 * X), np.linalg.inv(I - R.G2 * X)]
    W = {k: np.real(R.C1 * R.pev(R.C[k], R.RHO1) * Rk[0] + 2.0 * R.C2 * R.pev(R.C[k], R.RHO2) * Rk[1])
         for k in ("P", "EW1", "EW0", "EWm", "EWd")}
    Einv = np.linalg.inv(I + sum(R.C["E"][k] * np.linalg.matrix_power(X, k) for k in range(1, 4)))
    Wd_direct = Einv @ sum(R.C["EW1"][j] * np.linalg.matrix_power(X, j) for j in range(3))
    W["_ref_forms_rel"] = float(np.linalg.norm(Wd_direct - W["EW1"]) / np.linalg.norm(W["EW1"]))
    fn, fm = prob.f(un, t1 - dt), prob.f(um, t1 - 2 * dt)
    rhs = W["P"] @ un + dt * W["EW0"] @ (fn - Lm @ un) + dt * W["EWm"] @ (fm - Lm @ um)
    y = un.copy()
    for _ in range(40):
        fy = prob.f(y, t1)
        Jm = prob.Jmat(y).toarray()
        Nd = Jm @ fy + prob.ft(y, t1) - Lm @ fy
        G = y - dt * W["EW1"] @ (fy - Lm @ y) - dt * dt * W["EWd"] @ Nd - rhs
        Hm = np.column_stack([prob.hvp(y, I[j], fy) for j in range(prob.M)])
        A = I - dt * W["EW1"] @ (Jm - Lm) - dt * dt * W["EWd"] @ ((Jm - Lm) @ Jm + Hm)
        d = np.linalg.solve(A, -G)
        y = y + d
        if np.linalg.norm(d) <= 1e-14 * np.linalg.norm(y):
            break
    xmax = float(np.max(np.abs(np.linalg.eigvals(X))))
    condE = float(np.linalg.cond(I + sum(R.C["E"][k] * np.linalg.matrix_power(X, k) for k in range(1, 4))))
    return y, Lm, xmax, condE, W["_ref_forms_rel"]


def _eform_newton(prob, dt, un, um, t1, Lm, y0):
    """E-form system (REFERENCE ONLY, spec section 1: never in production) by the same unpreconditioned Newton-GMRES
    rtol 1e-9: E(X) y - dt EW1 N(y) - dt^2 EWd Ndot(y) = P un + dt EW0 N_n + dt EWm N_{n-1}."""
    def poly(c, v):
        acc = c[-1] * v
        for ck in c[-2::-1]:
            acc = ck * v + dt * (Lm @ acc)
        return acc
    fn, fm = prob.f(un, t1 - dt), prob.f(um, t1 - 2 * dt)
    F = poly(R.C["P"], un) + dt * poly(R.C["EW0"], fn - Lm @ un) + dt * poly(R.C["EWm"], fm - Lm @ um)
    sch = R.RHEM2(prob)
    y = y0.copy()
    hist = []
    for k in range(10):
        fy = prob.f(y, t1)
        Jf = prob.jvp(y, fy) + prob.ft(y, t1)
        G = poly(R.C["E"], y) - dt * poly(R.C["EW1"], fy - Lm @ y) - dt * dt * poly(R.C["EWd"], Jf - Lm @ fy) - F

        def A(v, y=y, fy=fy):
            Jv = prob.jvp(y, v)
            return poly(R.C["E"], v) - dt * poly(R.C["EW1"], Jv - Lm @ v) - dt * dt * poly(
                R.C["EWd"], prob.jvp(y, Jv) - Lm @ Jv + prob.hvp(y, v, fy))
        d, gi = sch.gmres(A, -G, 1e-9)
        hist.append({"k": k + 1, "gmres_its": gi["its"], "gmres_rel_claimed": gi["rel"], "status": gi["status"],
                     "G_E": float(np.linalg.norm(G))})
        if d is None:
            break
        y = y + d
        if np.linalg.norm(d) <= 1e-12 * np.linalg.norm(y):
            break
    return y, hist


def _wform_newton(prob, dt, un, um, t1, Lm, y0, inexact=None, polewise=False):
    """RHEM2's own W-form residual / tangent / GMRES with L fixed = Lm (as the dense reference), tight stop."""
    sch = R.RHEM2(prob, polewise=polewise)
    sch.L = LDirect(prob, sps.csc_matrix(Lm), inexact=inexact)
    fn, fm = prob.f(un, t1 - dt), prob.f(um, t1 - 2 * dt)
    Nn, Nm = fn - Lm @ un, fm - Lm @ um
    rterms = [(R.C["P"], 1.0, un), (R.C["EW0"], dt, Nn), (R.C["EWm"], dt, Nm)]
    r = rterms if polewise else sch.horner(rterms, dt)
    old = R.TIGHT
    R.TIGHT = 1e-13
    try:
        y, info = sch.newton(y0, t1, dt, r, R.C["EW1"], R.C["EWd"], True, None, 1.0)
    finally:
        R.TIGHT = old
    return y, info


def cell_wfef():
    rows = []
    for M, N in ((128, 4), (512, 4), (512, 2)):
        prob, dt, u0, u1 = _one_step_systems(M, N)
        t1 = 2 * dt
        yd, Lm, xmax, condE, refrel = _dense_W_solution(prob, dt, u1, u0, t1)
        yw, iw = _wform_newton(prob, dt, u1, u0, t1, Lm, u1.copy())
        ye, he = _eform_newton(prob, dt, u1, u0, t1, Lm, u1.copy())
        nd = np.linalg.norm(yd)
        rows.append({"M": M, "N": N, "dt": dt, "xmax": xmax, "cond_E(X)": condE, "ref_W1_resolvent_vs_direct": refrel,
                     "W_err_vs_dense": float(np.linalg.norm(yw - yd) / nd),
                     "E_err_vs_dense": float(np.linalg.norm(ye - yd) / nd),
                     "W_newton": [{k: c[k] for k in ("k", "gmres_its", "gmres_rel", "gmres_status")} for c in iw["corr"]],
                     "E_newton": he})
    return {"cell": "wfef", "rows": rows}


def _worst_inexact(eps):
    """Perturbation of the exact solve whose residual has relative size eps of |rhs|, aligned with the eigenvector of
    the largest |x| of the shifted operator (the high mode: the Horner-amplified direction)."""
    def pert(A, lu, v):
        nv = np.linalg.norm(v)
        n = A.shape[0]
        z = np.cos(np.pi * np.arange(n))                 # highest grid mode (+-1 pattern)
        z = z / np.linalg.norm(z)
        r = eps * nv * z                                 # residual vector
        return lu.solve(r.astype(complex))               # error e = A^-1 r  (A e = r)
    return pert


def cell_pw():
    rows = []
    for M, N in ((128, 4), (512, 4), (512, 2)):
        prob, dt, u0, u1 = _one_step_systems(M, N)
        t1 = 2 * dt
        yd, Lm, xmax, condE, refrel = _dense_W_solution(prob, dt, u1, u0, t1)
        nd = np.linalg.norm(yd)
        row = {"M": M, "N": N, "xmax": xmax, "ref_W1_resolvent_vs_direct": refrel}
        for eps in (1e-10, 1e-8):
            for pw in (False, True):
                y, _ = _wform_newton(prob, dt, u1, u0, t1, Lm, u1.copy(), inexact=_worst_inexact(eps), polewise=pw)
                row["%s_eps%g" % ("polewise" if pw else "horner", eps)] = float(np.linalg.norm(y - yd) / nd)
        rows.append(row)
    return {"cell": "pw", "what": "W-form step error vs the dense direct solution when every shifted solve carries a "
                                 "relative residual eps in the highest grid mode", "rows": rows}


def cell_mg():
    out = {}
    for kind, T in (("heater", 0.3), ("hotspot", 0.1)):
        Ns = (16, 32, 64)
        base = run_ladder(kind, Ns, T, "exact")
        arms = {"mg_converged": run_ladder(kind, Ns, T, "exact", mg=True)}
        for m in (1, 2, 3, 4):
            arms["mg_tcyc%d" % m] = run_ladder(kind, Ns, T, "exact", mg=True, tcyc=m)
        rows = []
        for i, N in enumerate(Ns):
            row = {"N": N, "err_direct": base[i]["error_relL2"]}
            for a, rr in arms.items():
                r = rr[i]
                row[a] = {"err": r["error_relL2"], "err_rel_vs_direct": r["error_relL2"] / base[i]["error_relL2"] - 1.0,
                          "match_3digits": ("%.2e" % r["error_relL2"]) == ("%.2e" % base[i]["error_relL2"]),
                          "solves_per_step": r["solves_per_step_all_twostep"], "corr_per_step": r["corr_per_step_all"],
                          "krylov_per_corr_regular": r["krylov_per_corr_regular"],
                          "vcycles_per_solve_mean": r["vcycles_per_solve_mean"],
                          "vcycles_per_solve_max": r["vcycles_per_solve_max"], "halvings": r["halvings"],
                          "fails": len(r["fails"])}
            rows.append(row)
        out[kind] = rows
    return {"cell": "mg", "what": "1-D multigrid as the shifted solver (converged 1e-10) and the fixed-cycle tangent "
                                  "fallback (spec 3(1)); errors vs the direct-solve run", **out}


def cell_abl():
    out = {}
    for kind, T in (("heater", 0.3), ("hotspot", 0.1)):
        Ns = (8, 16, 32, 64)
        arms = {"spec": {}, "nohess": {"nohess": True}, "nopred": {"nopred": True}, "embnd": {"embnd": True},
                "gstop": {"gstop": True}}
        res = {}
        for a, kw in arms.items():
            try:
                rr = run_ladder(kind, Ns, T, "exact", **kw)
                res[a] = [{"N": r["N"], "err": r["error_relL2"], "solves_per_step": r["solves_per_step_all_twostep"],
                           "corr_per_step": r["corr_per_step_all"], "krylov_per_corr": r["krylov_per_corr_regular"],
                           "cost_C": r["cost_C_per_step_all"], "halvings": r["halvings"], "fails": len(r["fails"])}
                          for r in rr]
            except Exception as ex:                      # noqa: BLE001
                res[a] = {"error": "%s: %s" % (type(ex).__name__, str(ex)[:200])}
        out[kind] = res
    return {"cell": "abl", "what": "spec main line vs one-change ablations (X4N arms on the W-form step)", **out}


CELLS = {"abl": cell_abl, "mg": cell_mg, "a": cell_a, "b": cell_b, "c": lambda: cell_cd("heater"), "d": lambda: cell_cd("hotspot"),
         "order": cell_order, "wfef": cell_wfef, "pw": cell_pw}

if __name__ == "__main__":
    cell, outp = sys.argv[1], sys.argv[2]
    t0 = time.perf_counter()
    res = CELLS[cell]()
    res["wall_s"] = time.perf_counter() - t0
    res["declared"] = R.DECLARED
    with open(outp, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps(res, indent=1, default=str)[:6000])
