"""X4R2 v3 adapter: VERSIONED COPY of x4_re31_v2.py@668a5960 (imported by jobs 26097951 / 26101337: never edited).
Entry kind RHEMP3 (runner e31_run_x4r2_v3.py ONLY; kind RHEMP keeps running x4_re31_v2.py).  The step is
x4_rhem2_v3.RHEM2.  NO numerics change: with identical inputs the accepted trajectory is bit-identical to v2
(test_x4r2_v3_attempts.py).  Differences, each marked [v3]:
  1. EVERY step attempt leaves a record (round-1 verdict STOP, ROUND1_PRODUCTION_VERDICT_20261017.md section 4).  On
     StepFail the attempt's records (ex.records from x4_rhem2_v3: the failing solve 'failed_attempt', the discarded
     converged start sub-steps 'discarded_substep') get j, attempt, attempt_at_j, the target unit c, the attempt's
     solve summary, the measured cost; they are written as fail_<j>_a<attempt> step files, put into row.steps, logged,
     and indexed from the halving entry.  Accepted records get status 'accepted' and attempt numbers.
  2. row.totals / per_step_regular / final_err / max_err stay ACCEPTED-records-only (comparable with v2);
     row.totals_failed_attempts and row.totals_all_attempts add the failed attempts' cost.
  3. c-rounding fix (INCIDENT_LOG 2026-10-16): c is computed from INTEGER step counts, never round((t - t0)/h, 9).
     The unit count is an exact Fraction: M / 2^halvings per two-step step, times the exact power-of-two size ratio for
     start sub-steps.  An integral c is stored as an int, so the runner's ref_path check |c - round(c)| <= 1e-9 holds
     exactly; asserted, and asserted against the float time (|(t - t0)/h - c| <= C_DRIFT_TOL max(1, c)).  Every
     record says err_status: scored / no_reference / not_integral / no_state.  A reference that exists but was not
     scored raises.
  4. final_err_label tells 'window end reached, no reference at this unit' from 'window end not reached'.
The rest of this docstring is v2's.

X4R2: rHEM2(E3) W-form, PRODUCTION FORM (E31 ruling 35) on the E31 3-D stack.  Entry kind RHEMP, versioned runner
e31_run_x4r2.py ONLY.  VERSIONED COPY of x4_re31.py@16eb352b (round-1 adapter, imported by the running job 26018473:
never edited); differences marked [v2].  Spec: X4_hem_novelty/inputs/RHEM2_DEPLOY_SPEC_rev2110_20261015.md
(sha256 ba3dda80..., rev. 21:10) + E31 rulings 30-41.

Imported by e31_run_x4r2.py only for entries of kind RHEMP; pure python at import (jax / e6_core / x3_heatpc imported
inside run()).  The step is x4_rhem2_v2.RHEM2 (the same code the 1-D identity cells x4_rbench1d_v2.py ran); this module
supplies the 3-D problem object and the march.

Entry ids   RHEMP3|<case>|x<M>|<mode>[+opt...]   ([v3]; v2: RHEMP)
  mode      n<k>   k intervals (start + k-1 two-step steps)
            base   the case's window (e31 n_intervals, kind OURS), ext the extended window
  start     [v2] E31 ruling 30: ramp4 (one-step member at dt/16, dt/16, dt/8, dt/4, dt/2) on the hot-bump cases
            (R31.HOT_CASES), half2 (two one-step half-steps) elsewhere; start solves by damped
            full Newton; the first regular step solved tight (seeds crate_N); the restart after a halving uses the same
            rule at the halved dt
  opts      nohess       ablation: tangent without the Hessian term (spec section 8: allowed option; default ON)
            nopred       ablation: u^P = u_n (no Hermite predictor, hence L at u_n; spec section 8 'do not')
            embnd        ablation: bound-form estimate dt EW_om(0)|alpha| in the stop rule (spec section 5 'do not')
            gstop        ablation: stop |G| <= 0.1 e_prev (the lanes' |M^-1 G| rule, W-form G; ruling 31)
            newtonk      [v2] ablation: Newton-GMRES at every correction (= the round-1 loop)
            half2 / ramp4 / ramp4ts / onestep   [v2] override the start rule (ramp4ts = two-step ramp variant, onestep =
                         the withdrawn start; both record only)
            oracle       exact-history start (u1 = the E31 reference at t0 + dt)
            tcyc<m>      tangent shifted solves by m stationary V-cycles (spec 3(1) fallback); default converged
            polewise     per-pole right sides instead of Horner + one action (declared alternative; default OFF)
            allst        state at every interval end (automatic on the hot bump)
  envelope  [v2] ruling 33: an entry whose acoustic CFL at u0 (smax(u0) dt / min dx, the OURS rows' definition)
            exceeds 1.6 is NOT run (status not_run:outside_envelope_acoustic_cfl).  WENO5-Z is not offered (ruling 34).
3-D problem (declared choices, spec sections 1-3) -- unchanged from x4_re31.py:
  f         cx.ops._f (the case's full residual, heater frozen at the state time: autonomous, f_t = 0)
  J v       cx.ops._jC (exact forward-mode tangent of the full f, as E36 +xtan)
  H[v] w    nested forward mode jax.jvp(u -> jvp(f, u, w), u, v) on ops.RC.f; if that cannot be traced, the FD of the
            exact tangent (J(u + e v) w - J(u) w)/e is used and the row says so
  L         exact heat Jacobian ops._jG at the PREDICTED state (spec 3(3)); the shifted solves use the SAME operator
            (energy-row reduction in the exact_5field family: K y = (J_G[0,0,0,0, D y])_E), rows rho, m pass through
  solve     (I - g dt L) w = v: right-preconditioned GMRES (complex128 for g2) on the exact energy-row operator, one
            X3 V-cycle (x3_heatpc.jax_kernels mg_apply, production constants) of the frozen-kappa operator per
            iteration, stop at TRUE relative residual <= 1e-10 (spec 3(1): the 1/E action is the operator now, so the
            loose 1e-3 of the E-form runners is not used); V-cycles = iterations, recorded per solve.  The predictor's
            action goes through the same multigrid (L at u_n), the corrections' and the estimate's through L(u^P).
  norm      the production field-weighted norm with the scales of u0, fixed for the run (one norm everywhere, spec 5);
            GMRES inner product = the same weights
  admissible  finite, rho > 0, p > 0
Counters (spec 10 + ruling 35): per step n_f, n_J (Hessian included), n_H, n_L, n_S (complex = 2), V-cycles per solve,
corrections (functional / Newton / switches / rho), Krylov vectors, e_est, wall; per entry the unit walls of f, J v,
H[v]w, L v and one real / complex converged solve, the measured TANGENT WEIGHT t_Jv / t_f (11 timings, median), and
the cost both with the spec weights C = n_f + n_J + n_L/2 + 5 n_S and with the measured weights.
Failure (spec section 4 step 7): halve dt, restart from the last accepted state with the same start rule (at most 3
halvings; the row status says 'ok_halved' and lists them).
"""
import math
import os
import sys
import time
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.append(HERE)                                # appended: never shadows the runner's modules
import x4_rhem2_v3 as R  # noqa: E402

KIND = "RHEMP3"                                          # [v3]
C_DRIFT_TOL = 1e-6                                       # [v3] |(t - t0)/h - c| / max(1, c): float drift ~1e-13 here
ACFL_MAX = 1.6                                           # [v2] ruling 33
N_UNIT = 11                                              # [v2] timings per unit wall (median)
SOLVE_TOL = 1e-10
SOLVE_MAXIT = 80
MAX_HALVINGS = 3
_K = {}


def parse_opts(opts):
    cfg = {"nohess": False, "tcyc": None, "polewise": False, "start": None, "oracle": False, "allst": False,
           "nopred": False, "embnd": False, "gstop": False, "newtonk": False}
    for o in opts:
        if o == "nohess":
            cfg["nohess"] = True
        elif o.startswith("tcyc") and o[4:].isdigit():
            cfg["tcyc"] = int(o[4:])
        elif o == "polewise":
            cfg["polewise"] = True
        elif o == "oracle":
            cfg["oracle"] = True
        elif o in ("half2", "ramp4", "ramp4ts", "onestep"):
            assert cfg["start"] is None, "RHEMP: one start option at most"
            cfg["start"] = o
        elif o in ("nopred", "embnd", "gstop", "newtonk"):
            cfg[o] = True
        elif o == "allst":
            cfg["allst"] = True
        else:
            raise AssertionError("RHEMP: unknown option %r (allowed: nohess, nopred, embnd, gstop, newtonk, half2, ramp4, "
                                 "ramp4ts, onestep, oracle, tcyc<m>, polewise, allst)" % o)
    assert not (cfg["oracle"] and cfg["start"]), "RHEMP: oracle and a start option are exclusive"
    return cfg


def start_rule(R31, case, cfg):
    """E31 ruling 30: ramp K = 4 on the hot-bump (transient) cases, two half-steps elsewhere."""
    if cfg["start"]:
        return cfg["start"]
    return "ramp4" if case in R31.HOT_CASES else "half2"


def n_intervals(R31, case, M, mode):
    if mode.startswith("n") and mode[1:].isdigit():
        return max(2, int(mode[1:]))
    assert mode in ("base", "ext"), ("RHEM mode", mode)
    return R31.n_intervals(case, M, "OURS", mode)


# ------------------------------------------------------------------------------------------------ the 3-D problem
class Prob3D:
    def __init__(self, R31, cx, w):
        import jax
        import jax.numpy as jnp
        self.jax, self.jnp, self.xp = jax, jnp, jnp
        self.cx, self.ops = cx, cx.ops
        self.w = w
        fpure = cx.ops.RC.f
        self._f = cx.ops._f
        self._jC = cx.ops._jC
        self._jG = cx.ops._jG
        self._dot = jax.jit(lambda a, b, ww: jnp.sum((ww * ww) * jnp.real(a) * jnp.real(b)))
        g = float(cx.gas[0])

        def adm(u):
            rho = u[0]
            ke = 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho
            p = (g - 1.0) * (u[4] - ke)
            return jnp.all(jnp.isfinite(u)) & jnp.all(rho > 0.0) & jnp.all(p > 0.0)
        self._adm = jax.jit(adm)
        self.hess_mode = "nested_jvp"
        try:
            hv = jax.jit(lambda u, v, ww: jax.jvp(lambda uu: jax.jvp(fpure, (uu,), (ww,))[1], (u,), (v,))[1])
            u0 = cx.S.u
            z = hv(u0, 1e-3 * u0, cx.ops._f(u0))
            jax.block_until_ready(z)
            assert bool(jnp.all(jnp.isfinite(z)))
            self._hv = hv
            self.hess_err = None
        except Exception as ex:                          # noqa: BLE001  recorded; FD of the exact tangent instead
            self.hess_mode = "fd_of_exact_tangent"
            self.hess_err = "%s: %s" % (type(ex).__name__, str(ex)[:300])
            self._hv = None
        self.solves = []                                 # per shifted solve records (since the last take())
        self.n_heat_jvp_in_solves = 0

    # interface of x4_rhem2.RHEM2
    def f(self, u, t):
        return self._f(u)

    def jvp(self, u, v, t=None):
        return self._jC(u, v)

    def hvp(self, u, v, w, t=None):
        if self._hv is not None:
            return self._hv(u, v, w)
        nv = self.norm(v)
        if nv == 0.0:
            return 0.0 * v
        e = 1e-7 * (1.0 + self.norm(u)) / nv
        return (self._jC(u + e * v, w) - self._jC(u, w)) / e

    def ft(self, u, t):
        return 0.0

    def dot(self, a, b):
        return float(self._dot(a, b, self.w))

    def norm(self, a):
        return math.sqrt(max(self.dot(a, a), 0.0))

    def admissible(self, u):
        return bool(self._adm(u))

    def Lmake(self, u):
        return L3D(self, u)

    def take(self):
        s, self.solves = self.solves, []
        return s


class L3D:
    """Exact heat Jacobian at the point uP: apply = ops._jG(uP, .); shifted solves by MG-preconditioned GMRES on the
    same operator (energy-row reduction, exact_5field)."""

    def __init__(self, prob, uP):
        import numpy as np
        import e6_core as C
        x3d = os.path.abspath(os.path.join(HERE, "..", "..", "..", "X3_numerics_lane", "code", "item1_heatpc"))
        if x3d not in sys.path:
            sys.path.append(x3d)
        import x3_heatpc as X3
        self.p, self.uP, self.np, self.C = prob, uP, np, C
        ops = prob.ops
        ops.un = uP                                      # EnergyRow('exact').coupling uses ops.L -> J_G at ops.un
        ops.force_exact_5field = True                    # K = (J_G[0,0,0,0,D y])_E: the SAME operator as apply()
        self.er = C.EnergyRow(ops, uP, "exact")
        assert self.er.mode == "exact_5field", self.er.mode
        key = "x4r_" + self.er.mode
        if key not in _K:
            _K[key] = C.Kernels(self.er)
        self.kern = _K[key]
        self.kern.er = self.er
        self.erp = C.EnergyRow(ops, uP, "picard")
        self.x3k = X3.jax_kernels(self.erp._K, ops.sc.dx)
        self.dS = {}

    def apply(self, v):
        return self.p._jG(self.uP, v)

    def _setup(self, g, dt):
        jnp = self.p.jnp
        key = (complex(g), float(dt))
        if key not in self.dS:
            cn = self.np.asarray([1.0, -g], dtype=complex if isinstance(g, complex) else float)
            self.dS[key] = (jnp.asarray(cn), jnp.asarray(self.C.jacobi_diag(self.erp, cn, float(dt))))
        return self.dS[key]

    def solve(self, g, v, dt, cycles=None):
        jnp, jax = self.p.jnp, self.p.jax
        t1 = time.perf_counter()
        cplx = isinstance(g, complex)
        c, dS = self._setup(g, dt)
        er, kern = self.er, self.kern
        if jnp.iscomplexobj(v):                          # polewise right sides are complex: couple Re and Im apart
            c0 = er.coupling(jnp.real(v)) + 1j * er.coupling(jnp.imag(v))
            cplx_in = True
        else:
            c0 = er.coupling(v)                          # L [v_rho, v_m, 0]_E (real)
            cplx_in = False
        if cplx or cplx_in:
            c0 = c0.astype(jnp.complex128)
        if cplx_in and not cplx:                         # real shift, complex data: c real, B / M act on Re and Im
            c = c.astype(jnp.complex128)
        cz = cplx or cplx_in
        rhs = (v[4].astype(jnp.complex128) if cz else v[4]) - kern.q(er.params, c, float(dt), c0)
        B = lambda w: kern.B(er.params, c, float(dt), w)                                     # noqa: E731
        M = lambda r: self.erp.D * self.x3k["mg_apply"](self.erp.params, c, float(dt), dS, r)  # noqa: E731
        nB = 0
        if cycles is not None:
            w = jnp.zeros_like(rhs)
            for _ in range(cycles):
                w = w + M(rhs - B(w))
                nB += 1
            its, rel = cycles, None
        else:
            w, its, rel, nB = _gmres_right(jnp, B, M, rhs, SOLVE_TOL, SOLVE_MAXIT)
        y = (v.astype(jnp.complex128) if cz else v).at[4].set(w)
        jax.block_until_ready(y)
        self.p.n_heat_jvp_in_solves += nB * (2 if cplx else 1) + 1
        self.p.solves.append({"g": "c" if cplx else "r", "vcycles": int(its), "rel_true": rel, "nB": nB,
                              "fixed": cycles is not None, "wall_s": time.perf_counter() - t1})
        return y, int(its)


def _gmres_right(jnp, A, M, b, tol, maxit):
    """Right-preconditioned GMRES (Euclidean, complex-safe), no restart until maxit; stop on the TRUE residual."""
    import numpy as np
    bn = float(jnp.sqrt(jnp.real(jnp.vdot(b, b))))
    if bn == 0.0:
        return jnp.zeros_like(b), 0, 0.0, 0
    x = jnp.zeros_like(b)
    its, nA = 0, 0
    rel = 1.0
    while its < maxit:
        r = b - A(x) if its else b
        nA += 1 if its else 0
        rn = float(jnp.sqrt(jnp.real(jnp.vdot(r, r))))
        rel = rn / bn
        if rel <= tol:
            break
        V, Z = [r / rn], []
        m = maxit - its
        H = np.zeros((m + 1, m), dtype=complex)
        g = np.zeros(m + 1, dtype=complex)
        g[0] = rn
        y = None
        for k in range(m):
            z = M(V[k])
            Z.append(z)
            wv = A(z)
            nA += 1
            for _ in range(2):
                for i in range(k + 1):
                    hik = complex(jnp.vdot(V[i], wv))
                    H[i, k] += hik
                    wv = wv - hik * V[i]
            H[k + 1, k] = float(jnp.sqrt(jnp.real(jnp.vdot(wv, wv))))
            its += 1
            y = np.linalg.lstsq(H[:k + 2, :k + 1], g[:k + 2], rcond=None)[0]
            est = float(np.linalg.norm(g[:k + 2] - H[:k + 2, :k + 1] @ y)) / bn
            if est <= 0.5 * tol or H[k + 1, k] == 0.0:
                break
            V.append(wv / H[k + 1, k])
        dx = Z[0] * complex(y[0])
        for yi, zi in zip(y[1:], Z[1:]):
            dx = dx + complex(yi) * zi
        x = x + (dx if jnp.iscomplexobj(b) else jnp.real(dx))
    r = b - A(x)
    nA += 1
    rel = float(jnp.sqrt(jnp.real(jnp.vdot(r, r)))) / bn
    return x, its, rel, nA


# ------------------------------------------------------------------------------------------------ march
def _summ_solves(ss):
    out = {}
    for kind in ("r", "c"):
        a = [s for s in ss if s["g"] == kind and not s["fixed"]]
        f = [s for s in ss if s["g"] == kind and s["fixed"]]
        out[kind] = {"n": len(a), "vcycles_mean": (sum(s["vcycles"] for s in a) / len(a)) if a else None,
                     "vcycles_max": max((s["vcycles"] for s in a), default=None),
                     "rel_true_max": max((s["rel_true"] for s in a if s["rel_true"] is not None), default=None),
                     "wall_mean_s": (sum(s["wall_s"] for s in a) / len(a)) if a else None,
                     "n_fixed": len(f), "fixed_cycles": f[0]["vcycles"] if f else None,
                     "fixed_wall_mean_s": (sum(s["wall_s"] for s in f) / len(f)) if f else None}
    return out


def _unit_costs(prob, u0, dt):
    """[v2] Plain measured walls (device-synced, after a warm call, median of N_UNIT per round, median of 3 interleaved
    rounds): one f, one exact tangent, one Hessian product, one L application, one real and one complex converged
    shifted solve at u0 -> the MEASURED weights in f-equivalents: tangent weight t_Jv / t_f (ruling 35), t_Hv / t_f,
    t_L / t_f, solve f-equivalents (spec 10)."""
    jax = prob.jax

    def tm(fn, n=N_UNIT):
        jax.block_until_ready(fn())
        ts = []
        for _ in range(n):
            t1 = time.perf_counter()
            jax.block_until_ready(fn())
            ts.append(time.perf_counter() - t1)
        ts.sort()
        return ts[len(ts) // 2]
    f0 = prob.f(u0, 0.0)
    jax.block_until_ready(f0)
    L = prob.Lmake(u0)
    tf, tj, th, tl = [], [], [], []
    for _ in range(3):                                   # interleaved rounds: a drift hits every primitive alike
        tf.append(tm(lambda: prob.f(u0, 0.0)))
        tj.append(tm(lambda: prob.jvp(u0, f0)))
        th.append(tm(lambda: prob.hvp(u0, f0, f0)))
        tl.append(tm(lambda: L.apply(f0)))
    med = lambda xs: sorted(xs)[len(xs) // 2]                   # noqa: E731
    tf, tj, th, tl = med(tf), med(tj), med(th), med(tl)
    out = {"t_f_s": tf, "t_jvp_s": tj, "t_hvp_s": th, "t_L_s": tl, "n_timings": N_UNIT * 3,
           "tangent_weight_f": tj / tf, "hessian_weight_f": th / tf, "L_weight_f": tl / tf}
    for nm, g in (("real", R.G1), ("complex", R.G2)):
        prob.solves = []
        L.solve(g, f0, dt)                               # first call: compile
        ws = []
        for _ in range(3):
            L.solve(g, f0, dt)
            ws.append(prob.solves[-1])
        s = sorted(ws, key=lambda x: x["wall_s"])[1]
        out["solve_%s" % nm] = {"wall_s": s["wall_s"], "vcycles": s["vcycles"], "rel_true": s["rel_true"],
                                "f_equivalents": s["wall_s"] / tf}
    prob.solves = []
    return out


def _cost_measured(c, uc):
    """[v2] C with the measured weights: n_f + w_J (n_J - n_H) + w_H n_H + w_L n_L + w_r n_S_real + w_c n_S_cplx (a
    complex solve counted ONCE, at its own measured weight)."""
    try:
        return (c["n_f"] + uc["tangent_weight_f"] * (c["n_J"] - c["n_H"]) + uc["hessian_weight_f"] * c["n_H"]
                + uc["L_weight_f"] * c["n_L"] + uc["solve_real"]["f_equivalents"] * c["n_S_real"]
                + uc["solve_complex"]["f_equivalents"] * c["n_S_cplx"])
    except (KeyError, TypeError):
        return None


def run(R31, cx, case, M, mode, cfg, eid):
    import jax.numpy as jnp
    Z = R31.Z
    h, u0, t0 = cx.S.h_rk3, cx.S.u, cx.S.t
    assert u0.dtype == jnp.float64
    nint = n_intervals(R31, case, M, mode)
    dt = M * h
    rule = start_rule(R31, case, cfg)
    smax = R31.make_smax(cx)
    dxm = min(float(x) for x in cx.ops.sc.dx)
    acfl0 = float(smax(u0)) * dt / dxm
    row = {"scheme": "rHEM2(E3) W-form, production form (x4_rhem2_v3.py = x4_rhem2_v2.py numerics + attempt records)",
           "spec": "X4_hem_novelty/inputs/RHEM2_DEPLOY_SPEC_rev2110_20261015.md sha256 "
                   "ba3dda800f60bdb996fed6dee7a3bdea5532c49c02bb5b06990da8e88f2a5bd1 + E31 rulings 30-41",
           "production_form": {"form": "W", "shared_action": True, "L_at": "u_n (ablation)" if cfg["nopred"] else
                               "predictor",
                               "corrections": "Newton-GMRES at every correction (ablation)" if cfg["newtonk"] else
                               "functional while rho <= 0.5, Newton-GMRES fallback",
                               "stop": "gstop |G| <= 0.1 e_prev (ablation)" if cfg["gstop"] else
                               "contraction rate vs the sharp embedded estimate, theta 0.1",
                               "estimate": "bound form (ablation)" if cfg["embnd"] else "sharp, one action per step",
                               "start": "oracle" if cfg["oracle"] else rule, "start_solves": "damped full Newton",
                               "inner_solve_tol_true": SOLVE_TOL, "predictor_multigrid": True},
           "cfg": cfg, "M": M, "dt": dt, "n_intervals": nint, "window_units": nint * M, "t_end": t0 + nint * dt,
           "acoustic_cfl_u0": acfl0, "acoustic_cfl_max_envelope": ACFL_MAX, "declared": R.DECLARED,
           "poles": {"g1": R.G1, "c1": R.C1, "g2": [R.G2.real, R.G2.imag], "c2": [R.C2.real, R.C2.imag]},
           "solve": {"tol_true": SOLVE_TOL, "maxit": SOLVE_MAXIT, "family": "exact_5field",
                     "precond": "one X3 V-cycle of the frozen-kappa operator per GMRES iteration"}}
    if acfl0 > ACFL_MAX:                                 # ruling 33: outside the envelope, not run
        row["status"] = "not_run:outside_envelope_acoustic_cfl"
        return row
    w = Z.S6.Norm(u0).w
    prob = Prob3D(R31, cx, w)
    row.update(hess_mode=prob.hess_mode, hess_trace_error=prob.hess_err)
    sch = R.RHEM2(prob, nohess=cfg["nohess"], polewise=cfg["polewise"], tcyc=cfg["tcyc"], nopred=cfg["nopred"],
                  embnd=cfg["embnd"], gstop=cfg["gstop"], newtonk=cfg["newtonk"])
    try:
        row["unit_costs"] = _unit_costs(prob, u0, dt)
    except Exception as ex:                              # noqa: BLE001  fail-soft: costs are a record, not the cell
        row["unit_costs"] = {"unavailable": "%s: %s" % (type(ex).__name__, str(ex)[:300])}
    uc = row["unit_costs"]
    row["tangent_weight_f"] = uc.get("tangent_weight_f")
    save_all = cfg["allst"] or case in R31.HOT_CASES
    steps = []
    status = "ok"
    halvings = []
    last = {"t": t0, "u": u0, "j": 0, "what": "u0", "cu": Fraction(0)}          # [v3] cu: exact unit count
    j = 0
    S = None
    first_two = True
    t_end = t0 + nint * M * h
    tries_at_j = {}                                                              # [v3] attempts per step index

    def _units_dt():
        """[v3] the current two-step step in units of h, EXACT: M / 2^halvings."""
        return Fraction(M) / (2 ** len(halvings))

    def _units_of(sz):
        """[v3] a (sub-)step of size sz in units of h, EXACT: sz / dt is a power of two (dt / 2^q, float-exact)."""
        ratio = Fraction(sz) / Fraction(dt)
        assert ratio > 0 and ratio.numerator == 1 and (ratio.denominator & (ratio.denominator - 1)) == 0, (
            "start sub-step is not dt / 2^q", sz, dt)
        return _units_dt() * ratio

    def _fin(rec, t_, u_, cu):
        rec["solves_summary"] = _summ_solves(prob.take())
        c = c_value(cu)
        drift = (t_ - t0) / h - float(cu)                # [v3] the float time must agree with the integer count
        assert abs(drift) <= C_DRIFT_TOL * max(1.0, abs(float(cu))), ("c drift", str(cu), (t_ - t0) / h)
        assert not isinstance(c, int) or abs(c - round(c)) <= 1e-9          # the runner's ref_path test, exactly
        rec["c"] = c
        rec["c_exact"] = str(cu)
        rec["c_float_drift"] = drift
        if u_ is None:
            rec["err"], rec["err_status"] = None, "no_state"
        elif not isinstance(c, int):
            rec["err"], rec["err_status"] = None, "not_integral"
        else:
            rec["err"] = R31.err_at(case, c, u_)
            if rec["err"] is not None:
                rec["err_status"] = "scored"
            else:
                rp = getattr(R31, "ref_path", None)
                assert rp is None or rp(case, c) is None, ("reference exists but was not scored", case, c)
                rec["err_status"] = "no_reference"
        rec["cost_C_measured"] = _cost_measured(rec, uc) if "n_f" in rec else None

    def _attempt(jj):
        tries_at_j[jj] = tries_at_j.get(jj, 0) + 1
        return {"attempt": len(halvings) + 1, "attempt_at_j": tries_at_j[jj]}

    while True:
        try:
            if S is None:                                # (re)start
                if cfg["oracle"] and not halvings:
                    u1 = R31.load_ref(case, M, u0.shape)
                    if u1 is None:
                        row.update(status="not_run:oracle_state_missing")
                        return row
                    f0, f1 = sch.f(u0, t0), sch.f(u1, t0 + dt)
                    S = {"u": u1, "um": u0, "f": f1, "fm": f0, "Jf": sch.jvp(u1, f1, t0 + dt), "t": t0 + dt,
                         "e_prev": None, "crate": 1.0, "crate_p": 1.0}
                    srecs = [{"start": "oracle (E31 reference at t0 + dt)", "t": t0 + dt, "status": "accepted"}]
                else:
                    S, srecs = sch.start_rule(rule, last["u"], last["t"], dt)
                    for r_ in srecs:
                        r_["start"] = r_.get("start_rule")
                prob.take()                              # the start's solves are summarised in its records' counters
                cu = last["cu"]
                for k_, r_ in enumerate(srecs):
                    j += 1
                    r_["j"] = j
                    r_.update(_attempt(j))
                    cu = cu + (_units_of(r_["dt"]) if "dt" in r_ else _units_dt())
                    final = k_ == len(srecs) - 1         # only the last start state is in hand (t0 + dt)
                    _fin(r_, r_["t"], S["u"] if final else None, cu)
                    R31.write_step(eid, "step_%05d" % j, _jsonable(r_))
                    steps.append(_slim(r_))
                assert cu == last["cu"] + _units_dt(), ("start does not end one step on", str(cu), str(last["cu"]))
                first_two = True
                last = {"t": S["t"], "u": S["u"], "j": j, "what": "start (%s)" % (srecs[-1].get("start"),), "cu": cu}
            while S["t"] < t_end - 0.5 * dt:
                j += 1
                un_prev = S["u"]
                S, rec = sch.step(S, dt, tight=first_two)
                first_two = False
                rec["j"] = j
                rec.update(_attempt(j))
                cu = last["cu"] + _units_dt()
                _fin(rec, S["t"], S["u"], cu)
                rec["cfl_ac_un"] = float(smax(un_prev)) * dt / dxm
                end = S["t"] >= t_end - 0.5 * dt
                if save_all or end:
                    rec["state_saved"] = R31.save_state(eid, rec["c"], S["u"])
                R31.write_step(eid, "step_%05d" % j, _jsonable(rec))
                steps.append(_slim(rec))
                R31.log("%s j=%d c=%s corr=%d modes=%s rho=%s krylov=%s nS=%d vcyc(r/c)=%s/%s e_est=%.3g err=%s "
                        "wall=%.2fs" % (eid, j, rec["c"], rec["n_corr_step"], rec["modes"],
                                        ["%.2g" % x if x is not None else None for x in rec["rho"]],
                                        rec["krylov_per_corr"], rec["n_S"], rec["solves_summary"]["r"]["vcycles_mean"],
                                        rec["solves_summary"]["c"]["vcycles_mean"], rec["e_est"], rec["err"],
                                        rec["wall_s"]))
                last = {"t": S["t"], "u": S["u"], "j": j, "what": "accepted step", "cu": cu}
            break
        except R.StepFail as ex:
            # [v3] the failed attempt is RECORDED (v2: prob.take() discarded it and no record was built)
            ss = prob.take()
            frecs = list(ex.records)
            assert frecs and frecs[-1].get("status") == "failed_attempt", ("StepFail without its attempt record", ex)
            cu = last["cu"]
            tags = []
            for k_, r_ in enumerate(frecs):
                jj = last["j"] + 1 + k_
                r_["j"] = jj
                r_.update(_attempt(jj))
                if r_.get("start_rule"):
                    r_["start"] = r_["start_rule"]       # as on accepted start records
                cu = cu + _units_of(r_["dt"])            # every attempt record carries its own size
                if k_ == len(frecs) - 1:
                    r_["solves_summary_scope"] = "every shifted solve of the failed attempt"
                    prob.solves = ss                     # _fin summarises them on the failing record
                else:
                    r_["solves_summary_scope"] = "none (summarised on the failing record)"
                _fin(r_, r_["t"], None, cu)
                tag = "fail_%05d_a%02d" % (jj, r_["attempt"])
                R31.write_step(eid, tag, _jsonable(r_))
                steps.append(_slim(r_))
                tags.append(tag)
            fr = frecs[-1]
            R31.log("%s FAILED ATTEMPT j=%d attempt=%d dt=%.6g c=%s loop=%s predictor=%s modes=%s rho=%s G=%s "
                    "krylov=%s gmres_rel=%s backtrack=%s n_switch=%s n_f=%s wall=%.2fs reason=%s" % (
                        eid, fr["j"], fr["attempt"], fr["dt"], fr["c"], fr.get("loop"), fr.get("predictor"),
                        fr.get("modes"), fr.get("rho"),
                        ["%.3g" % x if isinstance(x, float) else x for x in (fr.get("G_per_corr") or [])],
                        fr.get("krylov_per_corr"), fr.get("gmres_rel_per_corr"), fr.get("backtrack_per_corr"),
                        fr.get("n_switch"), fr.get("n_f"), fr.get("wall_s") or 0.0, fr.get("fail")))
            halvings.append({"at_j": j, "t_last_accepted_over_unit": (last["t"] - t0) / h, "reason": str(ex),
                             "dt_before": dt, "failed_attempt_records": tags,
                             "c_last_accepted": c_value(last["cu"])})
            R31.log("%s StepFail at j=%d: %s" % (eid, j, ex))
            if len(halvings) > MAX_HALVINGS:
                status = "failed_step"
                break
            dt *= 0.5
            S = None
            j = last["j"]
    acc = [s_ for s_ in steps if s_.get("status") not in R.FAILED_STATUSES]       # [v3] accepted records only
    bad = [s_ for s_ in steps if s_.get("status") in R.FAILED_STATUSES]
    row["status"] = status if status != "ok" or not halvings else "ok_halved"
    row["halvings"] = halvings
    row["steps"] = steps
    row["n_failed_attempts"] = sum(1 for s_ in bad if s_.get("status") == "failed_attempt")
    row["n_discarded_substeps"] = sum(1 for s_ in bad if s_.get("status") == "discarded_substep")
    row["last_valid"] = {"j": last["j"], "t_over_unit": (last["t"] - t0) / h, "what": last["what"],
                         "c": c_value(last["cu"])}
    keys = ("n_f", "n_J", "n_H", "n_L", "n_S", "n_S_real", "n_S_cplx", "n_actions", "n_krylov", "n_corr",
            "n_corr_func", "n_corr_newton", "n_switch", "n_rho", "cost_C", "cost_C_measured", "wall_s")
    row["totals_failed_attempts"] = {k: sum((s_.get(k) or 0) for s_ in bad) for k in keys}
    if acc:
        reg = [s_ for s_ in acc if s_.get("n_S") is not None and not s_.get("tight") and s_.get("start") is None]
        errs = [s_["err"] for s_ in acc if s_.get("err") is not None and math.isfinite(s_["err"])]
        reached = last["t"] >= t_end - 0.5 * dt
        row["final_err"] = acc[-1].get("err") if reached else None
        row["final_err_label"] = ("at the window end" if row["final_err"] is not None else
                                  "window end reached, no reference at this unit" if reached else
                                  "window end not reached")
        row["max_err"] = max(errs) if errs else None
        row["per_step_regular"] = {k: (sum((s_.get(k) or 0) for s_ in reg) / len(reg)) if reg else None for k in keys}
        row["n_regular_steps"] = len(reg)
        row["totals"] = {k: sum((s_.get(k) or 0) for s_ in acc) for k in keys}
        row["totals_start"] = {k: sum((s_.get(k) or 0) for s_ in acc if s_.get("start") is not None) for k in keys}
        row["totals_all_attempts"] = {k: row["totals"][k] + row["totals_failed_attempts"][k] for k in keys}
        row["totals_note"] = ("totals / totals_start / per_step_regular: accepted records only (as v2); "
                              "totals_failed_attempts: failed attempts + discarded start sub-steps; "
                              "totals_all_attempts = both")
        row["n_heat_jvp_in_solves"] = prob.n_heat_jvp_in_solves
        vc = [v for s_ in acc for v in (s_.get("vcycles") or []) if v is not None]
        row["vcycles_per_solve"] = {"mean": (sum(vc) / len(vc)) if vc else None, "max": max(vc) if vc else None,
                                    "n": len(vc)}
        row["acoustic_cfl_max"] = max([s_.get("cfl_ac_un") or 0.0 for s_ in acc] + [acfl0])
    return row


def c_value(cu):
    """[v3] the stored c from the exact unit count: an int when integral (passes the runner's ref_path test
    |c - round(c)| <= 1e-9 exactly), else the exact dyadic float (asserted float-exact)."""
    if cu.denominator == 1:
        return int(cu)
    cf = float(cu)
    assert Fraction(cf) == cu, ("c is not float-exact", str(cu))
    return cf


SLIM = ("j", "c", "t", "dt", "start", "start_part", "guard", "tight", "e_est", "err", "n_corr_step", "krylov_per_corr",
        "modes", "rho", "stop", "crate_p", "crate_n", "n_f", "n_J", "n_H", "n_L", "n_S", "n_S_real", "n_S_cplx",
        "n_actions", "n_krylov", "n_corr", "n_corr_func", "n_corr_newton", "n_switch", "n_rho", "cost_C",
        "cost_C_measured", "vcycles", "vcycles_total", "vcycles_max", "wall_s", "cfl_ac_un", "solves_summary",
        # [v3] attempt bookkeeping + per-correction diagnostics + c provenance
        "status", "kind", "attempt", "attempt_at_j", "fail", "loop", "fail_corr", "predictor", "guard_detail",
        "G_per_corr", "gmres_rel_per_corr", "backtrack_per_corr", "switch_at", "c_exact", "err_status",
        "solves_summary_scope", "discarded_by")


def _slim(rec):
    return {k: rec.get(k) for k in SLIM}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (bool, int, str)) or o is None:
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else repr(o)
    try:
        return float(o)
    except Exception:                                    # noqa: BLE001
        return str(o)


# ------------------------------------------------------------------------------------------------ runner entry
def run_entry(R31, eid):
    """Called by e31_run_x4r2_v3.run_entry for kind RHEMP3 (after done()).  Same prelude as the runner's run_entry: claim,
    attempts, setup_process, context, RK3 forbidden; then run(); row written with the runner's common fields."""
    kind, case, M, mode = R31.parse(eid)
    assert kind == KIND, eid
    opts = eid.split("|")[3].split("+")[1:]
    cfg = parse_opts(opts)
    R31.REFMODE["legacy"] = False
    R31.RUN["recon"] = "UPWIND5"                         # [v2] linear upwind-5 only (ruling 34: WENO cases out of envelope)
    if not R31.claim(eid):
        print("== %s claimed by another live job" % eid)
        return 4
    n = R31.attempts_bump(eid, +1)
    if n > R31.MAX_ATTEMPTS:
        R31.write(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return 0
    d0 = R31.setup_process(case)
    if d0 is None:
        R31.attempts_bump(eid, -1)
        print("== no GPU visible to JAX: nothing recorded", flush=True)
        return 3
    R31.log("start %s (job %s, %s, %s)" % (eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURM_JOB_PARTITION"),
                                           R31.GPU["kind"]))
    try:
        cx = R31.make_ctx31(case)
    except Exception as ex:                              # noqa: BLE001
        import traceback
        R31.write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:800],
                        "traceback": traceback.format_exc()[-3000:]})
        return 0
    R31.forbid_rk3(cx)
    t0 = time.perf_counter()
    row = R31.Z.guarded(run, R31, cx, case, M, mode, cfg, eid)
    if row is None:
        R31.attempts_bump(eid, -1)
        return 0
    row.update({k: v for k, v in R31.common31(cx, case).items() if k not in row})
    row["kind"], row["mode"], row["entry_wall_s"] = kind, mode, time.perf_counter() - t0
    row["x4r2"] = {"module": "x4_re31_v3.py", "core": "x4_rhem2_v3.py", "sha256": {
        "x4_re31_v3.py": R31.sha_file(os.path.join(HERE, "x4_re31_v3.py")),
        "x4_rhem2_v3.py": R31.sha_file(os.path.join(HERE, "x4_rhem2_v3.py"))}}
    R31.write(eid, _jsonable(row))
    return 0
