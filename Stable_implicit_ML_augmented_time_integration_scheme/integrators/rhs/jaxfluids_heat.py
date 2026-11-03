"""integrators.rhs.jaxfluids_heat -- RHS adapter: the JAX-Fluids residual of an E31 case context, wrapped into the
problem interface of integrators/scheme/rhem2.py (f(u, t), J v, H[v] w, f_t, norm / dot, admissibility, and the exact
heat Jacobian L with its shifted solves (I - g dt L) w = v).  No integrator logic here.

PROVENANCE (bit-identity contract, tests/gpu/identity_3d.py): Prob3D, L3D, _gmres_right, _summ_solves, _unit_costs and
_cost_measured are experiments/X4_hem_novelty/scheme/code/x4_re31_v3.py's (sha256 ecd0eb36...; identical classes in
x4_re31_v2.py 668a5960..., the adapter of the production round-1 / ceiling jobs), statement for statement.  The only
edits: (1) Prob3D(cx, w) drops the runner argument the original never used; (2) L3D finds X3's x3_heatpc.py through
experiments_dir() instead of a path relative to the X4 folder; (3) _unit_costs reads the pole shifts from the package
scheme (the same floats).

Context: `cx` is an E31 case context (e31_run_x4r2*.make_ctx31(case), after setup_process(case)): cx.ops._f (full
residual, heater frozen at the state time: autonomous, f_t = 0), cx.ops._jC (exact forward-mode tangent), cx.ops._jG
(exact heat Jacobian), cx.ops.RC.f (pure f for the nested-JVP Hessian), cx.gas, cx.ops.sc.dx, cx.S.u.  e6_core is the
module already imported by that context (same sys.modules object).  The norm weights w: Z.S6.Norm(u0).w of the
runner's e26 module (norm_weights below).  Envelope (E31 ruling 33): acoustic_cfl(...) <= ACFL_MAX, as the runner.
Pure python at import (jax imported inside Prob3D).
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
if os.path.dirname(PKG) not in sys.path:
    sys.path.append(os.path.dirname(PKG))
from integrators.scheme import rhem2 as SCH  # noqa: E402

ACFL_MAX = 1.6                                           # E31 ruling 33 (x4_re31_v3.ACFL_MAX)
N_UNIT = 11                                              # timings per unit wall (median), x4_re31_v3.N_UNIT
SOLVE_TOL = float(os.environ.get("S5_SOLVE_TOL", "1e-10"))   # x4_re31_v3.SOLVE_TOL (spec 3(1): true relative residual);
#   S5_SOLVE_TOL (26 Oct, NN1/NN2 job): one tighter tolerance for EVERY solve of a job (data, targets, all arms); unset = 1e-10
SOLVE_MAXIT = 80                                         # x4_re31_v3.SOLVE_MAXIT
_K = {}


def experiments_dir():
    """The project's experiments/ folder: env INTEGRATORS_EXPERIMENTS, else the first ancestor of this file that has
    experiments/X3_numerics_lane (works from integrators/ and from a run snapshot <run>/code/integrators/)."""
    env = os.environ.get("INTEGRATORS_EXPERIMENTS")
    if env:
        return env
    d = HERE
    for _ in range(12):
        d = os.path.dirname(d)
        if os.path.isdir(os.path.join(d, "experiments", "X3_numerics_lane")):
            return os.path.join(d, "experiments")
        if os.path.basename(d) == "experiments" and os.path.isdir(os.path.join(d, "X3_numerics_lane")):
            return d
    raise RuntimeError("experiments/ not found above %s; set INTEGRATORS_EXPERIMENTS" % HERE)


def norm_weights(Z, u0):
    """The production field-weighted norm with the scales of u0, fixed for the run (x4_re31_v3.run: Z.S6.Norm(u0).w)."""
    return Z.S6.Norm(u0).w


def acoustic_cfl(smax, u, dt, dx):
    """smax(u) dt / min dx (the OURS rows' definition; smax = the runner's make_smax(cx))."""
    return float(smax(u)) * dt / min(float(x) for x in dx)


def make_problem(cx, w):
    return Prob3D(cx, w)


# ------------------------------------------------------------------------------------------------ the 3-D problem
class Prob3D:
    def __init__(self, cx, w):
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
        x3d = os.path.join(experiments_dir(), "X3_numerics_lane", "code", "item1_heatpc")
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


# ------------------------------------------------------------------------------------------------ warm-started shifted solve
# Added 2026-10-22 (warm-start study, design note item (h)).  OUTSIDE the verbatim classes: L3D and _gmres_right above are
# unchanged (tests/test_rhs_verbatim.py); the warm path is a separate function attached to L3D as solve_x0 and is only
# reached when the scheme option warm_start is 'on'.  Same operator, same preconditioner, same stopping test (TRUE
# relative residual |b - A x| <= SOLVE_TOL |b|, the Arnoldi estimate relative to |b|), same iteration cap; the only
# difference is the starting guess x0 for the energy-row unknown.
def _gmres_right_x0(jnp, A, M, b, tol, maxit, x0, info):
    """_gmres_right with a starting guess x0.  The guess costs one operator application (r0 = b - A x0, counted in nA
    and in info['nA_r0']); it is kept only when |r0| < |b| (else x = 0, r = b: the cold start, the guess's application
    still counted).  info: used (bool), r0_rel (|r0| / |b|, None when no guess was tried), nA_r0 (0 or 1)."""
    import numpy as np
    info.update(used=False, r0_rel=None, nA_r0=0)
    bn = float(jnp.sqrt(jnp.real(jnp.vdot(b, b))))
    if bn == 0.0:
        return jnp.zeros_like(b), 0, 0.0, 0
    x = jnp.zeros_like(b)
    its, nA = 0, 0
    rel = 1.0
    r_first = None
    if x0 is not None and tuple(getattr(x0, "shape", ())) == tuple(b.shape) and x0.dtype == b.dtype:
        r0 = b - A(x0)
        nA += 1
        info["nA_r0"] = 1
        r0n = float(jnp.sqrt(jnp.real(jnp.vdot(r0, r0))))
        info["r0_rel"] = r0n / bn
        if r0n < bn:
            x, r_first = x0, r0
            info["used"] = True
    while its < maxit:
        if r_first is not None:
            r, r_first = r_first, None
        else:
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


def _l3d_solve_x0(self, g, v, dt, x0=None):
    """L3D.solve with a starting guess x0 for the energy-row unknown w (the previous solve's y[4] of the same shift).
    x0 None: L3D.solve itself (the cold path, unchanged).  The per-solve record carries warm=True, warm_used, r0_rel,
    nA_r0 beside the usual fields."""
    if x0 is None:
        return self.solve(g, v, dt)
    jnp, jax = self.p.jnp, self.p.jax
    t1 = time.perf_counter()
    cplx = isinstance(g, complex)
    c, dS = self._setup(g, dt)
    er, kern = self.er, self.kern
    if jnp.iscomplexobj(v):
        c0 = er.coupling(jnp.real(v)) + 1j * er.coupling(jnp.imag(v))
        cplx_in = True
    else:
        c0 = er.coupling(v)
        cplx_in = False
    if cplx or cplx_in:
        c0 = c0.astype(jnp.complex128)
    if cplx_in and not cplx:
        c = c.astype(jnp.complex128)
    cz = cplx or cplx_in
    rhs = (v[4].astype(jnp.complex128) if cz else v[4]) - kern.q(er.params, c, float(dt), c0)
    B = lambda w: kern.B(er.params, c, float(dt), w)                                     # noqa: E731
    M = lambda r: self.erp.D * self.x3k["mg_apply"](self.erp.params, c, float(dt), dS, r)  # noqa: E731
    info = {}
    w, its, rel, nB = _gmres_right_x0(jnp, B, M, rhs, SOLVE_TOL, SOLVE_MAXIT, x0, info)
    y = (v.astype(jnp.complex128) if cz else v).at[4].set(w)
    jax.block_until_ready(y)
    self.p.n_heat_jvp_in_solves += nB * (2 if cplx else 1) + 1
    self.p.solves.append({"g": "c" if cplx else "r", "vcycles": int(its), "rel_true": rel, "nB": nB,
                          "fixed": False, "wall_s": time.perf_counter() - t1, "warm": True,
                          "warm_used": bool(info["used"]), "r0_rel": info["r0_rel"], "nA_r0": int(info["nA_r0"])})
    return y, int(its)


L3D.solve_x0 = _l3d_solve_x0


# ------------------------------------------------------------------------------------------------ inexact shifted solve
# Added 2026-11-03 (spec experiments/S5_3d/spec/HALVES_FD_RELSTOP_spec.md v1, scope addition: inexact inner solves).
# OUTSIDE the verbatim classes, like solve_x0: L3D.solve / _gmres_right are unchanged; reached only when the scheme option
# inexact is 'on'.  Same operator, preconditioner, stopping test (TRUE relative residual) and iteration cap as solve_x0;
# the only difference is the tolerance tol (per call) instead of SOLVE_TOL.  x0 None: no guess (the cold start).
def _l3d_solve_tx(self, g, v, dt, tol, x0=None, warm=False):
    jnp, jax = self.p.jnp, self.p.jax
    t1 = time.perf_counter()
    cplx = isinstance(g, complex)
    c, dS = self._setup(g, dt)
    er, kern = self.er, self.kern
    if jnp.iscomplexobj(v):
        c0 = er.coupling(jnp.real(v)) + 1j * er.coupling(jnp.imag(v))
        cplx_in = True
    else:
        c0 = er.coupling(v)
        cplx_in = False
    if cplx or cplx_in:
        c0 = c0.astype(jnp.complex128)
    if cplx_in and not cplx:
        c = c.astype(jnp.complex128)
    cz = cplx or cplx_in
    rhs = (v[4].astype(jnp.complex128) if cz else v[4]) - kern.q(er.params, c, float(dt), c0)
    B = lambda w: kern.B(er.params, c, float(dt), w)                                     # noqa: E731
    M = lambda r: self.erp.D * self.x3k["mg_apply"](self.erp.params, c, float(dt), dS, r)  # noqa: E731
    info = {}
    w, its, rel, nB = _gmres_right_x0(jnp, B, M, rhs, float(tol), SOLVE_MAXIT, x0, info)
    y = (v.astype(jnp.complex128) if cz else v).at[4].set(w)
    jax.block_until_ready(y)
    self.p.n_heat_jvp_in_solves += nB * (2 if cplx else 1) + 1
    rec = {"g": "c" if cplx else "r", "vcycles": int(its), "rel_true": rel, "nB": nB, "fixed": False,
           "wall_s": time.perf_counter() - t1, "tol": float(tol)}
    if warm:
        rec.update(warm=True, warm_used=bool(info["used"]), r0_rel=info["r0_rel"], nA_r0=int(info["nA_r0"]))
    self.p.solves.append(rec)
    return y, int(its)


L3D.solve_tx = _l3d_solve_tx


# ------------------------------------------------------------------------------------------------ solve summaries, unit costs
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
    for nm, g in (("real", SCH.G1), ("complex", SCH.G2)):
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


def summarize_solves(ss):
    return _summ_solves(ss)


def unit_costs(prob, u0, dt):
    return _unit_costs(prob, u0, dt)


def cost_measured(c, uc):
    return _cost_measured(c, uc)
