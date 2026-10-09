"""KB temperature-only arm (coordinator addition 2026-09-30).  run_group(group, entries, ctx) from kb_worker.py.
Imports jax -> Slurm jobs only.

Heat conduction G changes only the energy row: in the stage U - (1/4) h G(U) = r, rho = r_rho and m = r_m, and with
E = rho c_v T + |m|^2/(2 rho) the stage is the scalar equation (N^3 unknowns)
    F(T) = rho c_v T - (h/4) H(T) - (r_E - |m_r|^2/(2 rho_r)) = 0,     r = u + (h/4) G(u)   (E2 M7 convention)
H(T) = -sum_ax D_ax q_ax, q = -kappa(T_f) G4 T: exactly JAX-Fluids' CENTRAL4 dissipative stencils at 819edcd
(source_term_solver.compute_heat_flux_xi + space_solver flux difference):
    T_f(i+1/2) = (-T_{i-1} + 9 T_i + 9 T_{i+1} - T_{i+2}) / 16          (CentralFourthOrderReconstruction)
    T_f <= 0 -> eps (the same clamp)
    G4 T(i+1/2) = (T_{i-1} - 27 T_i + 27 T_{i+1} - T_{i+2}) / (24 dx)   (DerivativeFourthOrderFace)
    rhs_E(i) += (q(i-1/2) - q(i+1/2)) / dx                             (FV flux difference)
kappa(T) = the case's own thermal-conductivity lambda (case.json string, evaluated as JAX-Fluids does); all states are
periodic on uniform grids (checked from case.json), so the halos are jnp.roll.  T = p/(rho R), p = (g-1)(E - KE).
Frozen-kappa (Picard) operator at T_k:  A_P v = rho c_v v - (h/4) L_k v,  L_k v = sum_ax D_ax(kappa_f(T_k) G4 v),
so A_P(T_k) T_k = rho c_v T_k - (h/4) H(T_k) exactly.

Entries (op field):
  tarm_val   H(T(u)) vs the solver's own f_G(u) energy row (E2 residual set G, independent path) and f_G mass/momentum
             = 0; A_P(T0) T0 vs rho c_v T0 - (h/4) f_G,E(u).  Gate for the arm (pass: rel diff <= 1e-12).
  tarm_asym  |<x, A_P y> - <A_P x, y>| / (||x|| ||A_P y||), 3 random probe pairs; also for L_k alone and for the
             constant-kappa control (kappa_f replaced by its mean).
  tarm_lin   A_P(T0) dT = -F(T0) with jax.scipy.sparse.linalg.cg, gmres (incremental / batched, restart 30 / 10),
             bicgstab; tol 1e-8 / 1e-12 (atol 0).  Same recording as the main plan (m_kb.run_builtin: counting run +
             warm-up + timed runs).  CG additionally: a maxiter ladder (traced maxiter, one compile) -> the smallest
             true residual it reaches (ladder run at tol 0: exactly m iterations) and whether it stalls above 1e-12.
  tarm_stage full stage solve, outer target ||F||/||F0|| <= 1e-12 (count to 1e-8 recorded too):
             picard_cg        T_{k+1} = T_k + dT, A_P(T_k) dT = -F(T_k) by jax cg (rtol 1e-12, 3000 its), cap 50 outer
             newton_gmres     J = scalar JVP (jax.linearize of F, jitted as E2 M7), inner E2 GMRES(30) rtol 1e-12, cap 20
             newton_gmres_e   (addendum 2, TAstageX) Newton with the unknown e = rho c_v T: the scalar JVP right-
                              preconditioned by D^-1, D = rho c_v (A_e w = A_T D^-1 w, dT = D^-1 w); inner E2 GMRES(30)
                              rtol 1e-12, cap 20.  Identity check: A_e = the five-field energy block, so its inner
                              counts must equal fivefield_newton's (recorded side by side).
             picard_cg_jacobi (addendum 2, TAstageX) picard_cg with Jacobi preconditioning, M v = v / diag(A_P(T_k))
                              through the M argument of jax cg (diag analytic, checked against unit-vector probes).
             fivefield_newton E2 M7 recipe on the 5-field system y - (h/4) G(y) = r (copy of m_linalg.run_m7 logic,
                              sha 6872c651...), inner E2 GMRES(30) rtol 1e-12, cap 20; its T is the reference for the
                              agreement check of the two scalar solves (the scalar entries record rel diff to it).
             1 warm-up run (compile) + n_timed timed runs of the whole outer loop (inner counts from a counting run).
"""
import gc
import math
import time
import traceback

import numpy as np

import kb_common as E
import jax
import jax.numpy as jnp

import e2_krylov as K2
import kb_results as RS
import m_kb as MK

GM_MAXIT, GM_WALL = 3000, 1800.0
PICARD_MAXOUT, NEWTON_MAXOUT = 50, 20
OUTER_TOLS = (1e-8, 1e-12)
INNER_TOL = 1e-12
VAL_TOL = 1e-12
VAL_FLUX_TOL = 1e-13
ASYM_SEEDS = ((9101, 9102), (9103, 9104), (9105, 9106))
CG_LADDER = (10, 30, 100, 300, 1000, 3000)
EPS = float(jnp.finfo(jnp.float64).eps)
_norm = jax.jit(lambda x: jnp.sqrt(jnp.vdot(x, x)))
_sub = jax.jit(lambda x, y: x - y)
_add = jax.jit(lambda x, y: x + y)
_neg = jax.jit(lambda x: -x)
_div = jax.jit(lambda x, y: x / y)
_vd = jax.jit(lambda x, y: jnp.vdot(x, y))
_f = MK._f


# ---------------------------------------------------------------------------------------------- scalar physics
class Scalar:
    def __init__(self, S):
        mp = S.case["material_properties"]
        eos = mp["equation_of_state"]
        assert eos["model"] == "IdealGas", eos
        self.g = float(eos["specific_heat_ratio"])
        self.R = float(eos["specific_gas_constant"])
        self.cv = self.R / (self.g - 1.0)
        tc = mp["transport"]["thermal_conductivity"]
        assert tc["model"] == "CUSTOM" and isinstance(tc["value"], str) and tc["value"].startswith("lambda"), tc
        self.kappa_src = tc["value"]
        self.kappa = eval(tc["value"], {"jnp": jnp, "np": np})       # the case's own lambda (JAX-Fluids evals it)
        bc = S.case["boundary_conditions"]
        assert all(v.get("type") == "PERIODIC" for v in bc.values()), bc
        dom = S.case["domain"]
        self.dx = []
        for ax in ("x", "y", "z"):
            lo, hi = dom[ax]["range"]
            n = int(dom[ax]["cells"])
            assert n == S.grid
            self.dx.append((float(hi) - float(lo)) / n)
        try:                                                        # JAX-Fluids' clamp value (precision.get_eps())
            from jaxfluids.config import precision
            self.clamp = float(precision.get_eps())
        except Exception:
            self.clamp = EPS
        dx = self.dx
        kap = self.kappa
        clamp = self.clamp
        g, R = self.g, self.R

        def temperature(U):
            rho = U[0]
            ke = 0.5 * (U[1] ** 2 + U[2] ** 2 + U[3] ** 2) / rho
            return (g - 1.0) * (U[4] - ke) / (rho * R)

        def ke(U):
            return 0.5 * (U[1] ** 2 + U[2] ** 2 + U[3] ** 2) / U[0]

        def face_T(T, a):
            return (-jnp.roll(T, 1, a) + 9.0 * T + 9.0 * jnp.roll(T, -1, a) - jnp.roll(T, -2, a)) / 16.0

        def grad4(T, a):
            return (jnp.roll(T, 1, a) - 27.0 * T + 27.0 * jnp.roll(T, -1, a) - jnp.roll(T, -2, a)) / (24.0 * dx[a])

        def kappa_faces(T):
            out = []
            for a in range(3):
                tf = face_T(T, a)
                tf = jnp.where(tf <= 0.0, clamp, tf)
                out.append(kap(tf))
            return tuple(out)

        def Lk(kf, v):                         # sum_ax D_ax(kappa_f G4 v)  (= H(T) when kf = kappa_faces(T), v = T)
            acc = jnp.zeros_like(v)
            for a in range(3):
                fl = kf[a] * grad4(v, a)       # = -q
                acc = acc + (fl - jnp.roll(fl, 1, a)) / dx[a]
            return acc

        def H(T):
            return Lk(kappa_faces(T), T)

        def flux_scale(T):
            # per-cell round-off scale of the stencil evaluation: sum_ax (M(i+1/2) + M(i-1/2))/dx with
            # M(f) = kappa_f (|T_{i-1}| + 27|T_i| + 27|T_{i+1}| + |T_{i+2}|)/(24 dx) -- the magnitude of the terms the
            # heat term cancels (a flat-T cell has a small flux but NOT a small scale)
            kf = kappa_faces(T)
            aT = jnp.abs(T)
            acc = jnp.zeros_like(T)
            for a in range(3):
                m = jnp.abs(kf[a]) * (jnp.roll(aT, 1, a) + 27.0 * aT + 27.0 * jnp.roll(aT, -1, a)
                                      + jnp.roll(aT, -2, a)) / (24.0 * dx[a])
                acc = acc + (m + jnp.roll(m, 1, a)) / dx[a]
            return acc

        self.temperature = jax.jit(temperature)
        self.ke = jax.jit(ke)
        self.kappa_faces = jax.jit(kappa_faces)
        self.Lk_pure = Lk
        self.Lk = jax.jit(Lk)
        self.H_pure = H
        self.H = jax.jit(H)
        self.flux_scale = jax.jit(flux_scale)


def diag_pure(P, h):
    """diag(A_P) = rho c_v + (h/4)(27/24) sum_ax (kappa_f(i+1/2) + kappa_f(i-1/2)) / dx_ax^2  (G4 centre weight 27/24)."""
    rho_cv, kf = P
    acc = jnp.zeros_like(rho_cv)
    for a in range(3):
        acc = acc + (kf[a] + jnp.roll(kf[a], 1, a)) / (_DX[0][a] ** 2)
    return rho_cv + (0.25 * h) * (27.0 / 24.0) * acc


_DX = [None]


def ap_pure(P, v, h):
    """A_P v = rho c_v v - (h/4) L_k v ;  P = (rho_cv, kf, Lk_pure)."""
    rho_cv, kf = P
    return rho_cv * v - (0.25 * h) * _LK[0](kf, v)


_LK = [None]


def setup(S):
    sc = Scalar(S)
    _LK[0] = sc.Lk_pure
    _DX[0] = tuple(sc.dx)
    R = S.residual("G", False)
    fG = jax.block_until_ready(jax.jit(R.f)(S.u))
    T0 = sc.temperature(S.u)
    rho = S.u[0]
    rho_cv = rho * sc.cv
    return sc, R, fG, T0, rho_cv


def stage_rhs(S, sc, fG, h):
    """r = u + (h/4) f_G(u) (E2 M7); scalar rhs_E = r_E - KE(r)."""
    r = S.u + 0.25 * h * fG
    rhsE = r[4] - sc.ke(r)
    return r, rhsE


def F_scalar(sc, rho_cv, rhsE, h):
    return jax.jit(lambda T: rho_cv * T - (0.25 * h) * sc.H_pure(T) - rhsE)


# ---------------------------------------------------------------------------------------------- tarm_val / asym
def run_val(group, entries, S):
    sc, R, fG, T0, rho_cv = setup(S)
    for e in entries:
        if e["op"] == "tarm_val":
            HT = sc.H(T0)
            ref = fG[4]
            d = _f(_norm(_sub(HT, ref))) / _f(_norm(ref))
            mm = _f(_norm(fG[0:4])) / _f(_norm(ref))
            h = 5.0 * S.h_rk3
            ApT = ap_pure((rho_cv, sc.kappa_faces(T0)), T0, h)
            ref2 = rho_cv * T0 - 0.25 * h * fG[4]
            d2 = _f(_norm(_sub(ApT, ref2))) / _f(_norm(ref2))
            fs = sc.flux_scale(T0)
            dfs = _f(jnp.max(jnp.abs(HT - ref) / jnp.maximum(fs, 1e-300)))
            # round-off criterion (L003): per-cell |diff| / stencil-magnitude scale <= 1e-13; the
            # rel-l2 against ||f_G,E|| alone over-states round-off where the heat term is a strong cancellation
            ok = bool((np.isfinite(d) and d <= VAL_TOL or np.isfinite(dfs) and dfs <= VAL_FLUX_TOL)
                      and np.isfinite(d2) and d2 <= VAL_TOL and mm == 0.0)
            MK._record(e, {"status": "ok", "true_residual": d, "peak_mem_GB": MK._peak_GB(),
                           "count_detail": {"pass": ok, "H_vs_fG_E_rel_l2": d, "fG_mass_mom_over_fG_E": mm,
                                            "AP_T0_T0_vs_rhocvT0_minus_h4_fGE_rel_l2_h5": d2,
                                            "max_abs_diff_H_fGE": _f(jnp.max(jnp.abs(HT - ref))),
                                            "max_abs_fGE": _f(jnp.max(jnp.abs(ref))),
                                            "max_cell_diff_over_flux_sum": dfs}},
                       {"kappa": sc.kappa_src, "gamma": sc.g, "R": sc.R, "cv": sc.cv, "dx": sc.dx, "clamp": sc.clamp,
                        "T0_min": _f(jnp.min(T0)), "T0_max": _f(jnp.max(T0)), "jvp_rule": R.jvp_rule,
                        "criterion": "H(T(u)) vs f_G,E(u): rel-l2 <= %g OR max per-cell |diff| / stencil-magnitude scale sum_ax sum_faces kappa_f sum|c_k T_k|/(24 dx^2) <= %g; "
                                     "A_P(T0)T0 vs rho c_v T0 - h/4 f_G,E rel-l2 <= %g; f_G mass/momentum rows exactly 0"
                                     % (VAL_TOL, VAL_FLUX_TOL, VAL_TOL)})
    kf = sc.kappa_faces(T0)
    kmean = sum(_f(jnp.mean(k)) for k in kf) / 3.0
    kc = tuple(jnp.full_like(k, kmean) for k in kf)
    for e in entries:
        if e["op"] != "tarm_asym":
            continue
        h = float(e["h_mult"]) * S.h_rk3
        res = {"A_P": [], "L_k": [], "A_P_const_kappa": [], "L_const_kappa": []}
        for sx, sy in ASYM_SEEDS:
            x = E.random_unit(T0.shape, sx)
            y = E.random_unit(T0.shape, sy)
            for name, fn in (("A_P", lambda v: ap_pure((rho_cv, kf), v, h)), ("L_k", lambda v: sc.Lk(kf, v)),
                             ("A_P_const_kappa", lambda v: ap_pure((rho_cv, kc), v, h)),
                             ("L_const_kappa", lambda v: sc.Lk(kc, v))):
                Ay, Ax = fn(y), fn(x)
                a = abs(_f(_vd(x, Ay)) - _f(_vd(Ax, y))) / (_f(_norm(x)) * _f(_norm(Ay)))
                res[name].append(a)
        cd = {k: max(v) for k, v in res.items()}
        cd.update({"all": res, "kappa_face_mean": kmean,
                   "kappa_face_min": min(_f(jnp.min(k)) for k in kf), "kappa_face_max": max(_f(jnp.max(k)) for k in kf)})
        MK._record(e, {"status": "ok", "true_residual": cd["A_P"], "peak_mem_GB": MK._peak_GB(), "count_detail": cd},
                   {"h": h, "seeds": ASYM_SEEDS, "measure": "|<x,Ay>-<Ax,y>|/(||x|| ||Ay||), max over 3 random unit "
                    "probe pairs; A_P at T0 = T(u); const-kappa control: kappa_f -> its mean over all faces/axes"})


# ---------------------------------------------------------------------------------------------- tarm_lin
def cg_program(cb=None, jacobi=False):
    def solve(P, b, h, tol, maxit):
        def A(v):
            if cb is not None:
                jax.debug.callback(cb, jnp.sqrt(jnp.vdot(v, v)))
            return ap_pure(P, v, h)
        M = None
        if jacobi:
            dg = diag_pure(P, h)
            M = (lambda v: v / dg)
        x, _ = jax.scipy.sparse.linalg.cg(A, b, tol=tol, atol=0.0, maxiter=maxit, M=M)
        return x
    return jax.jit(solve)


def run_lin(group, entries, S):
    import inspect
    sig = inspect.signature(jax.scipy.sparse.linalg.cg)
    assert list(sig.parameters) == ["A", "b", "x0", "tol", "atol", "maxiter", "M"], sig
    sc, R, fG, T0, rho_cv = setup(S)
    kf = sc.kappa_faces(T0)
    P = (rho_cv, kf)
    A_host = (lambda v, hj: _APJ(P, v, hj))
    cache = {}
    t_op = None
    for e in sorted(entries, key=lambda z: (str(z["h_mult"]), z["tol"])):
        h = float(e["h_mult"]) * S.h_rk3
        hj = jnp.asarray(h, dtype=jnp.float64)
        r, rhsE = stage_rhs(S, sc, fG, h)
        Fs = F_scalar(sc, rho_cv, rhsE, h)
        b = _neg(Fs(T0))
        if t_op is None:
            rj, _ = E.time_jitted(ap_pure, (P, b, hj), xla=False)
            t_op = {"host_ms": rj.get("mean_ms"), "jit_ms": rj.get("mean_ms"), "jit_row": rj}
        try:
            if e["solver"] == "jax_cg":
                row, res, x = measure_cg(e, P, b, hj, A_host, t_op, cache)
            else:
                row, res, x = MK.measure_entry(e, T0.shape, A_host, ap_pure, P, b, hj, t_op, cache)
        except Exception as ex:
            if E.classify(ex) != "OOM":
                raise
            MK._record(e, {"status": "OOM", "peak_mem_GB": MK._peak_GB()}, {"error": E.short_error(ex), "h": h})
            continue
        row["operator_mode"] = "scalar_frozen_kappa"
        MK._record(e, row, {"h": h, "h_RK3": S.h_rk3, "rhs": "-F(T0), F = scalar stage residual, r = u + h/4 f_G(u)",
                            "bnorm": _f(_norm(b)), "t_op": t_op, "solver_detail": res, "signatures": MK.SIGS,
                            "cg_signature": str(sig)})
        del x
        gc.collect()


_APJ = jax.jit(ap_pure)


def measure_cg(e, P, b, hj, A_host, t_op, cache):
    """CG entry: counting run + warm-up + timed runs (m_kb conventions) + the maxiter ladder."""
    tol = float(e["tol"])
    if "cg" not in cache:
        cb = MK.CountCB(GM_WALL)
        cache["cg"] = (cg_program(), cg_program(cb=cb), cb)
    prog_t, prog_c, cb = cache["cg"]
    tolj = jnp.asarray(tol, dtype=jnp.float64)
    x, res = _run_cg(prog_t, prog_c, cb, P, b, hj, tolj)
    its, mv = res.get("its"), res.get("matvecs")
    walls = np.asarray(res.get("walls_ms") or [], dtype=np.float64)
    fin = E.finite(x) if x is not None else None
    tr = MK.true_residual(A_host, hj, b, x) if fin else None
    # ladder (traced maxiter: one compile, reused)
    lad = []                                   # tol 0: exactly m CG iterations (unless breakdown)
    tol0 = jnp.asarray(0.0, dtype=jnp.float64)
    comp = prog_t.lower(P, b, hj, tol0, jnp.asarray(10)).compile()
    for m in CG_LADDER:
        xm = jax.block_until_ready(comp(P, b, hj, tol0, jnp.asarray(m)))
        lad.append([m, MK.true_residual(A_host, hj, b, xm)])
        del xm
    reached = min(v for _, v in lad if v is not None and np.isfinite(v)) if lad else None
    cap_hit = its is not None and its >= GM_MAXIT
    if res.get("wall_limited_in_count_run"):
        status = "wall_limit"
    elif fin is False:
        status = "nonfinite"
    elif tr is not None and tr <= tol:
        status = "ok"
    else:
        status = "not_converged"
    mean = float(walls.mean()) if walls.size else None
    t_used = t_op["jit_ms"]
    cd = {"its": its, "matvecs": mv, "true_residual": tr, "tol": tol, "n_timed": int(walls.size), "t_op_ms_used": t_used,
          "cap_hit": bool(cap_hit), "stopped_before_cap": bool(status == "not_converged" and not cap_hit),
          "cg_ladder_true_residual": lad, "cg_min_true_residual_reached": reached,
          "cg_stalls_above_1e-12": bool(reached is None or reached > 1e-12), "wall_ms_all": walls.tolist(),
          "count_vs_timed_x_rel_diff": res.get("count_vs_timed_x_rel_diff"), "structure_ok": res.get("structure_ok")}
    row = {"status": status, "its": its, "matvecs": mv, "cycles": None, "wall_ms_per_solve": mean,
           "wall_ms_per_solve_std": float(walls.std()) if walls.size else None,
           "wall_ms_per_solve_min": float(walls.min()) if walls.size else None,
           "wall_ms_per_it": (mean / its) if (mean is not None and its) else None,
           "overhead_ms_per_it": ((mean - mv * t_used) / its) if (mean is not None and its and t_used) else None,
           "t_op_ms": t_used, "true_residual": tr, "peak_mem_GB": MK._peak_GB(), "n_timed": int(walls.size),
           "compile_s": res.get("compile_s"), "count_detail": cd}
    return row, res, x


def _run_cg(prog_t, prog_c, cb, P, b, hj, tolj):
    res = {}
    mi = jnp.asarray(GM_MAXIT)
    t0 = time.perf_counter()
    comp_c = prog_c.lower(P, b, hj, tolj, mi).compile()
    res["count_compile_s"] = time.perf_counter() - t0
    cb.norms, cb.exceeded = [], False
    cb.t0 = time.perf_counter()
    xc, cerr = None, None
    try:
        xc = jax.block_until_ready(comp_c(P, b, hj, tolj, mi))
    except Exception as ex:
        if E.classify(ex) == "OOM":
            raise
        cerr = E.short_error(ex)
    res["count_run_wall_s"] = time.perf_counter() - cb.t0
    cb.t0 = None
    n = np.asarray(cb.norms)
    res["matvecs"] = int(n.size)
    res["its"] = int(n.size) - 1
    res["structure_ok"] = bool(n.size >= 1 and n[0] == 0.0)
    res["count_run_error"] = cerr
    if cb.exceeded or cerr is not None:
        res["wall_limited_in_count_run"] = bool(cb.exceeded)
        return None, res
    t0 = time.perf_counter()
    comp = prog_t.lower(P, b, hj, tolj, mi).compile()
    res["compile_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    x = jax.block_until_ready(comp(P, b, hj, tolj, mi))
    res["warmup_run_s"] = time.perf_counter() - t0
    walls = []
    for _ in range(MK.n_timed_for(res["warmup_run_s"])):
        t1 = time.perf_counter()
        x = jax.block_until_ready(comp(P, b, hj, tolj, mi))
        walls.append((time.perf_counter() - t1) * 1e3)
    res["walls_ms"] = walls
    res["count_vs_timed_x_rel_diff"] = _f(_norm(_sub(xc, x))) / max(_f(_norm(x)), 1e-300)
    return x, res


# ---------------------------------------------------------------------------------------------- tarm_stage
def picard(sc, rho_cv, Fs, T0, h, comp, cb=None):
    """-> (T, hist).  comp = compiled cg program (P, b, h, tol, maxit)."""
    hj = jnp.asarray(h, dtype=jnp.float64)
    tolj = jnp.asarray(INNER_TOL, dtype=jnp.float64)
    mi = jnp.asarray(GM_MAXIT)
    T = T0
    hist = {"F_over_F0": [], "inner_its": []}
    F0n = None
    to = {t: None for t in OUTER_TOLS}
    status = None
    k = 0
    while True:
        Fk = Fs(T)
        Fn = _f(_norm(Fk))
        if F0n is None:
            F0n = Fn
        rel = Fn / F0n if F0n > 0 else 0.0
        hist["F_over_F0"].append(rel)
        if not np.isfinite(Fn):
            status = "nonfinite"
            break
        for t in OUTER_TOLS:
            if to[t] is None and rel <= t:
                to[t] = k
        if rel <= min(OUTER_TOLS):
            status = "ok"
            break
        if k >= PICARD_MAXOUT:
            status = "not_converged"
            break
        P = (rho_cv, sc.kappa_faces(T))
        if cb is not None:
            cb.norms = []
            cb.t0 = time.perf_counter()
        d = comp(P, _neg(Fk), hj, tolj, mi)
        if cb is not None:
            d = jax.block_until_ready(d)
            hist["inner_its"].append(len(cb.norms) - 1)
            cb.t0 = None
        T = _add(T, d)
        k += 1
    T = jax.block_until_ready(T)
    return T, {"hist": hist, "outer_to": to, "outer_done": k, "status": status, "F0": F0n,
               "F_final_abs": Fn, "F_final_rel": rel}


def newton_scalar(Fs, T0, lin_j, ap_j, count=True, scale=None):
    """scale = D (array): GMRES on A_T D^-1 (unknown w = D dT), dT = D^-1 w  (newton_gmres_e)."""
    T = T0
    hist = {"F_over_F0": [], "inner_its": [], "inner_status": []}
    F0n = None
    to = {t: None for t in OUTER_TOLS}
    k, status = 0, None
    while True:
        Fk, fl = lin_j(T)
        Fn = _f(_norm(Fk))
        if F0n is None:
            F0n = Fn
        rel = Fn / F0n if F0n > 0 else 0.0
        hist["F_over_F0"].append(rel)
        if not np.isfinite(Fn):
            status = "nonfinite"
            break
        for t in OUTER_TOLS:
            if to[t] is None and rel <= t:
                to[t] = k
        if rel <= min(OUTER_TOLS):
            status = "ok"
            break
        if k >= NEWTON_MAXOUT:
            status = "not_converged"
            break
        if scale is None:
            A = (lambda v, _fl=fl: ap_j(_fl, v))
        else:
            A = (lambda w, _fl=fl: ap_j(_fl, _div(w, scale)))
        d, rec = K2.gmres(A, _neg(Fk), restart=30, tol=INNER_TOL, maxiter=GM_MAXIT, wall_limit_s=GM_WALL, warmup=False)
        if scale is not None:
            d = _div(d, scale)
        hist["inner_its"].append(rec["its"])
        hist["inner_status"].append(rec["status"])
        T = _add(T, d)
        k += 1
    T = jax.block_until_ready(T)
    return T, {"hist": hist, "outer_to": to, "outer_done": k, "status": status, "F0": F0n,
               "F_final_abs": Fn, "F_final_rel": rel}


def newton_fivefield(R, u, r, h, lin5, ap5):
    """E2 M7 recipe: F(y) = y - h/4 G(y) - r, y0 = u, re-linearized every iterate, inner E2 GMRES(30) 1e-12."""
    y = u
    hist = {"F_over_F0": [], "inner_its": [], "inner_status": []}
    F0n = None
    to = {t: None for t in OUTER_TOLS}
    k, status = 0, None
    while True:
        Gy, fl = lin5(y)
        F = y - 0.25 * h * Gy - r
        Fn = _f(_norm(F))
        if F0n is None:
            F0n = Fn
        rel = Fn / F0n if F0n > 0 else 0.0
        hist["F_over_F0"].append(rel)
        if not np.isfinite(Fn):
            status = "nonfinite"
            break
        for t in OUTER_TOLS:
            if to[t] is None and rel <= t:
                to[t] = k
        if rel <= min(OUTER_TOLS):
            status = "ok"
            break
        if k >= NEWTON_MAXOUT:
            status = "not_converged"
            break
        A = (lambda v, _fl=fl: MK._axpby(1.0, v, -0.25 * h, ap5(_fl, v)))
        d, rec = K2.gmres(A, _neg(F), restart=30, tol=INNER_TOL, maxiter=GM_MAXIT, wall_limit_s=GM_WALL, warmup=False)
        hist["inner_its"].append(rec["its"])
        hist["inner_status"].append(rec["status"])
        y = _add(y, d)
        k += 1
        del F, Gy, fl
    y = jax.block_until_ready(y)
    return y, {"hist": hist, "outer_to": to, "outer_done": k, "status": status, "F0": F0n,
               "F_final_abs": Fn, "F_final_rel": rel}


def _m7_ref(S, m):
    eid = "M7|%s|%d|G|on|newton|%s" % (S.state, S.grid, m)
    d = MK._load(MK.e2_entry_path(eid))
    if d is None:
        return None
    r, cd = d["row"], d["row"].get("count_detail") or {}
    return {"entry_id": eid, "status": r.get("status"), "wall_ms": r.get("mean_ms"),
            "newton_its_1e-8": cd.get("newton_its_1e-8"), "newton_its_1e-12": cd.get("newton_its_1e-12"),
            "total_gmres_its": cd.get("total_gmres_its"), "F_reached": cd.get("F_reached")}


def run_stage(group, entries, S):
    sc, R, fG, T0, rho_cv = setup(S)
    meth = group["params"]["method"]
    lin5 = jax.jit(lambda yy: jax.linearize(R.f, yy))
    ap5 = jax.jit(lambda fl, v: fl(v))
    ap_j = jax.jit(lambda fl, v: fl(v))
    cb = MK.CountCB(GM_WALL)
    jac = (meth == "picard_cg_jacobi")
    prog_t, prog_c = cg_program(jacobi=jac), cg_program(cb=cb, jacobi=jac)
    comps = {}
    extra = {"rho_min": _f(jnp.min(S.u[0])), "rho_max": _f(jnp.max(S.u[0]))}
    extra["rho_max_over_min"] = extra["rho_max"] / extra["rho_min"]
    if jac:                                   # fail-loud check of the analytic diagonal against unit-vector probes
        h5 = 5.0 * S.h_rk3
        P0 = (rho_cv, sc.kappa_faces(T0))
        dg = diag_pure(P0, h5)
        rng = np.random.default_rng(9201)
        worst = 0.0
        for _ in range(6):
            idx = tuple(int(i) for i in rng.integers(0, S.grid, size=3))
            ej = jnp.zeros_like(T0).at[idx].set(1.0)
            aj = _f(ap_pure(P0, ej, h5)[idx])
            worst = max(worst, abs(aj - _f(dg[idx])) / abs(aj))
        extra["jacobi_diag_probe_max_rel_diff"] = worst
        assert worst <= 1e-12, "Jacobi diagonal mismatch %.3e" % worst
    for e in sorted(entries, key=lambda z: str(z["h_mult"])):
        h = float(e["h_mult"]) * S.h_rk3
        r, rhsE = stage_rhs(S, sc, fG, h)
        Fs = F_scalar(sc, rho_cv, rhsE, h)
        # five-field reference (untimed here unless it is the entry's method)
        t0 = time.perf_counter()
        y5, i5 = newton_fivefield(R, S.u, r, h, lin5, ap5)
        ref_first_s = time.perf_counter() - t0
        T5 = sc.temperature(y5)
        rho_m_check = _f(_norm(_sub(y5[0:4], r[0:4]))) / _f(_norm(r[0:4]))
        try:
            if meth in ("picard_cg", "picard_cg_jacobi"):
                hj = jnp.asarray(h, dtype=jnp.float64)
                P0 = (rho_cv, sc.kappa_faces(T0))
                args = (P0, _neg(Fs(T0)), hj, jnp.asarray(INNER_TOL), jnp.asarray(GM_MAXIT))
                if "c" not in comps:
                    comps["c"] = prog_c.lower(*args).compile()
                    comps["t"] = prog_t.lower(*args).compile()
                Tc, info = picard(sc, rho_cv, Fs, T0, h, comps["c"], cb=cb)            # counting run (untimed)
                run = (lambda: picard(sc, rho_cv, Fs, T0, h, comps["t"]))
            elif meth == "newton_gmres":
                lin_j = jax.jit(lambda TT, _F=Fs: jax.linearize(_F, TT))
                Tc, info = newton_scalar(Fs, T0, lin_j, ap_j)
                run = (lambda: newton_scalar(Fs, T0, lin_j, ap_j))
            elif meth == "newton_gmres_e":
                lin_j = jax.jit(lambda TT, _F=Fs: jax.linearize(_F, TT))
                Tc, info = newton_scalar(Fs, T0, lin_j, ap_j, scale=rho_cv)
                run = (lambda: newton_scalar(Fs, T0, lin_j, ap_j, scale=rho_cv))
            else:
                assert meth == "fivefield_newton", meth
                Tc, info = y5, i5
                run = (lambda: newton_fivefield(R, S.u, r, h, lin5, ap5))
            t0 = time.perf_counter()
            out, _i = run()
            warm = time.perf_counter() - t0
            walls = []
            for _ in range(MK.n_timed_for(warm)):
                t1 = time.perf_counter()
                out, _i = run()
                walls.append((time.perf_counter() - t1) * 1e3)
        except Exception as ex:
            if E.classify(ex) != "OOM":
                raise
            MK._record(e, {"status": "OOM", "peak_mem_GB": MK._peak_GB()}, {"error": E.short_error(ex), "h": h})
            continue
        Tfin = out if meth != "fivefield_newton" else sc.temperature(out)
        dT = _f(_norm(_sub(Tfin, T5))) / _f(_norm(T5))
        walls = np.asarray(walls)
        inner = int(sum(info["hist"]["inner_its"]))
        status = info["status"] if info["status"] in ("ok", "not_converged", "nonfinite") else "not_converged"
        cd = {"outer_to_1e-8": info["outer_to"][1e-8], "outer_to_1e-12": info["outer_to"][1e-12],
              "outer_done": info["outer_done"], "total_inner_its": inner, "inner_its": info["hist"]["inner_its"],
              "F_final_rel": info["F_final_rel"], "F_final_abs": info["F_final_abs"], "F0": info["F0"],
              "F_over_F0": info["hist"]["F_over_F0"], "T_rel_diff_vs_fivefield": dT,
              "fivefield_status": i5["status"], "fivefield_outer_to_1e-12": i5["outer_to"][1e-12],
              "fivefield_rho_m_vs_r_rel": rho_m_check, "n_timed": int(walls.size), "wall_ms_all": walls.tolist(),
              "E2_M7": _m7_ref(S, e["h_mult"]), "fivefield_inner_its": i5["hist"]["inner_its"]}
        cd.update(extra)
        MK._record(e, {"status": status, "its": info["outer_to"][1e-12], "matvecs": None,
                       "wall_ms_per_solve": float(walls.mean()) if walls.size else None,
                       "wall_ms_per_solve_std": float(walls.std()) if walls.size else None,
                       "wall_ms_per_solve_min": float(walls.min()) if walls.size else None,
                       "true_residual": info["F_final_rel"], "peak_mem_GB": MK._peak_GB(), "n_timed": int(walls.size),
                       "compile_s": warm, "operator_mode": meth, "count_detail": cd},
                   {"h": h, "h_RK3": S.h_rk3, "method": meth, "inner_tol": INNER_TOL, "fivefield_first_run_s": ref_first_s,
                    "note": ("outer residual ||F||/||F0||; wall = whole outer loop (host), 1 warm-up + timed runs; "
                             "Picard inner = jax cg (counts from the counting run); Newton inner = E2 GMRES(30); "
                             "T_rel_diff_vs_fivefield = ||T - T(y*_5)||/||T(y*_5)||")})
        del y5, T5, out, Tc
        gc.collect()


def run_group(group, entries, ctx):
    gid = group["gid"]
    print("== m_tarm %s: %d entries" % (gid, len(entries)), flush=True)
    t0 = time.perf_counter()
    p = group["params"]
    S = E.State(p["state"], p["grid"])
    kind = gid.split("|")[0]
    try:
        if kind == "TAval":
            run_val(group, entries, S)
        elif kind == "TAlin":
            run_lin(group, entries, S)
        elif kind in ("TAstage", "TAstageX"):
            run_stage(group, entries, S)
        else:
            raise KeyError(kind)
    except Exception as ex:
        st = E.classify(ex)
        print("== m_tarm %s raised (%s):\n%s" % (gid, st, traceback.format_exc()), flush=True)
        if st == "OOM":
            ids = RS.recorded_ids()
            for e in entries:
                if not RS.is_recorded_fast(e["entry_id"], ids):
                    MK._record(e, {"status": "OOM", "peak_mem_GB": MK._peak_GB()}, {"error": E.short_error(ex)})
        else:
            raise
    print("== m_tarm %s wall %.1f s  peak %.3f GB" % (gid, time.perf_counter() - t0, MK._peak_GB() or -1), flush=True)
