"""KB measurements: JAX built-in Krylov solvers vs our own (E2 GMRES, E4 BiCGStab).  run_group(group, entries, ctx) is
called by kb_worker.py in a fresh process.  Imports jax -> Slurm jobs only.  Every entry is recorded the moment it is
measured.

Operators (E2 conventions; h = h_mult * h_RK3 from the state meta):
  heat_a  A v = v - (1/4) h J_G v          heat_b  A v = (25/12) v - h J_G v        (E2 M5 a, b; b = h f_G(u))
  am4     A v = v - (3/8) h J_C v, stable-tangent WENO5-Z (E2 M6 am4; b = h f_C(u), heater in f for H1)
  diag    A v = v + d * v, d = 1e3 U(0,1) (E2 M8: PRNGKey(8111), b = random_unit(seed 8101))
J = the ONE E2 linearization recipe (e2_common.linearize_op of the state's residual; fresh-JVP route on OOM, E2 M2
fallback), built by build_op() below (a copy of E2 m_linalg.build_J, sha 6872c651...).
  ours:     the E2 host composition A(v) = _axpby(a, v, c*h, J(v)) (J = jitted apply of the jax.linearize Partial),
            solved by e2_krylov.gmres (restart 30 / 10) or e4_krylov.bicgstab; cap 3000 its / 1800 s.
  built-in: ONE jitted program jit(lambda P, b, h, tol: solver(lambda v: a*v + c*h*Jpure(P, v), b, ...)) with P the
            linearize Partial (or u on the jvp route) as an ARGUMENT; restart and maxiter static; tol traced.
            gmres: tol=tol, atol=0, restart, maxiter = ceil(3000/restart) cycles, solve_method incremental|batched.
            bicgstab: tol=tol, atol=0, maxiter=3000.  Compiled ahead of time (lower().compile(), compile_s).
Per entry: ours = 1 warm-up solve (kernel compile; not timed) + n_timed timed solves; built-in = 1 untimed COUNTING
run (a separately compiled copy whose operator calls jax.debug.callback with ||v||: matvecs = callbacks; GMRES
Arnoldi iterations = calls with ||v|| = 1 (the basis vectors), cycles = other calls - 1 (the x0 = 0 call); BiCGStab
its = (matvecs - 1)/2; the callback raises past 1800 s -> wall_limit) + 1 warm-up run + n_timed timed runs of the
timing program.  Wall per solve = external perf_counter around the call + jax.block_until_ready(x).
n_timed = 10, or max(2, floor(1800 s / solve)) when one solve exceeds 180 s (spec decision 7).
True residual ||b - A x|| / ||b|| recomputed on the host composition for every solver (one definition, L009).
t_op: host composition (ours) and jitted pure operator (built-in), 10 timed calls each, same process;
overhead/it = (wall/solve - matvecs * t_op) / its with the solver's own t_op.
Status (E2 convention): ok iff true residual <= tol ('fixed300': ok iff exactly 300 iterations were done).
"""
import gc
import inspect
import math
import time
import traceback

import numpy as np

import kb_common as E              # x64 first
import jax
import jax.numpy as jnp

import e2_krylov as K2             # E2 GMRES (read-only import)
import e4_krylov as K4             # E4 BiCGStab (read-only import)
import kb_results as RS
from kb_paths import e2_entry_path, e4_entry_path

GB = 1e9
GM_MAXIT, GM_WALL = 3000, 1800.0
NTIMED = 10
LONG_SOLVE_S, TIMED_BUDGET_S = 180.0, 1800.0
FIXED_ITS = 300
M8_SEED_B, M8_SEED_D, M8_DIAG_MAX = 8101, 8111, 1.0e3
UNIT_TOL, AMBIG_TOL = 1e-8, 1e-4
COEF = {"heat_a": (1.0, -0.25), "heat_b": (25.0 / 12.0, -1.0), "am4": (1.0, -0.375)}
TERM = {"heat_a": ("G", False), "heat_b": ("G", False), "am4": ("C", True)}

# ---------------------------------------------------------------------------------------------- L012 signature pin
JSP_GMRES = jax.scipy.sparse.linalg.gmres
JSP_BICG = jax.scipy.sparse.linalg.bicgstab
SIG_GMRES = inspect.signature(JSP_GMRES)
SIG_BICG = inspect.signature(JSP_BICG)
assert list(SIG_GMRES.parameters) == ["A", "b", "x0", "tol", "atol", "restart", "maxiter", "M", "solve_method"], SIG_GMRES
assert list(SIG_BICG.parameters) == ["A", "b", "x0", "tol", "atol", "maxiter", "M"], SIG_BICG
for _sig, _kw in ((SIG_GMRES, ("tol", "atol", "restart", "maxiter", "solve_method")), (SIG_BICG, ("tol", "atol", "maxiter"))):
    for _k in _kw:
        assert _sig.parameters[_k].kind == inspect.Parameter.KEYWORD_ONLY, (_sig, _k)
SIGS = {"gmres": str(SIG_GMRES), "bicgstab": str(SIG_BICG), "jax": jax.__version__}

_axpby = jax.jit(lambda a, x, c, y: a * x + c * y)
_cheap = jax.jit(lambda d, v: v + d * v)                     # E2 m_linalg._cheap
_norm = jax.jit(lambda x: jnp.sqrt(jnp.vdot(x, x)))
_sub = jax.jit(lambda x, y: x - y)


def _f(x):
    return float(np.asarray(x))


def _py(x):
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.ndarray):
        return _py(x.tolist())
    return x


def _peak_GB():
    p = E.peak_bytes()
    return None if p is None else p / GB


def _record(entry, row, extra):
    row = dict(row)
    if "count_detail" in row:
        row["count_detail"] = _py(row["count_detail"])
    RS.record_entry(entry, row, _py(extra))
    print("   recorded %s status=%s its=%s mv=%s wall_ms=%s" % (entry["entry_id"], row.get("status"), row.get("its"),
                                                               row.get("matvecs"), row.get("wall_ms_per_solve")),
          flush=True)


# ---------------------------------------------------------------------------------------------- operators
def build_op(S, op):
    """Copy of E2 m_linalg.build_J (linearize + probe, fresh-JVP route on OOM) returning also the pure pieces the
    built-in solver traces: (y = f(u), J_host(v), P, J_pure(P, v), info)."""
    ts, stable = TERM[op]
    R = S.residual(ts, stable)
    info = {"term_set": ts, "limiters": S.lane_limiters, "heater_in_f": bool(R.heater), "jvp_rule": R.jvp_rule}
    probe = E.random_unit(S.u.shape, 999)
    t0 = time.perf_counter()
    oom = None
    try:
        y, J, f_lin = E.linearize_op(R.f, S.u)
        y = jax.block_until_ready(y)
        info["linearize_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        w = jax.block_until_ready(J(probe))
        info["apply_compile_s"] = time.perf_counter() - t1
        info["operator_mode"] = "linearize"
        P = f_lin
        J_pure = (lambda P_, v: P_(v))
    except Exception as e:
        if E.classify(e) != "OOM":
            raise
        oom = E.short_error(e)
    if oom is not None:
        y = J = f_lin = w = None
        gc.collect()
        info["linearize_error"] = oom
        info["operator_mode"] = "jvp_fallback"
        y = jax.block_until_ready(jax.jit(R.f)(S.u))
        J = E.jvp_op(R.f, S.u)
        t1 = time.perf_counter()
        w = jax.block_until_ready(J(probe))
        info["apply_compile_s"] = time.perf_counter() - t1
        P = S.u
        J_pure = (lambda P_, v: jax.jvp(R.f, (P_,), (v,))[1])
    assert w.dtype == jnp.float64 and w.shape == S.u.shape, (w.dtype, w.shape)
    info["probe_finite"] = E.finite(w)
    del w, probe
    assert y.dtype == jnp.float64 and y.shape == S.u.shape
    info["f_finite"] = E.finite(y)
    info["f_norm"] = _f(_norm(y))
    if ts == "C":
        info["f_ref_rel_l2"] = S.check_f_ref(y)      # continuity guard vs the state builder's saved f (lane f_C)
    info["peak_GB_after_build"] = _peak_GB()
    return y, J, P, J_pure, info


def make_ops(op, J, J_pure):
    """-> (host A(v, hj) [E2 composition], pure A(P, v, h) [traced by the built-ins])."""
    if op == "diag":
        return (lambda v, hj, d=J: _cheap(d, v)), (lambda P, v, h: v + P * v)
    a, c = COEF[op]
    return (lambda v, hj: _axpby(a, v, c * hj, J(v))), (lambda P, v, h: a * v + (c * h) * J_pure(P, v))


# ---------------------------------------------------------------------------------------------- built-in programs
class CountCB:
    def __init__(self, wall_limit_s):
        self.norms, self.t0, self.limit, self.exceeded = [], None, wall_limit_s, False

    def __call__(self, nrm):
        self.norms.append(float(np.asarray(nrm)))
        if self.t0 is not None and time.perf_counter() - self.t0 > self.limit:
            self.exceeded = True
            raise RuntimeError("KB_WALL_LIMIT")


def builtin_program(solver, restart, op_pure, maxcyc, cb=None):
    """jit(lambda P, b, h, tol: x) for one built-in solver; cb = counting callback (separately compiled copy)."""
    def A_of(P, h):
        if cb is None:
            return lambda v: op_pure(P, v, h)

        def A(v):
            jax.debug.callback(cb, jnp.sqrt(jnp.vdot(v, v)))
            return op_pure(P, v, h)
        return A

    if solver in ("jax_gmres_inc", "jax_gmres_bat"):
        meth = "incremental" if solver == "jax_gmres_inc" else "batched"
        kw = dict(atol=0.0, restart=int(restart), maxiter=int(maxcyc), solve_method=meth)

        def solve(P, b, h, tol):
            x, _info = JSP_GMRES(A_of(P, h), b, tol=tol, **kw)
            return x
    elif solver == "jax_bicgstab":
        kw = dict(atol=0.0, maxiter=int(maxcyc))

        def solve(P, b, h, tol):
            x, _info = JSP_BICG(A_of(P, h), b, tol=tol, **kw)
            return x
    else:
        raise ValueError(solver)
    return jax.jit(solve), dict(kw, tol="traced argument (relative)")


def classify_counts(solver, restart, norms):
    n = np.asarray(norms, dtype=np.float64)
    mv = int(n.size)
    out = {"matvecs": mv}
    if solver == "jax_bicgstab":
        out["its"] = (mv - 1) // 2
        out["structure_ok"] = bool(mv >= 1 and (mv - 1) % 2 == 0 and n[0] == 0.0)
        return out
    unit = np.abs(n - 1.0) < UNIT_TOL
    amb = (np.abs(n - 1.0) < AMBIG_TOL) & ~unit
    its = int(unit.sum())
    cyc = int((~unit).sum()) - 1
    out.update(its=its, cycles=cyc, ambiguous_norm_calls=int(amb.sum()), first_norm=float(n[0]) if mv else None)
    ok = mv >= 1 and n[0] == 0.0 and cyc >= 0 and out["ambiguous_norm_calls"] == 0 and its <= max(cyc, 0) * int(restart)
    if solver == "jax_gmres_bat":
        out["its_equals_cycles_x_restart"] = bool(its == cyc * int(restart))
    out["structure_ok"] = bool(ok)
    return out


def n_timed_for(solve_s):
    if solve_s is None or not np.isfinite(solve_s) or solve_s <= LONG_SOLVE_S:
        return NTIMED
    return max(2, int(TIMED_BUDGET_S // solve_s))


def true_residual(A_host, hj, b, x):
    return _f(_norm(_sub(b, A_host(x, hj)))) / _f(_norm(b))


# ---------------------------------------------------------------------------------------------- one entry
def solve_ours(solver, restart, A, b, tol, maxit):
    if solver == "own_gmres":
        return lambda warm: K2.gmres(A, b, restart=int(restart), tol=tol, maxiter=maxit,
                                     wall_limit_s=GM_WALL if maxit == GM_MAXIT else 1e9, warmup=warm)
    assert solver == "own_bicgstab"
    return lambda warm: K4.bicgstab(A, b, tol=tol, maxiter=maxit, wall_limit_s=GM_WALL, warmup=warm)


def run_ours(e, A_host, hj, b, tol, fixed):
    maxit = FIXED_ITS if fixed else GM_MAXIT
    A = (lambda v: A_host(v, hj))
    call = solve_ours(e["solver"], e["restart"], A, b, tol, maxit)
    t0 = time.perf_counter()
    x, rec0 = call(True)
    x = jax.block_until_ready(x)
    warm_s = time.perf_counter() - t0
    walls, recs = [], []
    if rec0["status"] not in ("wall_limit", "nonfinite"):
        nt = n_timed_for(rec0["total_wall_s"])
        for _ in range(nt):
            t1 = time.perf_counter()
            x, r = call(False)
            x = jax.block_until_ready(x)
            walls.append((time.perf_counter() - t1) * 1e3)
            recs.append(r)
    r = recs[-1] if recs else rec0
    same = all(q["its"] == r["its"] and q["n_operator_applications"] == r["n_operator_applications"] for q in recs)
    res = {"its": r["its"], "matvecs": r["n_operator_applications"], "cycles": r.get("cycles"),
           "solver_status": r["status"], "status_all": sorted({q["status"] for q in recs}) or [rec0["status"]],
           "counts_identical_over_repeats": same, "warmup_s": warm_s, "walls_ms": walls,
           "internal_wall_ms": [q["total_wall_s"] * 1e3 for q in recs],
           "warmup_solve_wall_ms": rec0["total_wall_s"] * 1e3, "true_final_residual_solver": r["true_final_residual"],
           "its_1e-8_estimate": r.get("its_1e-8"), "its_1e-12_estimate": r.get("its_1e-12"),
           "restarts": r.get("restarts"), "last_solve": {k: v for k, v in r.items() if k not in ("iter_wall_s",)}}
    if not walls:                                   # wall_limit / nonfinite at the warm-up solve: its wall
        res["walls_ms"] = []
        res["wall_from"] = "warm-up solve (no timed repeats)"
    return x, res


def run_builtin(e, prog_t, prog_c, cb, P, b, hj, tolj, cap_units):
    """prog_t / prog_c: jitted timing / counting programs.  -> (x, res)."""
    res = {}
    # counting run (untimed)
    t0 = time.perf_counter()
    comp_c = prog_c.lower(P, b, hj, tolj).compile()
    res["count_compile_s"] = time.perf_counter() - t0
    cb.norms, cb.exceeded = [], False
    cb.t0 = time.perf_counter()
    xc, cerr = None, None
    try:
        xc = jax.block_until_ready(comp_c(P, b, hj, tolj))
    except Exception as ex:
        if E.classify(ex) == "OOM":
            raise
        cerr = E.short_error(ex)
    res["count_run_wall_s"] = time.perf_counter() - cb.t0
    cb.t0 = None
    res["count_run_error"] = cerr
    res.update(classify_counts(e["solver"], e["restart"], cb.norms))
    res["norm_calls"] = len(cb.norms)
    del comp_c
    gc.collect()
    if cb.exceeded or (cerr is not None):
        res["wall_limited_in_count_run"] = bool(cb.exceeded)
        return None, res
    # timing program
    t0 = time.perf_counter()
    comp = prog_t.lower(P, b, hj, tolj).compile()
    res["compile_s"] = time.perf_counter() - t0
    try:
        ma = comp.memory_analysis()
        res["xla_memory"] = {k: int(getattr(ma, k, 0) or 0) for k in
                             ("temp_size_in_bytes", "argument_size_in_bytes", "output_size_in_bytes",
                              "alias_size_in_bytes", "generated_code_size_in_bytes")} if ma is not None else None
    except Exception as ex:
        res["xla_memory"] = {"error": E.short_error(ex)}
    t0 = time.perf_counter()
    x = jax.block_until_ready(comp(P, b, hj, tolj))
    res["warmup_run_s"] = time.perf_counter() - t0
    walls = []
    for _ in range(n_timed_for(res["warmup_run_s"])):
        t1 = time.perf_counter()
        x = jax.block_until_ready(comp(P, b, hj, tolj))
        walls.append((time.perf_counter() - t1) * 1e3)
    res["walls_ms"] = walls
    res["count_vs_timed_x_rel_diff"] = _f(_norm(_sub(xc, x))) / max(_f(_norm(x)), 1e-300)
    del comp, xc
    gc.collect()
    return x, res


def measure_entry(e, S_shape, A_host, op_pure, P, b, hj, t_op, cache):
    """One entry (solver x tol x h) -> (row, extra)."""
    sv, r = e["solver"], e["restart"]
    fixed = e["tol"] == "fixed300"
    tol = 0.0 if fixed else float(e["tol"])
    bn = _f(_norm(b))
    if sv.startswith("own"):
        x, res = run_ours(e, A_host, hj, b, tol, fixed)
        t_used = t_op["host_ms"]
        cap_hit = res["its"] >= (FIXED_ITS if fixed else GM_MAXIT)
        wall_limited = res["solver_status"] == "wall_limit"
    else:
        if fixed:
            maxcyc = FIXED_ITS // int(r)
        elif sv == "jax_bicgstab":
            maxcyc = GM_MAXIT
        else:
            maxcyc = int(math.ceil(GM_MAXIT / int(r)))
        key = (sv, r, maxcyc)
        if key not in cache:
            cb = CountCB(GM_WALL)
            prog_t, kw = builtin_program(sv, r, op_pure, maxcyc)
            prog_c, _ = builtin_program(sv, r, op_pure, maxcyc, cb=cb)
            cache[key] = (prog_t, prog_c, cb, kw)
        prog_t, prog_c, cb, kw = cache[key]
        tolj = jnp.asarray(tol, dtype=jnp.float64)
        x, res = run_builtin(e, prog_t, prog_c, cb, P, b, hj, tolj, maxcyc)
        res["kwargs"] = kw
        res["maxiter_static"] = maxcyc
        t_used = t_op["jit_ms"]
        cap_hit = (res.get("cycles", -1) >= maxcyc) if sv != "jax_bicgstab" else (res.get("its", 0) >= maxcyc)
        wall_limited = bool(res.get("wall_limited_in_count_run"))
    its, mv = res.get("its"), res.get("matvecs")
    walls = np.asarray(res.get("walls_ms") or [], dtype=np.float64)
    tr = None
    fin = None
    if x is not None:
        fin = E.finite(x)
        tr = true_residual(A_host, hj, b, x) if fin else None
    if wall_limited:
        status = "wall_limit"
    elif x is None and res.get("count_run_error"):
        status = "error:count_run:%s" % res["count_run_error"][:200]
    elif fin is False or (tr is not None and not np.isfinite(tr)):
        status = "nonfinite"
    elif fixed:
        status = "ok" if its == FIXED_ITS else "not_converged"
    elif tr is not None and tr <= tol:
        status = "ok"
    else:
        status = "not_converged"
    mean = float(walls.mean()) if walls.size else None
    wpi = (mean / its) if (mean is not None and its) else None
    ovh = ((mean - mv * t_used) / its) if (mean is not None and its and t_used is not None) else None
    cd = {"its": its, "matvecs": mv, "cycles": res.get("cycles"), "true_residual": tr, "tol": tol,
          "n_timed": int(walls.size), "t_op_ms_used": t_used, "t_op_host_ms": t_op["host_ms"],
          "t_op_jit_ms": t_op["jit_ms"], "cap_hit": bool(cap_hit),
          "stopped_before_cap": bool(status == "not_converged" and not cap_hit), "bnorm": bn,
          "wall_ms_all": walls.tolist()}
    for k in ("count_vs_timed_x_rel_diff", "structure_ok", "its_equals_cycles_x_restart", "ambiguous_norm_calls",
              "counts_identical_over_repeats", "its_1e-8_estimate", "its_1e-12_estimate", "restarts"):
        if k in res:
            cd[k] = res[k]
    row = {"status": status, "its": its, "matvecs": mv, "cycles": res.get("cycles"), "wall_ms_per_solve": mean,
           "wall_ms_per_solve_std": float(walls.std()) if walls.size else None,
           "wall_ms_per_solve_min": float(walls.min()) if walls.size else None, "wall_ms_per_it": wpi,
           "overhead_ms_per_it": ovh, "t_op_ms": t_used, "true_residual": tr, "peak_mem_GB": _peak_GB(),
           "n_timed": int(walls.size), "compile_s": res.get("compile_s", res.get("warmup_s")),
           "count_detail": cd}
    return row, res, x


# ---------------------------------------------------------------------------------------------- references
E4_L2_SOLVER = {("own_gmres", 30): "gmres30ref", ("own_gmres", 10): "gmres10", ("own_bicgstab", "-"): "bicgstab"}


def _load(p):
    import json
    import os
    return json.load(open(p)) if os.path.exists(p) else None


def ref_counts(e):
    """E2/E4 recorded iteration counts for the same row (read-only), or []."""
    op, s, n, sv, r, tol, m = (e[k] for k in ("op", "state", "grid", "solver", "restart", "tol", "h_mult"))
    out = []

    def add(src, eid, path):
        d = _load(path)
        if d is None:
            return
        rw, cd = d["row"], (d["row"].get("count_detail") or {})
        out.append({"source": src, "entry_id": eid, "status": rw.get("status"), "count": rw.get("count"),
                    "its_1e-8": cd.get("its_1e-8"), "its_1e-12": cd.get("its_1e-12"),
                    "its_converged": cd.get("its_converged"), "its": cd.get("its"), "matvecs": cd.get("matvecs"),
                    "n_operator_applications": cd.get("n_operator_applications"),
                    "mean_ms": rw.get("mean_ms"), "true_final_residual": cd.get("true_final_residual")})

    if op in ("heat_a", "heat_b") and sv == "own_gmres" and r == 30:
        v = "a_hf" if op == "heat_a" else "b_hf"
        if s in ("H1", "B2"):
            eid = "M5|%s|%d|G|on|%s|%s" % (s, n, v, m)
            add("E2 M5 GMRES(30) tol 1e-12 run", eid, e2_entry_path(eid))
        else:
            L = "L4" if s == "KHr" else "L7"
            eid = "%s|M5|%s|%d|G|on|%s|%s" % (L, s, n, v, m)
            add("E4 %s M5 GMRES(30) tol 1e-12 run" % L, eid, e4_entry_path(eid))
    if op in ("heat_a", "heat_b") and s in ("H1", "B2") and n == 128 and (sv, r) in E4_L2_SOLVER:
        eid = "L2|L2|%s|128|G|on|%s_%s_tol%s|%s" % (s, op[-1], E4_L2_SOLVER[(sv, r)], tol, m)
        add("E4 L2", eid, e4_entry_path(eid))
    if op == "am4" and sv == "own_gmres" and r == 30:
        if s in ("H1", "B2"):
            eid = "M6|%s|%d|C|on|am4_hf_stable_tangent|%s" % (s, n, m)
            add("E2 M6 GMRES(30) tol 1e-12 run", eid, e2_entry_path(eid))
        elif s == "KHr":
            eid = "L4|M6|KHr|%d|C|on|am4_hf_stable_tangent|%s" % (n, m)
            add("E4 L4 M6 GMRES(30) tol 1e-12 run", eid, e4_entry_path(eid))
    if op == "diag" and sv == "own_gmres" and r == 30 and tol == "fixed300":
        eid = "M8|H1|128|-|-|gmres_overhead_r30|-"
        add("E2 M8 (overhead ms/it in mean_ms)", eid, e2_entry_path(eid))
    return out


# ---------------------------------------------------------------------------------------------- op timing
def time_ops(A_host, op_pure, P, v, hj):
    rh, _ = E.time_callable(lambda: A_host(v, hj))
    rj, _ = E.time_jitted(op_pure, (P, v, hj), xla=False)
    return {"host_ms": rh.get("mean_ms"), "jit_ms": rj.get("mean_ms"), "host_row": rh, "jit_row": rj}


# ---------------------------------------------------------------------------------------------- groups
def setup_group(p):
    S = E.State(p["state"], p["grid"])
    op = p["op"]
    if op == "diag":
        b = E.random_unit(S.u.shape, M8_SEED_B)
        d = M8_DIAG_MAX * jax.random.uniform(jax.random.PRNGKey(M8_SEED_D), S.u.shape, dtype=jnp.float64)
        assert b.dtype == jnp.float64 and d.dtype == jnp.float64
        A_host, op_pure = make_ops("diag", d, None)
        info = {"operator_mode": "diag", "diag": "d = %g U(0,1), PRNGKey(%d); b = random_unit(seed %d)"
                % (M8_DIAG_MAX, M8_SEED_D, M8_SEED_B), "peak_GB_after_build": _peak_GB()}
        return S, None, A_host, op_pure, d, info, b
    y, J, P, J_pure, info = build_op(S, op)
    A_host, op_pure = make_ops(op, J, J_pure)
    return S, y, A_host, op_pure, P, info, None


def run_prod(group, entries):
    p = group["params"]
    op = p["op"]
    S, y, A_host, op_pure, P, info, b_diag = setup_group(p)
    cache = {}
    t_ops = {}
    for e in sorted(entries, key=lambda z: (str(z["h_mult"]), z["tol"])):
        if op == "diag":
            h = 1.0
            b = b_diag
            bdesc = "random unit (E2 M8 seed %d)" % M8_SEED_B
        else:
            h = float(e["h_mult"]) * S.h_rk3
            b = _axpby(0.0, y, h, y)
            bdesc = "h f_%s(u) (E2 convention)" % TERM[op][0]
        hj = jnp.asarray(h, dtype=jnp.float64)
        try:
            if "t" not in t_ops:
                t_ops["t"] = time_ops(A_host, op_pure, P, b, hj)
            row, res, x = measure_entry(e, S.u.shape, A_host, op_pure, P, b, hj, t_ops["t"], cache)
        except Exception as ex:
            if E.classify(ex) != "OOM":
                raise
            err, tb = E.short_error(ex), traceback.format_exc()[-1500:]
            x = row = res = None
            gc.collect()
            _record(e, {"status": "OOM", "peak_mem_GB": _peak_GB(), "operator_mode": info.get("operator_mode")},
                    {"error": err, "traceback": tb, "h": h, "operator": info})
            continue
        row["operator_mode"] = info.get("operator_mode")
        row["count_detail"]["references"] = ref_counts(e)
        extra = {"h": h, "h_RK3": S.h_rk3, "t": S.t, "rhs": bdesc, "operator": info,
                 "t_op": {k: v for k, v in t_ops["t"].items()}, "solver_detail": res, "signatures": SIGS,
                 "note": ("wall = external perf_counter around one solve call + block_until_ready(x); built-in "
                          "counts from a separately compiled counting run (jax.debug.callback of ||v||); status ok iff "
                          "the recomputed true residual <= tol")}
        _record(e, row, extra)
        del x
        gc.collect()


def run_chk(group, entries):
    """Gate: built-in vs ours on one 64^3 row (h = 5 h_RK3, tol 1e-12, restart as the entry)."""
    p = group["params"]
    op = p["op"]
    S, y, A_host, op_pure, P, info, _ = setup_group(p)
    t_op = None
    for e in entries:
        h = float(e["h_mult"]) * S.h_rk3
        hj = jnp.asarray(h, dtype=jnp.float64)
        b = _axpby(0.0, y, h, y)
        if t_op is None:
            t_op = time_ops(A_host, op_pure, P, b, hj)
        sv = e["solver"].replace("_vs_own", "")
        own = "own_bicgstab" if sv == "jax_bicgstab" else "own_gmres"
        eb = dict(e, solver=sv)
        eo = dict(e, solver=own)
        cache = {}
        rb, resb, xb = measure_entry(eb, S.u.shape, A_host, op_pure, P, b, hj, t_op, cache)
        ro, reso, xo = measure_entry(eo, S.u.shape, A_host, op_pure, P, b, hj, t_op, cache)
        diff = _f(_norm(_sub(xb, xo))) / _f(_norm(xo)) if (xb is not None and xo is not None) else None
        cvt = resb.get("count_vs_timed_x_rel_diff")
        struct = resb.get("structure_ok")
        bat = resb.get("its_equals_cycles_x_restart", True)
        ok = (ro["status"] == "ok" and diff is not None and np.isfinite(diff) and diff <= 1e-8 and cvt is not None
              and np.isfinite(cvt) and cvt <= 1e-10 and struct is True and bat is True
              and rb["true_residual"] is not None and rb["true_residual"] <= 1e-10)
        cd = {"pass": bool(ok), "x_rel_diff_builtin_vs_own": diff, "count_vs_timed_x_rel_diff": cvt,
              "structure_ok": struct, "its_equals_cycles_x_restart": bat,
              "builtin": {k: rb[k] for k in ("status", "its", "matvecs", "cycles", "true_residual", "wall_ms_per_solve")},
              "own": {k: ro[k] for k in ("status", "its", "matvecs", "cycles", "true_residual", "wall_ms_per_solve")}}
        _record(e, {"status": "ok", "its": rb["its"], "matvecs": rb["matvecs"], "true_residual": rb["true_residual"],
                    "operator_mode": info.get("operator_mode"), "peak_mem_GB": _peak_GB(), "count_detail": cd},
                {"operator": info, "op": op, "h": h, "builtin_detail": resb, "own_detail": reso, "signatures": SIGS,
                 "criterion": ("own ok (true residual <= 1e-12); ||x_builtin - x_own||/||x_own|| <= 1e-8; counting-run "
                               "x vs timing-program x <= 1e-10; count structure consistent (x0 = 0 first call, no "
                               "ambiguous norms, batched its = cycles x restart, bicgstab odd matvecs); built-in true "
                               "residual <= 1e-10")})
        del xb, xo
        gc.collect()


def run_group(group, entries, ctx):
    gid = group["gid"]
    print("== m_kb %s: %d entries" % (gid, len(entries)), flush=True)
    t0 = time.perf_counter()
    try:
        if group["params"].get("check"):
            run_chk(group, entries)
        else:
            run_prod(group, entries)
    except Exception as ex:
        st = E.classify(ex)
        print("== m_kb %s raised (%s):\n%s" % (gid, st, traceback.format_exc()), flush=True)
        if st == "OOM":
            ids = RS.recorded_ids()
            for e in entries:
                if not RS.is_recorded_fast(e["entry_id"], ids):
                    _record(e, {"status": "OOM", "peak_mem_GB": _peak_GB()},
                            {"error": E.short_error(ex), "traceback": traceback.format_exc()[-1500:]})
        else:
            raise
    print("== m_kb %s wall %.1f s  peak %.3f GB" % (gid, time.perf_counter() - t0, _peak_GB() or -1), flush=True)
