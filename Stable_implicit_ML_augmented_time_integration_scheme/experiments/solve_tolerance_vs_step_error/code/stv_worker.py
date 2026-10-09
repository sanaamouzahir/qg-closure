"""STV worker: one group = (state, grid) in a fresh process.  Imports jax -> Slurm GPU jobs only, never the login node.

    python stv_worker.py --group H1_64

Reuse (READ-ONLY imports from KB code/, sha256 in code/PROVENANCE.txt and in every entry's extra.reused_sha256):
  kb_common.State   -- verified E2/E4 state (u sha checked against state.json), residual(term_set) builder
  m_tarm            -- Scalar (CENTRAL4 temperature-only heat operator), setup, stage_rhs (r = u + h/4 f_G(u), E2 M7),
                       F_scalar, ap_pure, cg_program (jax cg; host-callback counting copy)
  m_kb.CountCB      -- host counter of operator calls (counting run only)
  e2_krylov.gmres   -- E2 GMRES(30), MGS, true-residual convergence at cycle ends
  e3_common.rms     -- the ONE E3 rms metric (L009)
The two outer loops below are copies of m_tarm.picard / m_tarm.newton_fivefield (sha 24849888...) with the tolerances,
caps and the floor rule made parameters (spec decisions 1, 2).  Physics, operators and stage RHS are unchanged.

Entries (spec decision 5): tf, ref (2 methods x 2 dt), solve (2 methods x 2 dt x 4 tol).  Every entry is written the
moment it is measured (results/entries/<id>.json); recorded entries are skipped on resume.  t_f is re-measured in
every worker process and each solve entry carries the t_f of its own process (spec: "in the SAME job").
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone

import stv_paths as P

sys.path.insert(0, P.KB_CODE)            # read-only (kb_common inserts E1/E2 code, appends E4 code)
sys.path.append(P.E3_CODE)               # read-only, appended: only e3_common is imported from here

import numpy as np  # noqa: E402
import kb_common as E  # noqa: E402  (x64 enabled first, via e2_common)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import m_tarm as MT  # noqa: E402
import m_kb as MK  # noqa: E402
import e2_krylov as K2  # noqa: E402
import e3_common as C3  # noqa: E402

assert jax.config.read("jax_enable_x64")
assert "/krylov_builtin_vs_own/" in MT.__file__.replace("\\", "/"), MT.__file__
assert "/E3_step_size_resolution/" in C3.__file__.replace("\\", "/"), C3.__file__

NTIMED = 10
PICARD_MAXOUT, NEWTON_MAXOUT = 50, 20       # KB / E2 M7 caps
INNER_MAXIT = 3000                          # inner cap, tolerance runs (KB)
REF_INNER_MAXIT, REF_INNER_WALL = 1000, 600.0
INNER_WALL = 1800.0
FLOOR_WINDOW = 3                            # reference: stop when no new min of ||F||/||F0|| for 3 outer its

_norm = jax.jit(lambda x: jnp.sqrt(jnp.vdot(x, x)))
_sub = jax.jit(lambda x, y: x - y)
_add = jax.jit(lambda x, y: x + y)
_neg = jax.jit(lambda x: -x)
_amax = jax.jit(lambda x: jnp.max(jnp.abs(x)))


def _f(x):
    return float(np.asarray(x))


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _py(x):
    return MK._py(x)


REUSED_FILES = [(P.KB_CODE, f) for f in ("m_tarm.py", "kb_common.py", "kb_paths.py", "m_kb.py", "kb_results.py")] + \
               [(P.E2_CODE, f) for f in ("e2_common.py", "e2_krylov.py", "e2_wrapper.py", "e2_paths.py",
                                         "e2_weno_tangent.py")] + \
               [(P.E1_CODE, "e1_wrapper.py"), (P.E4_CODE, "e4_krylov.py"), (P.E3_CODE, "e3_common.py")]


def reused_shas():
    out = {}
    for d, f in REUSED_FILES:
        out[os.path.relpath(os.path.join(d, f), P.EXPERIMENTS)] = hashlib.sha256(
            open(os.path.join(d, f), "rb").read()).hexdigest()
    return out


# ---------------------------------------------------------------------------------------------- results store
def is_recorded(eid):
    return os.path.exists(P.entry_path(eid))


def load_entry(eid):
    p = P.entry_path(eid)
    return json.load(open(p)) if os.path.exists(p) else None


def progress(msg):
    os.makedirs(P.LOGS_DIR, exist_ok=True)
    with open(P.PROGRESS_LOG, "a") as fh:
        fh.write("%s %s\n" % (_now(), msg))


def record(entry, row, extra, ctx):
    eid = entry["entry_id"]
    p = P.entry_path(eid)
    if os.path.exists(p):
        raise FileExistsError("entry already recorded: %s" % eid)
    st = row.get("status")
    assert st in ("ok", "converged", "floor", "not_converged", "nonfinite", "OOM", "wall_limit") or \
        str(st).startswith("error:"), st
    rec = {"entry": dict(entry), "row": _py(row), "extra": _py(extra), "job_id": os.environ.get("SLURM_JOB_ID"),
           "finished_utc": _now(), "env": ctx.get("env_short"), "reused_sha256": ctx.get("reused")}
    os.makedirs(P.ENTRIES_DIR, exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    progress("%s %s" % (eid, st))
    print("   recorded %s status=%s" % (eid, st), flush=True)


# ---------------------------------------------------------------------------------------------- outer loops
def picard(sc, rho_cv, Fs, T0, h, comp, tol, maxout, inner_tol, inner_maxit, cb=None, floor_window=None):
    """Copy of m_tarm.picard with parameters.  T_{k+1} = T_k + dT, A_P(T_k) dT = -F(T_k) by jax cg (rtol inner_tol,
    atol 0).  Stop: ||F||/||F0|| <= tol, or k = maxout, or (floor_window) no new minimum for floor_window its.
    Returns (T, info); with floor_window the returned T is the minimum-residual iterate."""
    hj = jnp.asarray(h, dtype=jnp.float64)
    tolj = jnp.asarray(inner_tol, dtype=jnp.float64)
    mi = jnp.asarray(inner_maxit)
    T = T0
    hist = {"F_over_F0": [], "inner_its": []}
    F0n, best, k_best, T_best = None, np.inf, 0, T0
    status, k = None, 0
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
        if rel < best:
            best, k_best, T_best = rel, k, T
        if rel <= tol:
            status = "converged"
            break
        if floor_window is not None and k - k_best >= floor_window:
            status = "floor"
            break
        if k >= maxout:
            status = "floor" if floor_window is not None else "not_converged"
            break
        Pk = (rho_cv, sc.kappa_faces(T))
        if cb is not None:
            cb.norms = []
            cb.t0 = time.perf_counter()
        d = comp(Pk, _neg(Fk), hj, tolj, mi)
        if cb is not None:
            d = jax.block_until_ready(d)
            hist["inner_its"].append(len(cb.norms) - 1)
            cb.t0 = None
        T = _add(T, d)
        k += 1
    if floor_window is not None:
        T = T_best
    T = jax.block_until_ready(T)
    return T, {"hist": hist, "outer_done": k, "status": status, "F0": F0n, "F_final_rel": rel,
               "F_min_rel": best, "k_min": k_best}


def newton5(R, u, r, h, lin5, ap5, tol, maxout, inner_tol, inner_maxit, inner_wall, floor_window=None):
    """Copy of m_tarm.newton_fivefield (E2 M7 recipe) with parameters: F(y) = y - h/4 G(y) - r, y0 = u, re-linearized
    every iterate, inner E2 GMRES(30) at rtol inner_tol (true residual at cycle ends).  Same stop rules as picard."""
    y = u
    hist = {"F_over_F0": [], "inner_its": [], "inner_status": []}
    F0n, best, k_best, y_best = None, np.inf, 0, u
    status, k = None, 0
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
        if rel < best:
            best, k_best, y_best = rel, k, y
        if rel <= tol:
            status = "converged"
            break
        if floor_window is not None and k - k_best >= floor_window:
            status = "floor"
            break
        if k >= maxout:
            status = "floor" if floor_window is not None else "not_converged"
            break
        A = (lambda v, _fl=fl: MK._axpby(1.0, v, -0.25 * h, ap5(_fl, v)))
        d, rec = K2.gmres(A, _neg(F), restart=30, tol=inner_tol, maxiter=inner_maxit, wall_limit_s=inner_wall,
                          warmup=False)
        hist["inner_its"].append(rec["its"])
        hist["inner_status"].append(rec["status"])
        y = _add(y, d)
        k += 1
        del F, Gy, fl
    if floor_window is not None:
        y = y_best
    y = jax.block_until_ready(y)
    return y, {"hist": hist, "outer_done": k, "status": status, "F0": F0n, "F_final_rel": rel,
               "F_min_rel": best, "k_min": k_best}


# ---------------------------------------------------------------------------------------------- metrics
def assemble_picard(sc, r, T, rho_cv):
    """U = r with energy row rho c_v T + |m_r|^2/(2 rho_r)  (rho = r_rho, m = r_m: G has zero mass/momentum rows)."""
    return r.at[4].set(rho_cv * T + sc.ke(r))


def e3_rms_fields(dU_np):
    full = np.ones(dU_np.shape[1:], bool)                              # population: all cells (L001)
    return {"rho": C3.rms(dU_np[0:1], full), "mom": C3.rms(dU_np[1:4], full), "E": C3.rms(dU_np[4:5], full)}


def metrics(U, Uref, dtf, own_ref=None):
    """All on population = all cells of the box (spec decision 3)."""
    dU = _sub(U, Uref)
    n_d, n_ref, n_dtf = _f(_norm(dU)), _f(_norm(Uref)), _f(_norm(dtf))
    nE_d, nE_ref, nE_dtf = _f(_norm(dU[4])), _f(_norm(Uref[4])), _f(_norm(dtf[4]))
    mc = []
    for c in range(5):
        den = _f(_amax(Uref[c]))
        mc.append(_f(_amax(dU[c])) / den if den > 0 else float("nan"))
    out = {"rel_all": n_d / n_ref, "over_dtf": n_d / n_dtf if n_dtf > 0 else float("nan"),
           "rel_E": nE_d / nE_ref, "over_dtf_E": nE_d / nE_dtf if nE_dtf > 0 else float("nan"),
           "maxcell": mc, "maxcell_max": float(np.nanmax(mc)), "maxcell_E": mc[4],
           "abs_l2": n_d, "ref_l2": n_ref, "dtf_l2": n_dtf, "ref_E_l2": nE_ref, "dtf_E_l2": nE_dtf,
           "rms_full": e3_rms_fields(np.asarray(dU))}
    if own_ref is not None:
        out["rel_all_vs_own_ref"] = _f(_norm(_sub(U, own_ref))) / _f(_norm(own_ref))
    for k, v in list(out.items()):
        if isinstance(v, float):
            assert not (np.isnan(v) and k in ("rel_all", "abs_l2")), (k, v)          # L016 guard
    return out


# ---------------------------------------------------------------------------------------------- group
def run_group(g, params, entries):
    ctx = {"reused": reused_shas()}
    kind = E.assert_l40s()
    env = E.env_info()
    ctx["env_short"] = {k: env.get(k) for k in ("device_kind", "jax", "jaxlib", "jaxfluids", "jaxfluids_commit",
                                                "hostname", "slurm_job_id", "x64_enabled", "nvidia_smi")}
    print("== STV group %s on %s (job %s)" % (g, kind, os.environ.get("SLURM_JOB_ID")), flush=True)
    S = E.State(params["state"], params["grid"])
    # ---- t_f: full f (set C, lane limiters, heater on heater states), 1 warm-up + 10 timed jitted calls
    RC = S.residual("C", False)
    row_tf, fC = E.time_jitted(RC.f, (S.u,), ntimed=NTIMED, keep=True, xla=False)
    assert row_tf["status"] == "ok" and row_tf["mean_ms"] is not None, row_tf
    fref = S.check_f_ref(fC)                     # vs the stored f_C_lane.npy (independent artifact, L008)
    assert np.isfinite(fref) and fref <= 1e-12, ("f_C(u) vs stored f_C_lane", fref)
    t_f = float(row_tf["mean_ms"])
    tf_info = {"t_f_ms": t_f, "t_f_std_ms": row_tf["std_ms"], "t_f_min_ms": row_tf["min_ms"],
               "t_f_raw_ms": row_tf["raw_ms"], "compile_s": row_tf["compile_s"], "f_vs_stored_f_C_lane": fref,
               "job": os.environ.get("SLURM_JOB_ID"), "heater": S.has_heater, "limiters": S.lane_limiters}
    print("   t_f = %.3f ms (f vs stored f_C_lane %.2e)" % (t_f, fref), flush=True)
    by_id = {e["entry_id"]: e for e in entries}
    e_tf = by_id["%s|tf" % g]
    if not is_recorded(e_tf["entry_id"]):
        record(e_tf, {"status": "ok", "t_f_ms": t_f, "detail": tf_info},
               {"f": "E2 residual set C, lane limiters %s, heater %s; E.time_jitted(R.f, (u,), ntimed=10), 1 warm-up "
                     "(compile) excluded, block_until_ready" % (S.lane_limiters, S.has_heater), "state_t": S.t,
                "h_RK3": S.h_rk3}, ctx)
    # ---- temperature arm + five-field setup (m_tarm / E2 M7)
    sc, RG, fG, T0, rho_cv = MT.setup(S)
    lin5 = jax.jit(lambda yy: jax.linearize(RG.f, yy))
    ap5 = jax.jit(lambda fl, v: fl(v))
    cb = MK.CountCB(INNER_WALL)
    progs = {"picard_cg": (MT.cg_program(), MT.cg_program(cb=cb)),
             "picard_cg_jacobi": (MT.cg_program(jacobi=True), MT.cg_program(cb=cb, jacobi=True))}   # Addendum 1
    comps = {}
    jac_checks = {}
    for m in P.H_MULTS:
        h = float(m) * S.h_rk3
        r, rhsE = MT.stage_rhs(S, sc, fG, h)
        Fs = MT.F_scalar(sc, rho_cv, rhsE, h)
        dtf = h * fC
        if not comps:
            args = ((rho_cv, sc.kappa_faces(T0)), _neg(Fs(T0)), jnp.asarray(h, dtype=jnp.float64),
                    jnp.asarray(1e-8, dtype=jnp.float64), jnp.asarray(INNER_MAXIT))
            t0 = time.perf_counter()
            for meth, (pt, pc) in progs.items():
                comps[meth] = {"t": pt.lower(*args).compile(), "c": pc.lower(*args).compile()}
            comps["compile_s"] = time.perf_counter() - t0
        # Jacobi diagonal (analytic, m_tarm.diag_pure) vs unit-vector probes of A_P(T0) at this h: fail loud > 1e-12
        P0 = (rho_cv, sc.kappa_faces(T0))
        dg = MT.diag_pure(P0, h)
        rng = np.random.default_rng(9201 + m)
        worst = 0.0
        for _ in range(6):
            idx = tuple(int(i) for i in rng.integers(0, S.grid, size=3))
            ej = jnp.zeros_like(T0).at[idx].set(1.0)
            aj = _f(MT.ap_pure(P0, ej, h)[idx])
            worst = max(worst, abs(aj - _f(dg[idx])) / abs(aj))
        assert worst <= 1e-12, "Jacobi diagonal mismatch %.3e (x%d)" % (worst, m)
        jac_checks[m] = worst
        del dg, P0
        # ---- references (1e-13 or floor), saved on POOL
        refs, rinfo = {}, {}
        for meth in P.METHODS:
            e = by_id["%s|ref|%s|x%d" % (g, meth, m)]
            rp = P.ref_path(g, meth, m)
            if is_recorded(e["entry_id"]) and os.path.exists(rp):
                old = load_entry(e["entry_id"])
                s = E.sha256_file(rp)
                assert s == old["row"]["ref_sha256"], ("stored reference sha mismatch", rp)
                refs[meth] = jnp.asarray(np.load(rp))
                rinfo[meth] = old["row"]
                continue
            t0 = time.perf_counter()
            if meth in ("picard_cg", "picard_cg_jacobi"):
                T, info = picard(sc, rho_cv, Fs, T0, h, comps[meth]["c"], P.TOL_REF, PICARD_MAXOUT, P.TOL_REF,
                                 REF_INNER_MAXIT, cb=cb, floor_window=FLOOR_WINDOW)
                U = assemble_picard(sc, r, T, rho_cv)
            else:
                U, info = newton5(RG, S.u, r, h, lin5, ap5, P.TOL_REF, NEWTON_MAXOUT, P.TOL_REF, REF_INNER_MAXIT,
                                  REF_INNER_WALL, floor_window=FLOOR_WINDOW)
            wall = time.perf_counter() - t0
            U = jax.block_until_ready(U)
            assert E.finite(U), ("nonfinite reference", g, meth, m)
            # timing of the reference solve (Addendum 1: the converged reference is timed like every tolerance)
            if meth == "newton5":
                def run_ref():
                    return newton5(RG, S.u, r, h, lin5, ap5, P.TOL_REF, NEWTON_MAXOUT, P.TOL_REF, REF_INNER_MAXIT,
                                   REF_INNER_WALL, floor_window=FLOOR_WINDOW)
            else:
                def run_ref(_ct=comps[meth]["t"]):
                    return picard(sc, rho_cv, Fs, T0, h, _ct, P.TOL_REF, PICARD_MAXOUT, P.TOL_REF, REF_INNER_MAXIT,
                                  floor_window=FLOOR_WINDOW)
            t1 = time.perf_counter()
            o, _ = run_ref()                                                         # warm-up (excluded)
            jax.block_until_ready(o)
            ref_warm = time.perf_counter() - t1
            rwalls = []
            for _ in range(NTIMED):
                t1 = time.perf_counter()
                o, i_r = run_ref()
                o = jax.block_until_ready(o)
                rwalls.append((time.perf_counter() - t1) * 1e3)
            Uo = o if meth == "newton5" else assemble_picard(sc, r, o, rho_cv)
            ref_count_vs_timed = _f(_norm(_sub(Uo, U))) / _f(_norm(U))
            rwalls = np.asarray(rwalls)
            del o, Uo
            os.makedirs(os.path.dirname(rp), exist_ok=True)
            Un = np.asarray(U)
            tmp = rp + ".tmp.%d.npy" % os.getpid()
            np.save(tmp, Un)
            os.replace(tmp, rp)
            s = E.sha256_file(rp)
            rho_m = _f(_norm(_sub(U[0:4], r[0:4]))) / _f(_norm(r[0:4]))
            row = {"status": info["status"], "F_final_rel": info["F_final_rel"], "F_min_rel": info["F_min_rel"],
                   "k_min": info["k_min"], "outer_done": info["outer_done"],
                   "inner_its": info["hist"]["inner_its"], "total_inner_its": int(sum(info["hist"]["inner_its"])),
                   "F_over_F0": info["hist"]["F_over_F0"], "F0": info["F0"], "ref_path": rp, "ref_sha256": s,
                   "rho_m_vs_r_rel": rho_m, "first_run_wall_s": wall,
                   "wall_ms_mean": float(rwalls.mean()), "wall_ms_std": float(rwalls.std()),
                   "wall_ms_min": float(rwalls.min()), "wall_ms_all": rwalls.tolist(), "n_timed": int(rwalls.size),
                   "warmup_s": ref_warm, "t_f_ms": t_f, "wall_over_t_f": float(rwalls.mean()) / t_f,
                   "timed_outer_done": i_r["outer_done"], "count_vs_timed_U_rel_diff": ref_count_vs_timed,
                   "inner_status": info["hist"].get("inner_status"), "jacobi_diag_probe_max_rel_diff": jac_checks[m]}
            record(e, row, {"h": h, "h_RK3": S.h_rk3, "tol_ref": P.TOL_REF, "inner_tol": P.TOL_REF,
                            "inner_maxit": REF_INNER_MAXIT, "floor_window": FLOOR_WINDOW,
                            "rule": "converged iff ||F||/||F0|| <= 1e-13; floor = no new minimum for %d outer its "
                                    "or outer cap; returned iterate = minimum-residual iterate" % FLOOR_WINDOW}, ctx)
            refs[meth] = U
            rinfo[meth] = row
            del Un
        ref_meth = min(P.METHODS, key=lambda mm: (rinfo[mm]["F_min_rel"], mm))
        Uref = refs[ref_meth]
        others = {mm: {"status": rinfo[mm]["status"], "F_min_rel": rinfo[mm]["F_min_rel"],
                       "vs_ref_rel_all": _f(_norm(_sub(refs[mm], Uref))) / _f(_norm(Uref))}
                  for mm in P.METHODS if mm != ref_meth}
        F0s = {mm: rinfo[mm]["F0"] for mm in P.METHODS}
        F0_rel = max(abs(F0s[mm] - F0s["newton5"]) for mm in P.METHODS) / F0s["newton5"]
        refsum = {"ref_method": ref_meth, "ref_status": rinfo[ref_meth]["status"],
                  "ref_F_min_rel": rinfo[ref_meth]["F_min_rel"], "others": others, "F0": F0s,
                  "F0_max_rel_diff_vs_newton5": F0_rel}
        print("   x%d reference = %s (%s, %.2e); others %s; F0 rel diff %.2e" %
              (m, ref_meth, refsum["ref_status"], refsum["ref_F_min_rel"], others, F0_rel), flush=True)
        # ---- tolerance solves
        for meth in P.METHODS:
            for tol in P.TOLS:
                e = by_id["%s|solve|%s|x%d|%.0e" % (g, meth, m, tol)]
                if is_recorded(e["entry_id"]):
                    continue
                try:
                    if meth in ("picard_cg", "picard_cg_jacobi"):
                        T, info = picard(sc, rho_cv, Fs, T0, h, comps[meth]["c"], tol, PICARD_MAXOUT, tol,
                                         INNER_MAXIT, cb=cb)                         # counting run (untimed)
                        U = assemble_picard(sc, r, T, rho_cv)

                        def run(_ct=comps[meth]["t"]):
                            return picard(sc, rho_cv, Fs, T0, h, _ct, tol, PICARD_MAXOUT, tol, INNER_MAXIT)
                    else:
                        U, info = newton5(RG, S.u, r, h, lin5, ap5, tol, NEWTON_MAXOUT, tol, INNER_MAXIT, INNER_WALL)

                        def run():
                            return newton5(RG, S.u, r, h, lin5, ap5, tol, NEWTON_MAXOUT, tol, INNER_MAXIT, INNER_WALL)
                    t0 = time.perf_counter()
                    out, i_w = run()                                                 # warm-up (excluded)
                    out = jax.block_until_ready(out)
                    warm_s = time.perf_counter() - t0
                    walls = []
                    for _ in range(NTIMED):
                        t1 = time.perf_counter()
                        out, i_t = run()
                        out = jax.block_until_ready(out)
                        walls.append((time.perf_counter() - t1) * 1e3)
                    Ut = out if meth == "newton5" else assemble_picard(sc, r, out, rho_cv)
                    count_vs_timed = _f(_norm(_sub(Ut, U))) / _f(_norm(U))
                except Exception as ex:
                    if E.classify(ex) != "OOM":
                        raise
                    record(e, {"status": "OOM"}, {"error": E.short_error(ex), "h": h}, ctx)
                    continue
                met = metrics(U, Uref, dtf, own_ref=refs[meth])
                met["K_est"] = met["over_dtf"] / tol            # Addendum 1 (2): ||U_tol-U_ref|| / (tol ||dt f(u)||)
                met["K_est_E"] = met["over_dtf_E"] / tol        # same on the energy row alone
                w = np.asarray(walls)
                st = "ok" if info["status"] == "converged" else info["status"]
                row = {"status": st, "outer_its": info["outer_done"], "inner_its": info["hist"]["inner_its"],
                       "total_inner_its": int(sum(info["hist"]["inner_its"])), "F_final_rel": info["F_final_rel"],
                       "F_over_F0": info["hist"]["F_over_F0"], "F0": info["F0"],
                       "inner_status": info["hist"].get("inner_status"),
                       "wall_ms_mean": float(w.mean()), "wall_ms_std": float(w.std()), "wall_ms_min": float(w.min()),
                       "wall_ms_all": w.tolist(), "n_timed": int(w.size), "warmup_s": warm_s,
                       "t_f_ms": t_f, "wall_over_t_f": float(w.mean()) / t_f,
                       "timed_outer_its": i_t["outer_done"], "count_vs_timed_U_rel_diff": count_vs_timed,
                       "metrics": met, "ref": refsum}
                record(e, row, {"h": h, "h_RK3": S.h_rk3, "tol_outer": tol, "tol_inner": tol,
                                "convention": ("outer ||F(x_k)||/||F(x_0)|| <= tol; inner %s" % {
                                    "picard_cg": "jax cg tol=tol atol=0 (recursive residual <= tol*||b||), "
                                                 "maxiter 3000",
                                    "picard_cg_jacobi": "jax cg, M v = v/diag(A_P(T_k)), tol=tol atol=0 (stop on the "
                                                        "recursive UNpreconditioned residual <= tol*||b||), "
                                                        "maxiter 3000",
                                    "newton5": "E2 GMRES(30) true residual ||b-Ad||/||b|| <= tol at a cycle end, "
                                               "maxiter 3000"}[meth]),
                                "jacobi_diag_probe_max_rel_diff": jac_checks[m],
                                "population": "all cells", "f_for_dtf": "f_C (full f, lane limiters, heater on "
                                                                          "heater states), the f timed by t_f",
                                "picard_compile_s": comps.get("compile_s")}, ctx)
                print("   x%d %s tol %.0e: outer %d inner %d rel_all %.2e over_dtf %.2e K_est %.2e wall %.1f ms "
                      "(%.1f t_f)" % (m, meth, tol, info["outer_done"], row["total_inner_its"], met["rel_all"],
                                      met["over_dtf"], met["K_est"], row["wall_ms_mean"], row["wall_over_t_f"]),
                      flush=True)
                del U, out
                gc.collect()
        del refs, Uref, r, rhsE, dtf
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    a = ap.parse_args()
    groups = {g: (p, ents) for g, p, ents in P.plan()}
    params, ents = groups[a.group]
    t0 = time.perf_counter()
    try:
        run_group(a.group, params, ents)
    except Exception:
        print("== STV group %s raised:\n%s" % (a.group, traceback.format_exc()), flush=True)
        progress("%s worker raised: %s" % (a.group, traceback.format_exc().strip().splitlines()[-1]))
        raise
    print("== STV group %s done in %.1f s, peak %s GB" % (a.group, time.perf_counter() - t0, MK._peak_GB()),
          flush=True)


if __name__ == "__main__":
    main()
