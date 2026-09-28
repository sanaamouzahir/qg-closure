"""E4 COPY of E2's m_linalg.py (experiments/cost_step_count_run_stats/code/m_linalg.py, sha256
6872c651fc83afb237af8c86418b89b818bee590eb1a90281a3193f5d7d518e4), used unchanged in method for the L4/L7 E2-measurement
rows (M4, M5, M6).  E4 edits (only these): imports e4_common / e4_results instead of e2_common / e2_results (so
the E4 State class and the E4 results store are used; E2's store is never written); entry ids carry the launch
prefix (LAUNCH, set from the group's params in run_group); the M4a lookup uses that prefix; run_group dispatches
only M4a/M4b/M4c/M5/M6 (M7/M8/M5val/route-comparison groups are not planned in E4).  E2 docstring follows.

E2 measurements M4-M8 (sub-agent 3): eigenvalue estimates, GMRES counts, Newton, vector ops / GMRES overhead.

run_group(group, entries, ctx) is called by e2_worker.py in a fresh process (decision 8).  Imports jax ->
Slurm only.  Every entry handed in is recorded (e2_results.record_entry) immediately after it is measured.

Operators (spec M2/M4-M7): the M2 linearization e2_common.linearize_op(R.f, u) of State.residual(term_set,
lane limiters); on OOM of the linearization the fresh-JVP route e2_common.jvp_op (extra["operator_mode"] =
"jvp_fallback").  J(v) below is that apply; the M5/M6 operators are composed from J with jitted axpys:
  M5 a: v - (h/4) J_G v      b: (25/12) v - h J_G v      c: T4(B) v, B = -h J_G, Horner:
        w = v; w = v + B w/4; w = v + B w/3; w = v + B w/2; w = v + B w   (4 J_G applications per product)
  M6 am4: v - (3/8) h f' v   bdf4: v - (12/25) h f' v
h = h_mult * h_RK3 (State.h_rk3, from the state's own meta).  GMRES: e2_krylov.gmres, restart 30,
tol 1e-12, 3000 its, 30 min, x0 = 0.  Random vectors: e2_common.random_unit with the recorded seeds below.
"""
import gc
import inspect
import json
import time
import traceback

import numpy as np

import e4_common as E  # enables x64 first (imports e2_common read-only)
import jax
import jax.numpy as jnp

import e2_krylov as K   # E2 kernels, read-only import (e4_common put E2 code on sys.path)
import e4_results as RS

GB = 1e9
SEEDS = {"M4a": 4101, "M4b": 4102, "M4c": 4103, "rhs_rand": 5101, "M8": 8101}
GM_RESTART, GM_TOL, GM_MAXIT, GM_WALL = 30, 1e-12, 3000, 1800.0
POWER_RTOL, POWER_MAXIT = 1e-3, 300
ARNOLDI_KS = (40, 60)
MOVED_RTOL = 1e-3            # a 60-step Ritz value "moved" if min_j |theta60 - theta40_j| / |theta60| > 1e-3
NEWTON_MAXIT, NEWTON_TOLS = 20, (1e-8, 1e-12)
M8_ITS = 300                 # fixed iteration count per restart (15 / 10 / 6 full cycles at r = 20 / 30 / 50)
M8_DIAG_MAX = 1.0e3          # cheap operator A = I + diag(d), d ~ U(0, 1e3), tol 0 (unreachable)

_axpby = jax.jit(lambda a, x, c, y: a * x + c * y)
_sub = jax.jit(lambda x, y: x - y)
_norm = jax.jit(lambda x: jnp.sqrt(jnp.vdot(x, x)))


def _py(x):
    """json-safe conversion of numpy scalars / arrays / complex."""
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (complex, np.complexfloating)):
        return [float(np.real(x)), float(np.imag(x))]
    if isinstance(x, np.ndarray):
        return _py(x.tolist())
    return x


def _f(x):
    return float(np.asarray(x))


def _peak_GB():
    p = E.peak_bytes()
    return None if p is None else p / GB


def _record(entry, row, extra):
    row = dict(row)
    extra = _py(extra)
    if "count_detail" in row:
        row["count_detail"] = _py(row["count_detail"])
    RS.record_entry(entry, row, extra)
    print("   recorded %s  status=%s  count=%s  mean_ms=%s" % (entry["entry_id"], row.get("status"),
                                                              row.get("count"), row.get("mean_ms")), flush=True)


def _record_rest(entries, status, extra):
    """Record every not-yet-recorded entry of this group with one status (deterministic failures only)."""
    ids = RS.recorded_ids()
    for e in entries:
        if not RS.is_recorded_fast(e["entry_id"], ids):
            _record(e, {"status": status}, extra)


def _find(d, key):
    """First value of `key` anywhere in a nested dict (the state meta layout is the state builder's)."""
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = _find(v, key)
            if r is not None:
                return r
    return None


def formula_rates(S):
    q = S.meta.get("quantities", S.meta)   # E4 states: same state.json layout as E2 (e4_states.py)
    ld, la = _find(q, "lambda_diff"), _find(q, "lambda_ac")
    return (None if ld is None else float(ld)), (None if la is None else float(la))


LAUNCH = None  # E4: launch prefix of the entry ids (L4 | L7), set by run_group from params["launch"]
ROUTE = None   # supervisor edit 2026-09-26: "jvp" forces the fresh-JVP route (route-comparison groups M4bJ/M4cJ/M6J)


def build_J(S, term_set, limiters):
    """(R, y = f(u), J, info) on the lane residual: e2_common.linearize_op plus one probe application (random
    unit vector; compiles the apply, so an OOM in the linearization OR in its first application is caught);
    on OOM the fresh-JVP route e2_common.jvp_op (spec M2 fallback, info["operator_mode"] = "jvp_fallback").
    info["apply_compile_s"] = wall of the probe application (compile + first run)."""
    R = S.residual(term_set, limiters)
    info = {"term_set": term_set, "limiters": limiters, "heater_in_f": bool(R.heater)}
    probe = E.random_unit(S.u.shape, 999)
    t0 = time.perf_counter()
    oom = None
    try:
        if ROUTE == "jvp":
            raise RuntimeError("E2_FORCED_JVP_ROUTE")
        out = E.linearize_op(R.f, S.u)
        y, apply = jax.block_until_ready(out[0]), out[1]
        info["linearize_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        w = jax.block_until_ready(apply(probe))
        info["apply_compile_s"] = time.perf_counter() - t1
        info["operator_mode"] = "linearize"
    except Exception as e:
        st = E.classify(e)
        if st != "OOM" and "E2_FORCED_JVP_ROUTE" not in str(e):
            raise
        oom = E.short_error(e)
    if oom is not None:                       # outside the except block: the traceback (and its buffers) is gone
        out = y = apply = w = None
        gc.collect()
        info["linearize_error"] = oom
        info["operator_mode"] = "jvp_forced" if ROUTE == "jvp" else "jvp_fallback"
        y = jax.block_until_ready(jax.jit(R.f)(S.u))
        apply = E.jvp_op(R.f, S.u)
        info["linearize_s"] = None
        t1 = time.perf_counter()
        w = jax.block_until_ready(apply(probe))
        info["apply_compile_s"] = time.perf_counter() - t1
    assert w.dtype == jnp.float64 and w.shape == S.u.shape, (w.dtype, w.shape)
    info["probe_finite"] = E.finite(w)
    del w, probe
    assert y.dtype == jnp.float64 and y.shape == S.u.shape, (y.dtype, y.shape)
    info["f_finite"] = E.finite(y)
    info["f_norm"] = _f(_norm(y))
    info["peak_GB_after_build"] = _peak_GB()
    if term_set == "C" and limiters == S.lane_limiters:
        try:
            info["f_ref_rel_l2"] = S.check_f_ref(R, y)      # continuity guard vs the state builder's saved f
        except Exception as e:
            info["f_ref_rel_l2_error"] = E.short_error(e)
    return R, y, apply, info


def make_op(kind, J):
    """Linear operator (v, h) -> A v for the M5/M6 kinds; returns (op(v, h), J applications per product)."""
    if kind == "a":
        return (lambda v, h: _axpby(1.0, v, -0.25 * h, J(v))), 1
    if kind == "b":
        return (lambda v, h: _axpby(25.0 / 12.0, v, -h, J(v))), 1
    if kind == "c":
        def t4(v, h):
            w = v
            for k in (4.0, 3.0, 2.0, 1.0):          # w = v + B w / k,  B = -h J
                w = _axpby(1.0, v, -h / k, J(w))
            return w
        return t4, 4
    if kind == "am4":
        return (lambda v, h: _axpby(1.0, v, -0.375 * h, J(v))), 1
    if kind == "bdf4":
        return (lambda v, h: _axpby(1.0, v, -0.48 * h, J(v))), 1
    raise ValueError(kind)


def _m4a_lambda(S_state, grid, lim):
    """|lambda_max(J_G)| from an already-recorded M4a power entry of the same state/grid (for ratios), else None."""
    try:
        e = RS.load_entry("%s|M4|%s|%d|G|%s|power_JG|-" % (LAUNCH, S_state, grid, lim))
        if e and e["row"]["status"] == "ok":
            return float(e["row"]["count_detail"]["abs"])
    except Exception:
        pass
    return None


# ----------------------------------------------------------------------------------------------------------
# M4
# ----------------------------------------------------------------------------------------------------------
def run_m4a(group, entries, S, lim):
    R, y, J, info = build_J(S, "G", lim)
    ld, la = formula_rates(S)
    v0 = E.random_unit(S.u.shape, SEEDS["M4a"])
    info["compile_s"] = info["apply_compile_s"]     # compiled by build_J's probe, outside the timed iteration
    p = K.power_iteration(J, v0, rtol=POWER_RTOL, maxit=POWER_MAXIT)
    lam = complex(p.get("lambda_re", np.nan), p.get("lambda_im", np.nan))
    st = p["status"]
    base = {"operator": info, "seed": SEEDS["M4a"], "lambda_diff": ld, "lambda_ac": la, "h_RK3": S.h_rk3,
            "t": S.t, "power": p, "peak_GB": _peak_GB()}
    ratio = (abs(lam) / ld) if ld else None
    for e in entries:
        if e["variant"] == "power_JG":
            _record(e, {"status": st, "count": p["its"], "compile_s": info["compile_s"],
                        "peak_mem_GB": _peak_GB(), "mean_ms": p["wall_s"] * 1e3 / max(p["applications"], 1),
                        "count_detail": {"lambda_re": lam.real, "lambda_im": lam.imag, "abs": abs(lam),
                                         "rel_change_last": p["rel_change_last"], "rq_last": p["rq"],
                                         "norm_est_last": p["norm_est"],
                                         "ratio_abs_over_lambda_diff": ratio}},
                    dict(base, note="mean_ms = power-iteration wall per J_G application (ms)"))
    for e in entries:
        if e["variant"] == "zL":
            h = float(e["h_mult"]) * S.h_rk3
            z = h * lam
            _record(e, {"status": st, "count_detail": {"h": h, "z_re": z.real, "z_im": z.imag, "z_abs": abs(z),
                                                       "ratio_absJG_over_lambda_diff": ratio}},
                    {"h": h, "h_mult": e["h_mult"], "h_RK3": S.h_rk3, "lambda": [lam.real, lam.imag],
                     "lambda_diff": ld, "lambda_ac": la, "z_L_raw": h * abs(lam),
                     "note": "z_L column left to e2_assemble.py; z_L_raw = h*|lambda_max(J_G)|"})


def run_m4bc(group, entries, S, lim, ts):
    tag = "JE" if ts == "E" else "JC"
    zvar = "zN" if ts == "E" else "zC"
    R, y, J, info = build_J(S, ts, lim)
    ld, la = formula_rates(S)
    seed = SEEDS["M4b" if ts == "E" else "M4c"]
    v0 = E.random_unit(S.u.shape, seed)
    info["compile_s"] = info["apply_compile_s"]
    kmax = max(ARNOLDI_KS)
    # supervisor edit 2026-09-26: at 128^3 the linearization residuals (~30 GB) + the 61-vector basis + the
    # re-orthogonalisation Gram copy (4.78 GiB) exceed the L40S (chain jobs 23987176/23987253, OOM in
    # jit(_gram_impl)).  On an OOM inside Arnoldi the linearization is dropped and the run is repeated on the
    # fresh-JVP route (same start vector); recorded as operator_mode = "jvp_fallback_arnoldi_oom".
    global ROUTE
    oom = None
    try:
        H, ainfo = K.arnoldi(J, v0, kmax)
    except Exception as ex:
        if E.classify(ex) != "OOM":
            raise
        oom = E.short_error(ex)
    if oom is not None:
        R = y = J = None
        gc.collect()
        E.free_memory()
        ROUTE, prev = "jvp", ROUTE
        R, y, J, info2 = build_J(S, ts, lim)
        ROUTE = prev
        info2["operator_mode"] = "jvp_fallback_arnoldi_oom"
        info2["arnoldi_oom_on_linearize_route"] = oom
        info2["first_build"] = info
        info = info2
        info["compile_s"] = info["apply_compile_s"]
        H, ainfo = K.arnoldi(J, v0, kmax)
    st = "nonfinite" if ainfo["nonfinite"] else "ok"
    steps = ainfo["steps"]
    ritzs = {k: (K.ritz(H, k) if steps >= k else None) for k in ARNOLDI_KS}
    lamJG = _m4a_lambda(S.state, S.grid, lim)
    top60 = None
    for k in ARNOLDI_KS:
        e = [x for x in entries if x["variant"] == "arnoldi_%s_%d" % (tag, k)]
        if not e:
            continue
        rv = ritzs[k]
        if rv is None:
            _record(e[0], {"status": st if st != "ok" else "error:arnoldi:breakdown_before_k", "count": steps},
                    {"arnoldi": ainfo, "operator": info})
            continue
        top = K.top_by_abs(rv, 10)
        cd = {"top10": [[t.real, t.imag] for t in top]}
        ex = {"all_ritz": [[t.real, t.imag] for t in rv], "H_fro": float(np.linalg.norm(H[:k + 1, :k])),
              "H_subdiag_min": float(np.min(np.abs(np.diag(H[1:k + 1, :k])))),
              "H_subdiag_last": float(abs(H[k, k - 1])), "arnoldi": ainfo, "operator": info, "seed": seed,
              "lambda_diff": ld, "lambda_ac": la, "h_RK3": S.h_rk3, "t": S.t,
              "note": "k-step Ritz values = eig(H[:k,:k]) of ONE %d-step Arnoldi run (same start vector)" % kmax}
        if k == kmax and ritzs[min(ARNOLDI_KS)] is not None:
            r40 = ritzs[min(ARNOLDI_KS)]
            dist = [float(np.min(np.abs(r40 - t)) / max(abs(t), 1e-300)) for t in top]
            cd["rel_dist_vs_40"] = dist
            cd["moved_vs_40"] = [d > MOVED_RTOL for d in dist]
            cd["moved_threshold_rel"] = MOVED_RTOL
            top60 = top
        _record(e[0], {"status": st, "count": k, "compile_s": info["compile_s"], "peak_mem_GB": _peak_GB(),
                       "mean_ms": ainfo["wall_s"] * 1e3 / max(ainfo["applications"], 1), "count_detail": cd},
                dict(ex, mean_ms_note="Arnoldi wall per operator application (ms), 60-step run"))
    if top60 is None and ritzs[kmax] is not None:
        top60 = K.top_by_abs(ritzs[kmax], 10)
    ratios = {}
    if top60 is not None:
        amax = float(np.max(np.abs(top60)))
        ratios = {"max_abs_ritz_over_lambda_ac": amax / la if la else None,
                  "max_abs_ritz_over_lambda_diff": amax / ld if ld else None,
                  "max_abs_im_over_lambda_ac": float(np.max(np.abs(top60.imag))) / la if la else None,
                  "min_re_over_lambda_diff": float(np.min(top60.real)) / ld if ld else None,
                  "max_re_over_lambda_ac": float(np.max(top60.real)) / la if la else None,
                  "absJG_over_lambda_diff": (lamJG / ld) if (lamJG and ld) else None}
    for e in entries:
        if e["variant"] != zvar:
            continue
        h = float(e["h_mult"]) * S.h_rk3
        if top60 is None:
            _record(e, {"status": st if st != "ok" else "error:arnoldi:breakdown_before_k"}, {"h": h})
            continue
        z = h * top60
        _record(e, {"status": st, "count_detail": {"h": h, "z10": [[t.real, t.imag] for t in z],
                                                   "z_abs_max": float(np.max(np.abs(z))), "ratios": ratios}},
                {"h": h, "h_mult": e["h_mult"], "h_RK3": S.h_rk3, "ritz60_top10": [[t.real, t.imag] for t in top60],
                 "lambda_diff": ld, "lambda_ac": la, "lambda_max_JG_from_M4a": lamJG,
                 "z_L_raw": float(np.max(np.abs(z))),
                 "note": "z from the 60-step Ritz values; z_L column left to e2_assemble.py"})


# ----------------------------------------------------------------------------------------------------------
# M5 / M6 (and M5val)
# ----------------------------------------------------------------------------------------------------------
def _solve_row(rec, napp_J_per_product, peak):
    its = rec["its"]
    cd = {"its_1e-6": rec["its_1e-6"], "its_1e-8": rec["its_1e-8"], "its_1e-10": rec["its_1e-10"],
          "its_1e-12": rec["its_1e-12"], "its_converged": rec["its_converged"],
          "n_operator_applications": rec["n_operator_applications"],
          "n_jvp_or_JG_applications": rec["n_operator_applications"] * napp_J_per_product,
          "total_wall_s": rec["total_wall_s"], "true_final_residual": rec["true_final_residual"],
          "restarts": rec["restarts"], "residual_reached": rec["residual_reached"]}
    count = rec["its_converged"] if rec["status"] == "ok" else its
    return {"status": rec["status"], "mean_ms": rec["wall_per_iteration_ms"], "count": count,
            "compile_s": rec["warmup_s"], "peak_mem_GB": peak, "count_detail": cd}


def _solve_extra(rec, h, S, info, bdesc, lamJG):
    mono, worst = K.history_monotone_within_cycles(rec)
    tr = rec["true_residuals"]
    gaps = [[t[0], t[1], t[2], (t[1] / t[2]) if (t[2] not in (None, 0.0)) else None] for t in tr[1:]]
    return {"h": h, "h_RK3": S.h_rk3, "t": S.t, "lambda_max_JG_from_M4a": lamJG,
            "z_L_raw": (h * lamJG) if lamJG else None, "rhs": bdesc, "operator": info,
            "gmres": {k: v for k, v in rec.items()}, "history_monotone_within_cycles": mono,
            "history_worst_rel_increase": worst, "true_vs_estimate_at_cycle_ends": gaps,
            "note": "mean_ms = total GMRES wall / iterations (ms), compile_s = warm-up (1 product + kernels)"}


def run_m56(group, entries, S, lim, ts, validate=False):
    p = group["params"]
    opk = p.get("op", "a")
    rhs = p.get("rhs", "hf")
    R, y, J, info = build_J(S, ts, lim)
    op, napp = make_op(opk, J)
    info["op"], info["J_applications_per_product"] = opk, napp
    lamJG = _m4a_lambda(S.state, S.grid, lim)
    for e in sorted(entries, key=lambda x: float(x["h_mult"])):
        h = float(e["h_mult"]) * S.h_rk3
        hj = jnp.asarray(h, dtype=jnp.float64)
        if rhs == "hf":
            b = _axpby(0.0, y, h, y)
            bdesc = {"kind": "h f_%s(u)" % ts, "heater_in_f": info["heater_in_f"]}
        else:
            b = E.random_unit(S.u.shape, SEEDS["rhs_rand"])
            bdesc = {"kind": "random unit-norm", "seed": SEEDS["rhs_rand"]}
        assert b.dtype == jnp.float64
        A = (lambda v, _h=hj: op(v, _h))
        try:
            x, rec = K.gmres(A, b, restart=GM_RESTART, tol=GM_TOL, maxiter=GM_MAXIT, wall_limit_s=GM_WALL)
        except Exception as ex:
            st = E.classify(ex)
            if st != "OOM":
                raise
            _record(e, {"status": "OOM"}, {"error": E.short_error(ex), "h": h, "operator": info})
            continue
        row = _solve_row(rec, napp, _peak_GB())
        extra = _solve_extra(rec, h, S, info, bdesc, lamJG)
        if validate:
            extra["jax_scipy_validation"] = _validate_jax_scipy(A, b, x, rec)
            row["count_detail"]["jax_scipy_rel_l2_diff"] = extra["jax_scipy_validation"].get("rel_l2_diff")
            row["count_detail"]["jax_scipy_true_residual"] = extra["jax_scipy_validation"].get("true_residual")
        _record(e, row, extra)
        del x, b
        gc.collect()


def _validate_jax_scipy(A, b, x, rec):
    """Decision 9: our GMRES vs jax.scipy.sparse.linalg.gmres (restart 30, solve_method='incremental', the tightest
    tolerance of its signature: rtol/tol = 1e-12 = our tol, atol = 0), signature pinned (L012)."""
    out = {}
    try:
        jg = jax.scipy.sparse.linalg.gmres
        sig = inspect.signature(jg)
        out["signature"] = str(sig)
        out["jax_version"] = jax.__version__
        prm = sig.parameters
        kw = {}
        if "rtol" in prm:
            kw["rtol"] = GM_TOL
        elif "tol" in prm:
            kw["tol"] = GM_TOL
        if "atol" in prm:
            kw["atol"] = 0.0
        kw.update(restart=GM_RESTART, maxiter=GM_MAXIT // GM_RESTART, solve_method="incremental")
        out["kwargs"] = {k: v for k, v in kw.items()}
        t0 = time.perf_counter()
        xj, info = jg(A, b, **kw)
        xj = jax.block_until_ready(xj)
        out["wall_s_incl_compile"] = time.perf_counter() - t0
        out["info"] = None if info is None else _py(np.asarray(info))
        bn = _f(_norm(b))
        out["true_residual"] = _f(_norm(_sub(b, A(xj)))) / bn
        out["ours_true_residual_recomputed"] = _f(_norm(_sub(b, A(x)))) / bn
        out["ours_true_residual_recorded"] = rec["true_final_residual"]
        out["rel_l2_diff"] = _f(_norm(_sub(xj, x))) / _f(_norm(xj))
        out["finite"] = E.finite(xj)
    except Exception as ex:
        out["error"] = E.short_error(ex)
        out["traceback"] = traceback.format_exc()[-1500:]
    return out


# ----------------------------------------------------------------------------------------------------------
# M7 Newton
# ----------------------------------------------------------------------------------------------------------
def run_m7(group, entries, S, lim):
    e = entries[0]
    hm = float(group["params"].get("h_mult", e["h_mult"]))
    h = hm * S.h_rk3
    u = S.u
    R = S.residual("G", lim)
    info = {"term_set": "G", "limiters": lim, "h": h, "h_mult": hm}

    # Re-linearization at every Newton iterate.  e2_common.linearize_op re-traces jax.linearize per call and the
    # returned f_lin carries a NEW linear function object, so its jitted apply recompiles at every iterate
    # (dev job 23956892, 64^3: ~39 s of each ~40 s inner GMRES was compilation).  M7 therefore jits the
    # linearization itself: lin_j = jax.jit(lambda y: jax.linearize(R.f, y)) -- same jax.linearize of the same f,
    # compiled once; every call returns f_lin with the cached output structure, so the jitted apply
    # (f_lin passed as an argument, the linearize_op pattern) compiles once too.  The warm-up checks it against
    # e2_common.linearize_op at y0 = u (independent object, rel-l2 recorded in extra["check_vs_linearize_op"]).
    lin_j = jax.jit(lambda yy: jax.linearize(R.f, yy))
    ap_j = jax.jit(lambda fl, v: fl(v))
    jv_j = jax.jit(lambda uu, v: jax.jvp(R.f, (uu,), (v,))[1])      # OOM fallback, compiled once
    f_j = jax.jit(R.f)

    def lin(yk):
        oom = False
        try:
            yv, fl = lin_j(yk)
            return jax.block_until_ready(yv), (lambda v, _fl=fl: ap_j(_fl, v)), "linearize_jit"
        except Exception as ex:
            if E.classify(ex) != "OOM":
                raise
            oom = True
        if oom:                                        # outside the except block (traceback released)
            gc.collect()
            return jax.block_until_ready(f_j(yk)), (lambda v, _y=yk: jv_j(_y, v)), "jvp_fallback"

    # warm-up (compile): linearize at u, one operator product, GMRES kernels -> excluded from the total wall
    t0 = time.perf_counter()
    Gu, J, mode = lin(u)
    A0 = (lambda v: _axpby(1.0, v, -0.25 * h, J(v)))
    _ = K.gmres(A0, Gu, restart=GM_RESTART, tol=GM_TOL, maxiter=1, warmup=True)
    compile_s = time.perf_counter() - t0
    info["operator_mode"] = mode
    try:                                               # independent-object check (L008) of the jitted linearization
        pv = E.random_unit(u.shape, 998)
        y_ref, ap_ref, _fl_ref = E.linearize_op(R.f, u)
        wa, wb = J(pv), ap_ref(pv)
        info["check_vs_linearize_op"] = {"f_rel_l2": _f(_norm(_sub(Gu, y_ref))) / _f(_norm(y_ref)),
                                         "apply_rel_l2": _f(_norm(_sub(wa, wb))) / _f(_norm(wb))}
        del y_ref, ap_ref, _fl_ref, wa, wb, pv
    except Exception as ex:
        info["check_vs_linearize_op"] = {"error": E.short_error(ex)}
    gc.collect()
    r = _axpby(1.0, u, 0.25 * h, Gu)                     # r = u + h/4 G(u)
    rn = _f(_norm(r))
    del J, A0
    gc.collect()
    t0 = time.perf_counter()
    yk = u
    y1 = None
    hist = {"F_over_F0": [], "F_over_r": [], "delta_over_y": [], "gmres": [], "linearize_s": [], "modes": []}
    F0n = None
    its_to = {t: None for t in NEWTON_TOLS}
    total_gm = 0
    status = None
    k = 0
    while True:
        tl = time.perf_counter()                       # G re-linearized at every iterate, incl. y0 = u (timed)
        Gy, Jy, mode_k = lin(yk)
        hist["linearize_s"].append(time.perf_counter() - tl)
        hist["modes"].append(mode_k)
        F = _sub(_axpby(1.0, yk, -0.25 * h, Gy), r)        # F(y) = y - h/4 G(y) - r
        Fn = _f(_norm(F))
        if F0n is None:
            F0n = Fn
        rel = Fn / F0n if F0n > 0 else 0.0
        hist["F_over_F0"].append(rel)
        hist["F_over_r"].append(Fn / rn)
        if not np.isfinite(Fn):
            status = "nonfinite"
            break
        for t in NEWTON_TOLS:
            if its_to[t] is None and rel <= t:
                its_to[t] = k
        if rel <= min(NEWTON_TOLS):
            status = "ok"
            break
        if k >= NEWTON_MAXIT:
            status = "not_converged"
            break
        Ak = (lambda v, _J=Jy: _axpby(1.0, v, -0.25 * h, _J(v)))
        mF = _axpby(-1.0, F, 0.0, F)
        delta, rec = K.gmres(Ak, mF, restart=GM_RESTART, tol=GM_TOL, maxiter=GM_MAXIT, wall_limit_s=GM_WALL,
                             warmup=False)
        total_gm += rec["its"]
        hist["gmres"].append({kk: rec[kk] for kk in ("status", "its", "its_1e-12", "true_final_residual",
                                                     "total_wall_s", "n_operator_applications", "restarts")})
        yk = _axpby(1.0, yk, 1.0, delta)
        hist["delta_over_y"].append(_f(_norm(delta)) / _f(_norm(yk)))
        k += 1
        if k == 1:
            y1 = yk
        del delta, mF, F, Ak
        Jy = Gy = None
        gc.collect()
        if rec["status"] == "nonfinite":
            status = "nonfinite"
            break
    wall = time.perf_counter() - t0
    ystar = yk
    one = {}
    if y1 is not None and status != "nonfinite":
        d1 = _f(_norm(_sub(y1, ystar)))
        one = {"one_step_rel_err": d1 / max(_f(_norm(_sub(ystar, u))), 1e-300),
               "one_step_rel_err_vs_ystar": d1 / _f(_norm(ystar)),
               "ystar_minus_u_over_u": _f(_norm(_sub(ystar, u))) / _f(_norm(u))}
    cd = {"newton_its_1e-8": its_to[1e-8], "newton_its_1e-12": its_to[1e-12], "total_gmres_its": total_gm,
          "newton_its_done": k, "F_reached": hist["F_over_F0"][-1]}
    cd.update(one)
    _record(e, {"status": status, "mean_ms": wall * 1e3, "count": its_to[1e-12] if status == "ok" else k,
                "compile_s": compile_s, "peak_mem_GB": _peak_GB(), "count_detail": cd},
            {"info": info, "histories": hist, "r_norm": rn, "F0_norm": F0n, "h_RK3": S.h_rk3, "t": S.t,
             "note": ("y0 = u; F(y) = y - h/4 G(y) - r, r = u + h/4 G(u); G re-linearized at every iterate; "
                      "inner GMRES restart 30 tol 1e-12; mean_ms = total wall after the warm-up (ms); "
                      "one_step_rel_err = ||y1-y*||/||y*-u||, y* = last iterate")})


# ----------------------------------------------------------------------------------------------------------
# M8
# ----------------------------------------------------------------------------------------------------------
def _m8_vectors(S):
    x = S.u
    ys = [E.random_unit(x.shape, SEEDS["M8"] + i) for i in range(4)]
    d = M8_DIAG_MAX * jax.random.uniform(jax.random.PRNGKey(SEEDS["M8"] + 10), x.shape, dtype=jnp.float64)
    for a in [x, d] + ys:
        assert a.dtype == jnp.float64
    return x, ys, d


_cheap = jax.jit(lambda d, v: v + d * v)


def run_m8vec(group, entries, S):
    x, ys, d = _m8_vectors(S)
    a = jnp.asarray(0.7, dtype=jnp.float64)
    cs = [jnp.asarray(c, dtype=jnp.float64) for c in (0.1, 0.2, 0.3, 0.4)]
    fns = {"axpy": (lambda a_, x_, y_: a_ * x_ + y_, (a, x, ys[0])),
           "dot": (lambda x_, y_: jnp.vdot(x_, y_), (x, ys[0])),
           "norm": (lambda x_: jnp.sqrt(jnp.vdot(x_, x_)), (x,)),
           "lincomb4": (lambda c0, c1, c2, c3, x0, x1, x2, x3: c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3,
                        (*cs, x, ys[1], ys[2], ys[3])),
           "cheap_operator": (lambda d_, v_: v_ + d_ * v_, (d, ys[0]))}
    for e in entries:
        fn, args = fns[e["variant"]]
        row, _ = E.time_jitted(fn, args)
        _record(e, {k: row.get(k) for k in ("status", "mean_ms", "std_ms", "min_ms", "compile_s", "peak_mem_GB")},
                {"timing": row, "n": int(np.prod(x.shape)), "shape": list(x.shape), "seeds": SEEDS["M8"],
                 "note": "norm = sqrt(vdot(x,x)) (the GMRES kernel's norm); cheap_operator = v + d*v"})


def run_m8gm(group, entries, S):
    e = entries[0]
    m = int(group["params"]["restart"])
    x, ys, d = _m8_vectors(S)
    trow, _ = E.time_jitted(lambda d_, v_: v_ + d_ * v_, (d, ys[0]), xla=False)
    t_op_ms = trow["mean_ms"]
    A = (lambda v: _cheap(d, v))
    b = ys[0]
    _, rec = K.gmres(A, b, restart=m, tol=0.0, maxiter=M8_ITS, wall_limit_s=1e9)
    its = rec["its"]
    ok = (its == M8_ITS and rec["status"] in ("not_converged", "ok"))
    over = (rec["total_wall_s"] * 1e3 - its * t_op_ms) / its
    over_apps = (rec["total_wall_s"] * 1e3 - rec["n_operator_applications"] * t_op_ms) / its
    _record(e, {"status": "ok" if ok else (rec["status"] or "error:m8:unknown"), "mean_ms": over, "count": its,
                "compile_s": rec["warmup_s"], "peak_mem_GB": _peak_GB(),
                "count_detail": {"restart": m, "cycles": rec["cycles"], "gmres_wall_s": rec["total_wall_s"],
                                 "cheap_operator_ms": t_op_ms, "n_operator_applications": rec["n_operator_applications"],
                                 "overhead_ms_per_it_subtracting_all_applications": over_apps}},
            {"gmres": rec, "cheap_timing": trow, "diag": "d ~ U(0, %g), seed %d" % (M8_DIAG_MAX, SEEDS["M8"] + 10),
             "note": ("tol 0 (unreachable): exactly %d iterations = full cycles; mean_ms = (GMRES wall - its * "
                      "cheap-operator mean time)/its; the cycle-end residual applications (one per cycle) are "
                      "inside the overhead in mean_ms, subtracted in the _all_applications variant") % M8_ITS})


# ----------------------------------------------------------------------------------------------------------
def run_group(group, entries, ctx):
    gid = group["gid"]
    kind = gid.split("|")[0]
    p = group["params"]
    global ROUTE, LAUNCH
    ROUTE = p.get("route")
    LAUNCH = p["launch"]
    if kind in ("M4bJ", "M4cJ", "M6J"):       # route comparison: same protocol, forced jvp route
        assert ROUTE == "jvp"
        kind = kind[:-1]
    print("== m_linalg %s: %d entries  (%s)" % (gid, len(entries), [x["entry_id"] for x in entries]), flush=True)
    S = E.State(p["state"], p["grid"])
    lim = p.get("limiters", S.lane_limiters)
    if lim in (None, "-"):
        lim = S.lane_limiters
    t0 = time.perf_counter()
    try:
        if kind == "M4a":
            run_m4a(group, entries, S, lim)
        elif kind == "M4b":
            run_m4bc(group, entries, S, lim, "E")
        elif kind == "M4c":
            run_m4bc(group, entries, S, lim, "C")
        elif kind == "M5val":
            g2 = dict(group, params=dict(p, op="a", rhs="hf"))
            run_m56(g2, entries, S, lim, "G", validate=True)
        elif kind == "M5":
            run_m56(group, entries, S, lim, "G")
        elif kind == "M6":
            run_m56(group, entries, S, lim, "C")
        elif kind == "M7":
            run_m7(group, entries, S, lim)
        elif kind == "M8vec":
            run_m8vec(group, entries, S)
        elif kind == "M8gm":
            run_m8gm(group, entries, S)
        else:
            raise KeyError(kind)
    except Exception as ex:
        st = E.classify(ex)
        print("== m_linalg %s raised (%s):\n%s" % (gid, st, traceback.format_exc()), flush=True)
        if st == "OOM":
            _record_rest(entries, "OOM", {"error": E.short_error(ex), "traceback": traceback.format_exc()[-1500:]})
        else:
            raise
    print("== m_linalg %s wall %.1f s  peak %.3f GB" % (gid, time.perf_counter() - t0, _peak_GB() or -1),
          flush=True)
