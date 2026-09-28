"""E4 measurements L1, L2, L3 (+ their checks/validations) and L6.  run_group(group, entries, ctx) is called by
e4_worker.py in a fresh process.  Imports jax -> Slurm jobs only.  Every entry is recorded the moment it is measured.

Conventions (E2 unless stated): h = h_mult * h_RK3 (state meta); RHS "hf" = h f_T(u) with T the term set of the
operator's Jacobian as in E2 (M5: f_G for conduction operators -> L1, L2; M6: f_C for full-Jacobian operators -> L3),
RHS "rand" = e2_common.random_unit(seed 5101) (E2's seed); GMRES restart 30, tol 1e-12, cap 3000 its / 30 min;
warm-up (compile) outside every timed value; J_G by its linearization (E2 M5); J_E = set E, stable-tangent WENO5-Z
(decision 4), linearize route with the jvp fallback on OOM (E2 convention, operator_mode recorded).
Real operators are solved with E2's own e2_krylov.gmres (decision 5); complex ones with e4_krylov.gmres (the
complex-capable copy).  Complex J applications = 2 real JVPs (decision 3), counted in real JVPs.
"""
import gc
import inspect
import time
import traceback

import numpy as np

import e4_common as E              # x64 first
import jax
import jax.numpy as jnp

import e2_krylov as K2             # E2 GMRES (real), read-only import
import e4_krylov as K4             # complex-capable GMRES copy + BiCGStab
import e4_ops as O
import e4_results as RS
from e4_m_linalg import build_J, _py, _peak_GB, _record, SEEDS
from e4_paths import e2_entry_path, H_MULTS

GM_RESTART, GM_TOL, GM_MAXIT, GM_WALL = 30, 1e-12, 3000, 1800.0
THR = ("its_1e-6", "its_1e-8", "its_1e-10", "its_1e-12")
L1_CHECK_TOL = 1e-12          # product-of-factors vs Horner: relative difference "at round-off"
L3_STAG_CYCLES = 3            # L3 (ii) outer: stop after 3 cycle ends without halving the best true residual
L2_TIMED = 10                 # L2: one warm-up solve then 10 timed solves
SEED_CHECK = 7101             # random vector of the L1 product check
SEED_CPLX = 7102              # imaginary part of the complex RHS of the complex-GMRES validation

_f = lambda x: float(np.asarray(x))   # noqa: E731


def _gm_cd(rec):
    return {k: rec.get(k) for k in THR + ("its", "its_converged", "cycles", "restarts", "n_operator_applications",
                                           "true_final_residual", "residual_reached", "total_wall_s",
                                           "wall_per_iteration_ms", "status", "warmup_s")}


def _gm_extra(rec):
    return {k: v for k, v in rec.items()}


def e2_row(eid):
    """The E2 entry (read-only) as {count, its_*, status, true_final_residual, ms/it} or None."""
    import json
    import os
    p = e2_entry_path(eid)
    if not os.path.exists(p):
        return None
    r = json.load(open(p))["row"]
    cd = r.get("count_detail") or {}
    out = {"entry_id": eid, "status": r.get("status"), "count": r.get("count"), "mean_ms_per_it": r.get("mean_ms"),
           "peak_mem_GB": r.get("peak_mem_GB")}
    for k in THR + ("its_converged", "true_final_residual", "n_jvp_or_JG_applications", "total_wall_s"):
        out[k] = cd.get(k)
    return out


def build_G(S, lim):
    """J_G (linearization of set G at u) + y = f_G(u).  E2 M5 recipe (build_J)."""
    R, y, J, info = build_J(S, "G", lim)
    return y, J, info


def f_C(S, lim):
    """f of set C (lane limiters, heater for H/Q1 states) at u, compared with the builder's f_C_lane.npy."""
    R = S.residual("C", lim)
    y = jax.block_until_ready(jax.jit(R.f)(S.u))
    return y, {"f_C_vs_f_ref_rel_l2": S.check_f_ref(R, y), "heater_in_f": bool(R.heater)}


# ----------------------------------------------------------------------------------------------------------
# L1: T4 by four shifted solves
# ----------------------------------------------------------------------------------------------------------
def solve_t4_factors(JGc, T4, b, h, gammas, tol=GM_TOL, counter=None):
    """x = prod (I - gamma_i h J_G)^-1 b (order gamma_1, conj g1, gamma_2, conj g2), each GMRES(30) to tol, complex.
    Returns (x (complex), per-factor recs, summary)."""
    y = O._tocplx(b)
    per = []
    t0 = time.perf_counter()
    for i, g in enumerate(gammas):
        F = O.factor_op(JGc, h, g)
        c0 = counter.snapshot().get("JG", 0) if counter else 0
        y, rec = K4.gmres(F, y, restart=GM_RESTART, tol=tol, maxiter=GM_MAXIT, wall_limit_s=GM_WALL)
        c1 = counter.snapshot().get("JG", 0) if counter else 0
        cd = _gm_cd(rec)
        cd.update(gamma=[g.real, g.imag], JG_real_applications_incl_warmup=c1 - c0,
                  JG_real_applications=2 * rec["n_operator_applications"])
        per.append(cd)
    wall = sum(p["total_wall_s"] for p in per)
    return y, per, {"wall_s_sum_of_solves": wall, "wall_s_outer_incl_warmups": time.perf_counter() - t0}


def run_l1(group, entries, S, lim):
    p = group["params"]
    rhs = p["rhs"]
    y, J, info = build_G(S, lim)
    cnt = O.Counter()
    JGc = O.cplx_apply(J, cnt)
    _x, gam, ginfo = O.t4_roots_gammas()
    for e in sorted(entries, key=lambda z: float(z["h_mult"])):
        h = float(e["h_mult"]) * S.h_rk3
        if rhs == "hf":
            b = O._axpby(0.0, y, h, y)
            bdesc = {"kind": "h f_G(u) (E2 M5 convention)"}
        else:
            b = E.random_unit(S.u.shape, SEEDS["rhs_rand"])
            bdesc = {"kind": "random unit-norm", "seed": SEEDS["rhs_rand"]}
        T4 = O.t4_op(J, h)
        try:
            x, per, summ = solve_t4_factors(JGc, T4, b, h, gam, counter=cnt)
        except Exception as ex:
            if E.classify(ex) != "OOM":
                raise
            _record(e, {"status": "OOM"}, {"error": E.short_error(ex), "h": h, "operator": info})
            continue
        bn = _f(O._norm(b))
        T4c = O.t4_op(JGc, h)
        res_c = _f(O._norm(O._sub(O._tocplx(b), T4c(x)))) / bn          # Horner T4 on the complex x
        xr = O._real(x)
        res_r = _f(O._norm(O._sub(b, T4(xr)))) / bn                     # and on Re x (the exact x is real)
        im_ratio = _f(O._norm(O._imag(x))) / max(_f(O._norm(xr)), 1e-300)
        sts = [q["status"] for q in per]
        st = "ok" if all(s == "ok" for s in sts) else next(s for s in sts if s != "ok")
        its = [q["its"] for q in per]
        tot_its = int(sum(its))
        tot_apps_c = int(sum(q["n_operator_applications"] for q in per))
        eid2 = "M5|%s|%d|G|%s|c_%s|%s" % (S.state, S.grid, lim, rhs, e["h_mult"])
        e2 = e2_row(eid2)
        cd = {"factor_its": its, "factor_its_converged": [q["its_converged"] for q in per],
              "factor_status": sts, "total_its": tot_its, "total_complex_matvecs": tot_apps_c,
              "total_JG_real_applications": 2 * tot_apps_c,
              "true_residual_T4_horner_complex_x": res_c, "true_residual_T4_horner_real_x": res_r,
              "imag_over_real_x": im_ratio, "wall_s": summ["wall_s_sum_of_solves"],
              "E2_direct_T4": e2, "z_L_note": "z_L filled by e4_assemble from the M4a power entry"}
        for k in THR:
            cd["factor_" + k] = [q[k] for q in per]
        row = {"status": st, "count": tot_its, "mean_ms": summ["wall_s_sum_of_solves"] * 1e3,
               "compile_s": per[0]["warmup_s"], "peak_mem_GB": _peak_GB(), "count_detail": cd}
        _record(e, row, {"h": h, "h_RK3": S.h_rk3, "t": S.t, "rhs": bdesc, "operator": info, "gammas": ginfo,
                         "factors": per, "summary": summ, "counter_JG_real_total_process": cnt.snapshot(),
                         "note": ("mean_ms = sum of the four GMRES walls (ms, warm-ups excluded); count = total "
                                  "iterations over the four factors; J_G applications counted as real JVPs "
                                  "(2 per complex matvec, incl. cycle-end residual applications)")})
        del x, b
        gc.collect()


def run_l1chk(group, entries, S, lim):
    """L1 'check first': scalar factorization checks + product of the four factors vs Horner T4 on a random vector."""
    xs, gam, ginfo = O.t4_roots_gammas()
    dco, dok = O.d_coefficients()
    y, J, info = build_G(S, lim)
    JGc = O.cplx_apply(J)
    v = E.random_unit(S.u.shape, SEED_CHECK)
    for e in entries:
        var = e["variant"]
        if var == "scalar_factorization":
            rels = [c["rel"] for c in ginfo["prod_vs_T4"].values()]
            ok = (abs(ginfo["sum_x"][0] + 4) < 1e-12 and abs(ginfo["prod_x"][0] - 24) < 1e-11
                  and max(rels) < 1e-14 and dok)
            _record(e, {"status": "ok", "count_detail": {"pass": bool(ok), "max_rel_prod_vs_T4": max(rels),
                                                         "sum_x": ginfo["sum_x"], "prod_x": ginfo["prod_x"],
                                                         "gamma": ginfo["gamma"], "D_exact": [str(c) for c in dco],
                                                         "D_ok": dok}},
                    {"gammas": ginfo, "criterion": "sum x = -4 (1e-12), prod x = 24 (1e-11), "
                     "|prod(1+gamma z) - T4(z)|/T4(z) < 1e-14 at z = 1.1, 5.49, 21.97, D coefficients exact"})
            continue
        h = float(e["h_mult"]) * S.h_rk3
        T4 = O.t4_op(J, h)
        tv = T4(v)
        w = O._tocplx(v)
        for g in gam:
            w = O.factor_op(JGc, h, g)(w)
        dn = _f(O._norm(tv))
        rel = _f(O._norm(O._sub(w, O._tocplx(tv)))) / dn
        imr = _f(O._norm(O._imag(w))) / dn
        ok = rel <= L1_CHECK_TOL
        _record(e, {"status": "ok", "count_detail": {"pass": bool(ok), "rel_diff_prod_vs_horner": rel,
                                                     "imag_over_norm": imr, "tol": L1_CHECK_TOL, "h": h}},
                {"operator": info, "seed": SEED_CHECK, "gammas": ginfo,
                 "note": "products (no solves): F4 F3 F2 F1 v (complex) vs T4(-h J_G) v by Horner (real)"})


def run_l1val(group, entries, S, lim):
    """Validation of the complex-capable GMRES: (i) on a real system it reproduces E2's gmres (same arithmetic path);
    (ii) on a complex factor system it agrees with jax.scipy.sparse.linalg.gmres."""
    y, J, info = build_G(S, lim)
    JGc = O.cplx_apply(J)
    _x, gam, _gi = O.t4_roots_gammas()
    for e in entries:
        h = float(e["h_mult"]) * S.h_rk3
        if e["variant"] == "gmres_complex_code_vs_e2_real":
            A = (lambda v, _h=h: O._axpby(1.0, v, -0.25 * _h, J(v)))
            b = O._axpby(0.0, y, h, y)
            x2, r2 = K2.gmres(A, b, restart=GM_RESTART, tol=GM_TOL, maxiter=GM_MAXIT, wall_limit_s=GM_WALL)
            x4, r4 = K4.gmres(A, b, restart=GM_RESTART, tol=GM_TOL, maxiter=GM_MAXIT, wall_limit_s=GM_WALL)
            d = _f(O._norm(O._sub(x2, x4))) / _f(O._norm(x2))
            same_hist = bool(np.array_equal(np.asarray(r2["history"]), np.asarray(r4["history"])))
            ok = (r2["status"] == "ok" and r4["status"] == "ok" and r2["its"] == r4["its"] and d <= 1e-12)
            _record(e, {"status": "ok", "count": r4["its"],
                        "count_detail": {"pass": bool(ok), "its_e2": r2["its"], "its_e4": r4["its"],
                                         "rel_l2_x_diff": d, "history_bitwise_equal": same_hist,
                                         "true_res_e2": r2["true_final_residual"],
                                         "true_res_e4": r4["true_final_residual"]}},
                    {"operator": info, "op": "(a) I - h/4 J_G, b = h f_G(u)", "e2": _gm_cd(r2), "e4": _gm_cd(r4),
                     "criterion": "both ok, equal its, rel diff x <= 1e-12"})
        else:
            F = O.factor_op(JGc, h, gam[0])
            b = O._cmplx(O._axpby(0.0, y, h, y), O._scale(_f(O._norm(y)) * h, E.random_unit(S.u.shape, SEED_CPLX)))
            x4, r4 = K4.gmres(F, b, restart=GM_RESTART, tol=GM_TOL, maxiter=GM_MAXIT, wall_limit_s=GM_WALL)
            out = {}
            try:
                jg = jax.scipy.sparse.linalg.gmres
                sig = inspect.signature(jg)
                prm = sig.parameters
                kw = {"restart": GM_RESTART, "maxiter": GM_MAXIT // GM_RESTART, "solve_method": "incremental"}
                kw["rtol" if "rtol" in prm else "tol"] = GM_TOL
                if "atol" in prm:
                    kw["atol"] = 0.0
                out["signature"], out["kwargs"] = str(sig), dict(kw)
                xj, _inf = jg(F, b, **kw)
                xj = jax.block_until_ready(xj)
                bn = _f(O._norm(b))
                out["true_residual_jax"] = _f(O._norm(O._sub(b, F(xj)))) / bn
                out["true_residual_ours"] = _f(O._norm(O._sub(b, F(x4)))) / bn
                out["rel_l2_diff"] = _f(O._norm(O._sub(xj, x4))) / _f(O._norm(xj))
            except Exception as ex:
                out["error"] = E.short_error(ex)
                out["traceback"] = traceback.format_exc()[-1500:]
            ok = (r4["status"] == "ok" and out.get("true_residual_ours", 1) <= 1e-12
                  and out.get("rel_l2_diff", 1) <= 1e-9 * max(1.0, out.get("true_residual_jax", 0) / 1e-12))
            _record(e, {"status": "ok", "count": r4["its"],
                        "count_detail": {"pass": bool(ok), "its": r4["its"], **{k: out.get(k) for k in
                                         ("true_residual_jax", "true_residual_ours", "rel_l2_diff")}}},
                    {"operator": info, "op": "factor gamma_1 = %s, complex b = h f_G + i h|f_G| r" % gam[0],
                     "ours": _gm_cd(r4), "jax_scipy": out,
                     "criterion": "ours ok with true residual <= 1e-12; rel diff to jax.scipy <= 1e-9 "
                                  "(scaled up if jax.scipy's own true residual is above 1e-12)"})


# ----------------------------------------------------------------------------------------------------------
# L2: cheaper Krylov iterations on conduction operators
# ----------------------------------------------------------------------------------------------------------
def _solver_call(solver, A, b, tol, warmup):
    if solver.startswith("gmres"):
        m = int(solver[5:].replace("ref", ""))
        if b.dtype == jnp.float64:
            return K2.gmres(A, b, restart=m, tol=tol, maxiter=GM_MAXIT, wall_limit_s=GM_WALL, warmup=warmup)
        return K4.gmres(A, b, restart=m, tol=tol, maxiter=GM_MAXIT, wall_limit_s=GM_WALL, warmup=warmup)
    assert solver == "bicgstab"
    return K4.bicgstab(A, b, tol=tol, maxiter=GM_MAXIT, wall_limit_s=GM_WALL, warmup=warmup)


def l2_operator(op, J, JGc, h, gam):
    if op == "a":
        return (lambda v: O._axpby(1.0, v, -0.25 * h, J(v))), False, "I - h/4 J_G"
    if op == "b":
        return (lambda v: O._axpby(25.0 / 12.0, v, -h, J(v))), False, "25/12 I - h J_G"
    i = int(op[1]) - 1
    return O.factor_op(JGc, h, gam[i]), True, "I - gamma_%d h J_G, gamma = %s" % (i + 1, gam[i])


def run_l2(group, entries, S, lim):
    p = group["params"]
    op = p["op"]
    y, J, info = build_G(S, lim)
    JGc = O.cplx_apply(J)
    _x, gam, _gi = O.t4_roots_gammas()
    for e in sorted(entries, key=lambda z: (float(z["h_mult"]), z["variant"])):
        h = float(e["h_mult"]) * S.h_rk3
        op_v, rest = e["variant"].split("_", 1)
        assert op_v == op, (op_v, op)
        solver, tols = rest.split("_tol")
        tol = float(tols)
        A, cplx, desc = l2_operator(op, J, JGc, h, gam)
        b = O._axpby(0.0, y, h, y)
        if cplx:
            b = O._tocplx(b)
        try:
            t0 = time.perf_counter()
            x, rec0 = _solver_call(solver, A, b, tol, warmup=True)          # warm-up solve (not timed)
            warm_s = time.perf_counter() - t0
            recs, ext = [], []
            for _ in range(L2_TIMED):
                t1 = time.perf_counter()
                x, r = _solver_call(solver, A, b, tol, warmup=False)
                ext.append((time.perf_counter() - t1) * 1e3)
                recs.append(r)
        except Exception as ex:
            if E.classify(ex) != "OOM":
                raise
            _record(e, {"status": "OOM"}, {"error": E.short_error(ex), "h": h, "operator": info})
            continue
        walls = np.array([r["total_wall_s"] * 1e3 for r in recs])
        r = recs[-1]
        mv = r["n_operator_applications"]
        its = r["its"]
        bn = _f(O._norm(b))
        tr = _f(O._norm(O._sub(b, A(x)))) / bn
        same = all(q["its"] == its and q["n_operator_applications"] == mv for q in recs)
        cd = {"its": its, "matvecs": mv, "JG_real_applications_per_solve": mv * (2 if cplx else 1),
              "wall_ms_per_solve_mean": float(walls.mean()), "wall_ms_per_solve_std": float(walls.std()),
              "wall_ms_per_solve_min": float(walls.min()), "wall_ms_per_matvec": float(walls.mean()) / mv if mv else None,
              "wall_ms_per_iteration": float(walls.mean()) / its if its else None,
              "true_final_residual": tr, "true_final_residual_solver": r["true_final_residual"],
              "status_all": sorted({q["status"] for q in recs}), "counts_identical_over_repeats": same,
              "restarts": r.get("restarts"), "tol": tol, "solver": solver, "complex": cplx}
        for k in THR:
            cd[k] = r.get(k)
        row = {"status": r["status"], "count": its, "mean_ms": float(walls.mean()), "std_ms": float(walls.std()),
               "min_ms": float(walls.min()), "compile_s": warm_s, "peak_mem_GB": _peak_GB(), "count_detail": cd}
        _record(e, row, {"h": h, "h_RK3": S.h_rk3, "op": desc, "operator": info, "raw_wall_ms": walls.tolist(),
                         "external_wall_ms": ext, "last_solve": {k: v for k, v in r.items()},
                         "warmup_solve": {k: rec0.get(k) for k in ("its", "status", "total_wall_s")},
                         "note": ("one warm-up solve (compile; not timed) then %d timed solves of the same system, "
                                  "x0 = 0; mean_ms = mean GMRES/BiCGStab internal wall per solve; matvecs incl. "
                                  "cycle-end / restart true-residual applications; complex matvec = 2 real JVPs")
                         % L2_TIMED})
        del x, b
        gc.collect()


def run_l2val(group, entries, S, lim):
    """BiCGStab (own) vs jax.scipy.sparse.linalg.bicgstab on one 64^3 real case (decision 5)."""
    y, J, info = build_G(S, lim)
    for e in entries:
        h = float(e["h_mult"]) * S.h_rk3
        A = (lambda v, _h=h: O._axpby(1.0, v, -0.25 * _h, J(v)))
        b = O._axpby(0.0, y, h, y)
        x4, r4 = K4.bicgstab(A, b, tol=GM_TOL, maxiter=GM_MAXIT, wall_limit_s=GM_WALL)
        out = {}
        try:
            jb = jax.scipy.sparse.linalg.bicgstab
            sig = inspect.signature(jb)
            prm = sig.parameters
            kw = {"maxiter": GM_MAXIT}
            kw["rtol" if "rtol" in prm else "tol"] = GM_TOL
            if "atol" in prm:
                kw["atol"] = 0.0
            out["signature"], out["kwargs"] = str(sig), dict(kw)
            xj, _inf = jb(A, b, **kw)
            xj = jax.block_until_ready(xj)
            bn = _f(O._norm(b))
            out["true_residual_jax"] = _f(O._norm(O._sub(b, A(xj)))) / bn
            out["true_residual_ours"] = _f(O._norm(O._sub(b, A(x4)))) / bn
            out["rel_l2_diff"] = _f(O._norm(O._sub(xj, x4))) / _f(O._norm(xj))
        except Exception as ex:
            out["error"] = E.short_error(ex)
            out["traceback"] = traceback.format_exc()[-1500:]
        ok = (r4["status"] == "ok" and out.get("true_residual_ours", 1) <= 1e-12
              and out.get("rel_l2_diff", 1) <= 1e-9 * max(1.0, out.get("true_residual_jax", 0) / 1e-12))
        _record(e, {"status": "ok", "count": r4["its"],
                    "count_detail": {"pass": bool(ok), "its": r4["its"], "matvecs": r4["n_operator_applications"],
                                     **{k: out.get(k) for k in ("true_residual_jax", "true_residual_ours",
                                                                "rel_l2_diff")}}},
                {"operator": info, "op": "(a) I - h/4 J_G, b = h f_G(u)", "ours": {k: v for k, v in r4.items()},
                 "jax_scipy": out, "criterion": "ours ok, true residual <= 1e-12, rel diff to jax.scipy <= 1e-9 "
                 "(scaled up if jax.scipy's own true residual is above 1e-12)"})


# ----------------------------------------------------------------------------------------------------------
# L3: GMRES on the solve matrix A0 = T4(-hL) - D Jcal
# ----------------------------------------------------------------------------------------------------------
class Minv:
    """M^-1 v = Re( F4^-1 F3^-1 F2^-1 F1^-1 v ), four complex GMRES(30) solves at inner tolerance tol_in (M = T4(-hL)).
    The exact M^-1 v of a real v is real (conjugate pairs); the real part is taken, ||Im||/||Re|| recorded."""

    def __init__(self, JGc, h, gam, tol_in, counter):
        self.JGc, self.h, self.gam, self.tol_in, self.cnt = JGc, h, gam, tol_in, counter
        self.n_calls, self.inner_its, self.inner_fail, self.max_im = 0, 0, 0, 0.0
        self.inner_status = {}

    def __call__(self, v):
        y = O._tocplx(v)
        for g in self.gam:
            F = O.factor_op(self.JGc, self.h, g)
            y, rec = K4.gmres(F, y, restart=GM_RESTART, tol=self.tol_in, maxiter=GM_MAXIT, wall_limit_s=GM_WALL,
                              warmup=False)
            self.inner_its += rec["its"]
            self.inner_status[rec["status"]] = self.inner_status.get(rec["status"], 0) + 1
            if rec["status"] != "ok":
                self.inner_fail += 1
        self.n_calls += 1
        xr = O._real(y)
        im = _f(O._norm(O._imag(y))) / max(_f(O._norm(xr)), 1e-300)
        self.max_im = max(self.max_im, im)
        return xr


def prec_solve(A0, b, JGr, h, gam, tol_in, cnt, flexible, restart=GM_RESTART):
    """L3 (ii): A0 x = b, right preconditioner M = T4(-hL) applied by four complex inner GMRES solves (Minv).
    flexible=True: FGMRES(30) (Saad Alg. 9.6; coordinator ruling 2026-09-28, primary) -> x = Z y directly.
    flexible=False: plain right-preconditioned GMRES(30) on A0 M^-1 y = b, x = M^-1 y (comparison rows), with the
    3-cycle stagnation stop.  Returns (status, count, mean_ms, compile_s, count_detail, extra)."""
    M = Minv(JGr, h, gam, tol_in, cnt)
    tw = time.perf_counter()
    if flexible:
        _yw, _rw = K4.fgmres(A0, M, b, restart=restart, tol=GM_TOL, maxiter=1, warmup=True)      # compile
    else:
        Ac = (lambda v, _M=M, _A=A0: _A(_M(v)))
        _yw, _rw = K4.gmres(Ac, b, restart=restart, tol=GM_TOL, maxiter=1, warmup=True)          # compile
    comp = time.perf_counter() - tw
    del _yw
    M.n_calls = M.inner_its = M.inner_fail = 0
    M.inner_status = {}
    M.max_im = 0.0
    c0 = cnt.snapshot()
    if flexible:
        x, rec = K4.fgmres(A0, M, b, restart=restart, tol=GM_TOL, maxiter=GM_MAXIT, wall_limit_s=GM_WALL,
                           warmup=False)
    else:
        yv, rec = K4.gmres(Ac, b, restart=restart, tol=GM_TOL, maxiter=GM_MAXIT, wall_limit_s=GM_WALL,
                           warmup=False, stagnation_cycles=L3_STAG_CYCLES)
    c1 = cnt.snapshot()
    n_min_solve = M.n_calls
    inner_solve = M.inner_its
    t1 = time.perf_counter()
    if not flexible:
        x = M(yv)                                   # x = M^-1 y
    ax = A0(x)
    t_post = time.perf_counter() - t1
    bn = _f(O._norm(b))
    tr = _f(O._norm(O._sub(b, ax))) / bn
    c2 = cnt.snapshot()
    st = rec["status"]
    cd = _gm_cd(rec)
    cd.update(method="FGMRES(30)" if flexible else "right-preconditioned GMRES(30)",
              outer_its=rec["its"], inner_tol=tol_in, n_Minv_applications=n_min_solve,
              total_inner_its=inner_solve, inner_its_final_Minv=M.inner_its - inner_solve,
              inner_not_ok=M.inner_fail, inner_status_counts=M.inner_status,
              JG_real_applications=c1.get("JG", 0) - c0.get("JG", 0),
              JE_applications=c1.get("JE", 0) - c0.get("JE", 0),
              JG_real_applications_incl_final_x=c2.get("JG", 0) - c0.get("JG", 0),
              JE_applications_incl_final_x=c2.get("JE", 0) - c0.get("JE", 0),
              true_final_residual_x=tr, true_final_residual_composite=rec["true_final_residual"],
              max_imag_over_real_Minv=M.max_im, wall_final_x_s=t_post,
              stagnated=rec.get("stagnated"), min_true_residual_composite=rec.get("min_true_residual"),
              total_wall_s_incl_final_x=rec["total_wall_s"] + t_post)
    if st == "ok" and tr > GM_TOL:
        cd["note_x"] = "solver residual <= tol but recomputed true residual of x above tol"
    mean_ms = rec["wall_per_iteration_ms"]
    count = rec["its_converged"] if st == "ok" else rec["its"]
    xtra = {"gmres_outer": _gm_extra(rec),
            "note": ("%s on A0 with M = T4(-hL) by four complex inner GMRES(30) solves at inner tol %g; mean_ms = "
                     "outer wall per outer iteration (inner solves included); J_G counted in real JVPs (inner complex "
                     "matvec = 2, A0 = 7), incl. cycle-end applications" % (cd["method"], tol_in))}
    return st, count, mean_ms, comp, cd, xtra, x


def _build_E(S, lim):
    """J_E (stable tangent, lane limiters), linearize route; E2 build_J falls back to jax.jvp on OOM."""
    R, yE, JE, info = build_J(S, "E", lim)
    del yE
    return JE, info


def run_l3(group, entries, S, lim, check=None):
    p = group["params"]
    rhs = p["rhs"]
    var = p["variant"]          # unprec | prec_1e-10 | prec_1e-6 | (checks) h0 | L0
    yG, JG, infoG = build_G(S, lim)
    cnt = O.Counter()
    JGr = O.cplx_apply(JG, cnt, "JG")
    if check == "L0":
        # L = 0 (heat term set to zero) and Jcal = J_C (E2's AM4 f'): A0 = I - 3/8 h J_C, E2 M6 am4 rows
        R, yC, JC, infoE = build_J(S, "C", lim)
        JEr = O.cplx_apply(JC, cnt, "JE")
        zero = jax.jit(lambda v: jnp.zeros_like(v))
        JGr = (lambda v: zero(v))
    else:
        JE, infoE = _build_E(S, lim)
        JEr = O.cplx_apply(JE, cnt, "JE")
    fc, finfo = f_C(S, lim)
    _x, gam, ginfo = O.t4_roots_gammas()
    for e in sorted(entries, key=lambda z: float(z["h_mult"])):
        h = float(e["h_mult"]) * S.h_rk3
        if rhs == "hf":
            b = O._axpby(0.0, fc, h, fc)
            bdesc = {"kind": "h f_C(u) (E2 M6 convention; heater in f for H/Q1)", **finfo}
        else:
            b = E.random_unit(S.u.shape, SEEDS["rhs_rand"])
            bdesc = {"kind": "random unit-norm", "seed": SEEDS["rhs_rand"]}
        attempt, oom = 0, None
        while True:
            A0 = O.a0_op(JGr, JEr, h)
            extra = {"h": h, "h_RK3": S.h_rk3, "t": S.t, "rhs": bdesc, "operator_G": infoG, "operator_E": infoE,
                     "variant": var, "gammas": ginfo}
            try:
                if var in ("unprec", "h0", "L0"):
                    c0 = cnt.snapshot()
                    x, rec = K2.gmres(A0, b, restart=GM_RESTART, tol=GM_TOL, maxiter=GM_MAXIT, wall_limit_s=GM_WALL)
                    c1 = cnt.snapshot()
                    apps = rec["n_operator_applications"]
                    cd = _gm_cd(rec)
                    cd.update(outer_its=rec["its"], JE_applications=apps, JG_applications=7 * apps,
                              JE_applications_counted=c1.get("JE", 0) - c0.get("JE", 0) - 1,
                              JG_applications_counted=c1.get("JG", 0) - c0.get("JG", 0) - (7 if check != "L0" else 0))
                    tr = rec["true_final_residual"]
                    cd["true_final_residual_x"] = tr
                    st = rec["status"]
                    mean_ms, count, comp = rec["wall_per_iteration_ms"], (rec["its_converged"] if st == "ok" else rec["its"]), rec["warmup_s"]
                    if check == "L0":
                        e2 = e2_row("M6|%s|%d|C|%s|am4_%s_stable_tangent|%s" % (S.state, S.grid, lim, rhs, e["h_mult"]))
                        cd["E2_am4"] = e2
                        d = []
                        if e2:
                            for k in THR + ("its_converged",):
                                if e2.get(k) is not None and rec.get(k) is not None:
                                    d.append(abs(int(e2[k]) - int(rec[k])))
                        cd["max_abs_its_diff_vs_E2"] = max(d) if d else None
                        cd["exact_match_all_thresholds"] = bool(d) and max(d) == 0
                        cd["pass"] = bool(e2 and st == "ok" and e2.get("status") == "ok" and d and max(d) <= 1)
                        extra["criterion"] = ("L = 0, Jcal = J_C: |its - E2 am4 its| <= 1 at every threshold and at "
                                              "convergence, both ok (exact equality reported separately)")
                    if check == "h0":
                        cd["pass"] = bool(st == "ok" and rec.get("its_1e-6") is not None and rec["its_1e-6"] <= 2)
                        extra["criterion"] = "h = 1e-3 h_RK3: A0 ~ I -> ok and its to 1e-6 <= 2 (its to 1e-12 reported)"
                    extra["gmres"] = _gm_extra(rec)
                else:
                    tol_in = float(var.split("_")[1])
                    st, count, mean_ms, comp, cd, xtra, _x = prec_solve(A0, b, JGr, h, gam, tol_in, cnt,
                                                                       flexible=var.startswith("fprec"))
                    extra.update(xtra)
                    del _x
            except Exception as ex:
                if E.classify(ex) != "OOM":
                    raise
                oom = E.short_error(ex)
            if oom is None:
                break
            if attempt == 0 and check is None and infoE.get("operator_mode") == "linearize":
                # E2 convention (E2 deviations 3-4): on OOM drop the J_E linearization and repeat the entry on the
                # fresh-JVP route; recorded as operator_mode jvp_fallback_solve_oom
                attempt = 1
                JE = JEr = A0 = None
                gc.collect()
                import e4_m_linalg as ML
                prev, ML.ROUTE = ML.ROUTE, "jvp"
                try:
                    JE, info2 = _build_E(S, lim)
                finally:
                    ML.ROUTE = prev
                info2["operator_mode"] = "jvp_fallback_solve_oom"
                info2["solve_oom_on_linearize_route"] = oom
                info2["first_build"] = infoE
                infoE = info2
                JEr = O.cplx_apply(JE, cnt, "JE")
                oom = None
                continue
            break
        if oom is not None:
            _record(e, {"status": "OOM"}, dict(extra, error=oom))
            gc.collect()
            continue
        row = {"status": st, "count": count, "mean_ms": mean_ms, "compile_s": comp, "peak_mem_GB": _peak_GB(),
               "count_detail": cd}
        _record(e, row, extra)
        del b
        gc.collect()


def run_l3val(group, entries, S, lim):
    """FGMRES validation on H1_64, h x 5, RHS h f_C (coordinator ruling 2026-09-28):
    (a) inner tol 1e-10: FGMRES true residual of x reaches 1e-12;
    (b) with an (almost) exact M (inner tol 1e-13) FGMRES matches plain right-preconditioned GMRES: equal outer its
        to 1e-6/1e-8/1e-10 (+-1) and rel diff of x <= 1e-8."""
    yG, JG, infoG = build_G(S, lim)
    cnt = O.Counter()
    JGr = O.cplx_apply(JG, cnt, "JG")
    JE, infoE = _build_E(S, lim)
    JEr = O.cplx_apply(JE, cnt, "JE")
    fc, finfo = f_C(S, lim)
    _x, gam, _gi = O.t4_roots_gammas()
    for e in entries:
        h = float(e["h_mult"]) * S.h_rk3
        b = O._axpby(0.0, fc, h, fc)
        A0 = O.a0_op(JGr, JEr, h)
        if e["variant"].endswith("inner1e-10"):
            st, count, mean_ms, comp, cd, xtra, x = prec_solve(A0, b, JGr, h, gam, 1e-10, cnt, flexible=True)
            cd["pass"] = bool(st == "ok" and cd["true_final_residual_x"] <= GM_TOL)
            crit = "FGMRES, inner tol 1e-10: converged with recomputed true residual of x <= 1e-12"
        else:
            st, count, mean_ms, comp, cdf, xtra, xf = prec_solve(A0, b, JGr, h, gam, 1e-13, cnt, flexible=True)
            st2, count2, _m2, _c2, cdp, _x2, xp = prec_solve(A0, b, JGr, h, gam, 1e-13, cnt, flexible=False)
            d = _f(O._norm(O._sub(xf, xp))) / _f(O._norm(xp))
            diffs = [abs(cdf[k] - cdp[k]) for k in THR[:3] if cdf.get(k) is not None and cdp.get(k) is not None]
            cd = {"fgmres": cdf, "rightprec": cdp, "rel_l2_x_diff": d, "max_abs_its_diff_1e-6_to_1e-10":
                  max(diffs) if diffs else None}
            cd["pass"] = bool(st == "ok" and diffs and max(diffs) <= 1 and d <= 1e-8)
            crit = ("inner tol 1e-13 (M ~ exact): FGMRES vs plain right-preconditioned GMRES, outer its to "
                    "1e-6/1e-8/1e-10 within 1 and rel diff of x <= 1e-8")
            del xp

        _record(e, {"status": "ok", "count": count, "mean_ms": mean_ms, "compile_s": comp,
                    "peak_mem_GB": _peak_GB(), "count_detail": cd},
                dict(xtra, h=h, criterion=crit, operator_G=infoG, operator_E=infoE, rhs=finfo))


# ----------------------------------------------------------------------------------------------------------
# L6: norms for the accuracy limit (E3 add-on)
# ----------------------------------------------------------------------------------------------------------
def run_l6(group, entries, ctx):
    import json
    import os
    import sys
    from e4_paths import E3_CODE
    sys.path.insert(0, E3_CODE)                         # read-only
    import e3_common as C3
    from e2_wrapper import build_residual
    p = group["params"]
    cid = p["case"]
    plan = json.load(open(C3.plan_path(cid)))
    sdir = os.path.dirname(C3.plan_path(cid))
    case = json.load(open(os.path.join(sdir, "case.json")))
    num = json.load(open(os.path.join(sdir, "numerical_setup.json")))
    gamma, Rg = C3.eos_of_case(case)
    N, out_dt, dt0 = plan["N"], plan["out_dt"], plan["dt0"]
    dt_ref = dt0 / C3.M_REF
    ref = C3.ladder_run_dir(cid, N, C3.M_REF)
    lim = "on" if "positivity" in num["conservatives"] else "none"
    for e in entries:
        if e["h_mult"] == "-":
            _record(e, {"status": "error:missing_input:E3_plan_n_out"}, {"case": cid})
            continue
    for e in sorted([z for z in entries if z["h_mult"] != "-"], key=lambda z: int(z["h_mult"])):
        k = int(e["h_mult"])                            # h_mult column carries the output index k (L6 only)
        adp = C3.ad_path(ref, k)
        up = C3.state_path(ref, k, 0)
        if not (os.path.exists(adp) and os.path.exists(up)):
            _record(e, {"status": "error:missing_input:%s" % ("ad" if not os.path.exists(adp) else "state")},
                    {"ad_path": adp, "state_path": up})
            continue
        u_np = np.load(up)
        ad = np.load(adp)
        R = build_residual(case, num, "G", lim, False, k * out_dt, dt_ref)
        y, JL, _fl = E.linearize_op(R.f, jnp.asarray(u_np))
        u4 = jnp.asarray(ad[3])
        u5 = jnp.asarray(ad[4])
        Lu4 = JL(u4)
        r = u5 - Lu4
        w = jnp.asarray(u_np)
        for _ in range(5):
            w = JL(w)
        arrs = {"u5": np.asarray(u5), "u4": np.asarray(u4), "Lu4": np.asarray(Lu4), "u5_minus_Lu4": np.asarray(r),
                "L5u": np.asarray(w)}
        fin = all(np.isfinite(a).all() for a in arrs.values())
        masks, pinfo = C3.populations(u_np, gamma, Rg, plan["pops"])
        norms = {}
        for pop, mk in masks.items():
            norms[pop] = {}
            for fld, sl in (("rho", slice(0, 1)), ("mom", slice(1, 4)), ("E", slice(4, 5))):
                norms[pop][fld] = {q: C3.rms(a[sl], mk) for q, a in arrs.items()}
        # L003 identity: u5 - Lu4 recomputed from the norms' own arrays equals the stored difference
        ident = float(np.linalg.norm(arrs["u5"] - arrs["Lu4"] - arrs["u5_minus_Lu4"]))
        cd = {"t": k * out_dt, "k": k, "norms": norms, "finite": fin, "identity_check_abs": ident,
              "pops": list(masks.keys())}
        _record(e, {"status": "ok" if fin else "nonfinite", "count": k, "count_detail": cd},
                {"case": cid, "ad_path": adp, "state_path": up, "populations": pinfo, "dt_ref": dt_ref,
                 "L": "J_G = jax.linearize of set G (heat only) at u_ref(t_k), E3 case numerics, no heater",
                 "norm": "E3 rms_P per field (e3_common.rms): rho, mom (3 components), E",
                 "u_k": "E3 AD derivatives ad[k-1] = d^k u/dt^k (e3_ad.py), u = u_ref(t_k)"})
        del y, JL, _fl, u4, u5, Lu4, r, w
        gc.collect()


# ----------------------------------------------------------------------------------------------------------
def run_group(group, entries, ctx):
    gid = group["gid"]
    kind = gid.split("|")[0]
    p = group["params"]
    print("== m_e4 %s: %d entries" % (gid, len(entries)), flush=True)
    t0 = time.perf_counter()
    try:
        if kind == "L6":
            run_l6(group, entries, ctx)
        else:
            S = E.State(p["state"], p["grid"])
            lim = S.lane_limiters
            if kind == "L1chk":
                run_l1chk(group, entries, S, lim)
            elif kind == "L1val":
                run_l1val(group, entries, S, lim)
            elif kind == "L1":
                run_l1(group, entries, S, lim)
            elif kind == "L2val":
                run_l2val(group, entries, S, lim)
            elif kind == "L2":
                run_l2(group, entries, S, lim)
            elif kind == "L3val":
                run_l3val(group, entries, S, lim)
            elif kind == "L3chk":
                run_l3(group, entries, S, lim, check=p["variant"])
            elif kind == "L3":
                run_l3(group, entries, S, lim)
            else:
                raise KeyError(kind)
    except Exception as ex:
        st = E.classify(ex)
        print("== m_e4 %s raised (%s):\n%s" % (gid, st, traceback.format_exc()), flush=True)
        if st == "OOM":
            ids = RS.recorded_ids()
            for e in entries:
                if not RS.is_recorded_fast(e["entry_id"], ids):
                    _record(e, {"status": "OOM"}, {"error": E.short_error(ex), "traceback": traceback.format_exc()[-1500:]})
        else:
            raise
    print("== m_e4 %s wall %.1f s  peak %.3f GB" % (gid, time.perf_counter() - t0, _peak_GB() or -1), flush=True)
