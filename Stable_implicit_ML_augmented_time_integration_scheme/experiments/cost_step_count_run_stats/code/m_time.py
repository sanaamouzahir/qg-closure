"""E2 M1 (time of f), M2 (JVP cost, two ways), M3 (correctness) -- one plan group per fresh process.

Imports jax (through e2_common): runs ONLY inside a Slurm job (e2_worker.py), never on the ORCD login node.

Groups (e2_plan.py):
  M1|S|N|ts|lim     "f" (set C of H states includes the heater = reference t_f), "f_noheater" (H, set C only)
  M2i|S|N|ts|lim    "jvp_fu" (v = f(u) of the same set), "jvp_rand" (random unit v, seed SEED_V)
  M2ii|S|N|ts|lim   "linearize" (e2_common.linearize_op: warm-up = compile_s, then ONE timed call),
                    "linapply_fu", "linapply_rand" (f_lin(v): warm-up + 10 timed calls)
  M3|S|N|ts|lim     "fd_vs_jvp" (e1_checks.check_d1_vs_fd, imported: L011), "lin_vs_jvp" (both directions),
                    "jvp_linearity" (additivity / homogeneity / oddness / repeatability of the fresh JVP in v),
                    "finite" (every output of f, jvp, f_lin computed in this process)
  M3add|S|N|lim     "C=E+G" and "E=A+V" additivity (decision 6); heater EXCLUDED from f(C) (decision 5: the
                    heater is a source, not a flux term); for H states also f(C with heater) - S vs f(E)+f(G);
                    with lim=off: C/E/A off, G/V as planned ('on'), plus G_on vs G_off and V_on vs V_off.
Every entry is recorded (e2_results.record_entry) immediately after it is measured; failures are recorded
with their status (OOM / nonfinite / error:<type>:<msg>).  ratio_to_f is filled later by e2_assemble.py.
"""
import gc
import os
import sys
import time
import traceback

import numpy as np

import e2_common as EC          # enables jax_enable_x64 before any array is built
import jax
import jax.numpy as jnp
import e2_results as RS
from e2_paths import E1_CODE, STATES

sys.path.insert(0, E1_CODE)     # read-only import of E1's checks (L011: reuse, do not re-implement)
from e1_checks import check_d1_vs_fd, cellwise, rel_l2  # noqa: E402

SEED_V = 20260925               # random unit directions (M2 jvp_rand / linapply_rand, M3 lin_vs_jvp rand)
SEED_LIN = (7001, 7002)         # M3 jvp_linearity random unit directions (as diag_linearity.py)
TOP_CELLS = 20
F_REF_TOL = 1e-12               # L008 continuity guard vs the builder's f_C_lane.npy


def _err_row(exc, **kw):
    r = {"status": EC.classify(exc)}
    r.update(kw)
    return r, {"error": EC.short_error(exc), "traceback": traceback.format_exc()[-2000:]}


def _norms(x):
    a = np.asarray(x, dtype=np.float64)
    return {"l2": float(np.linalg.norm(a)), "inf": float(np.abs(a).max()), "finite": bool(np.isfinite(a).all())}


def _split(trow):
    """time_jitted/time_callable dict -> (CSV row, extra)."""
    keys = ("mean_ms", "std_ms", "min_ms", "compile_s", "peak_mem_GB", "status")
    row = {k: trow.get(k) for k in keys}
    extra = {k: v for k, v in trow.items() if k not in keys}
    return row, extra


def _common_extra(S, R, ts, lim):
    ex = {"t": S.t, "h_RK3": S.h_rk3, "state": S.state, "grid": S.grid, "term_set": ts, "limiters": lim,
          "heater_in_f": bool(getattr(R, "heater", False)), "u_shape": list(S.u.shape), "u_dtype": str(S.u.dtype)}
    assert S.u.dtype == jnp.float64
    return ex


def _record(e, row, extra):
    RS.record_entry(e, row, extra)
    print("== %s  %s  mean_ms=%s compile_s=%s peak_GB=%s" % (e["entry_id"], row.get("status"), row.get("mean_ms"),
                                                              row.get("compile_s"), row.get("peak_mem_GB")),
          flush=True)


def _cell_locations(a, ref, S, top=TOP_CELLS):
    """Top disagreeing cells of a vs ref ranked by |a-ref| / max|ref_field| (per-field normalization)."""
    a, ref = np.asarray(a, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    d = np.abs(a - ref)
    fmax = np.abs(ref).reshape(ref.shape[0], -1).max(axis=1)
    dn = d / np.maximum(fmax, 1e-300)[:, None, None, None]
    idx = np.argsort(dn.ravel())[::-1][:top]
    N = ref.shape[1]
    try:
        rng = [S.case["domain"][ax]["range"] for ax in "xyz"]
    except Exception:
        rng = [[0.0, 1.0]] * 3
    blast = STATES[S.state]["lane"] in ("Q10", "C3")
    out = []
    for fl in idx:
        f, i, j, k = (int(x) for x in np.unravel_index(fl, dn.shape))
        c = {"field": f, "ijk": [i, j, k], "value": float(a[f, i, j, k]), "reference": float(ref[f, i, j, k]),
             "abs_diff": float(d[f, i, j, k]), "abs_diff_over_field_max": float(dn[f, i, j, k])}
        if blast:
            x = [rng[m][0] + (q + 0.5) * (rng[m][1] - rng[m][0]) / N for m, q in enumerate((i, j, k))]
            c["r_from_centre"] = float(np.sqrt(sum((xx - 0.5) ** 2 for xx in x)))
        out.append(c)
    per_field = {"max_abs_diff_over_field_max": [float(dn[f].max()) for f in range(dn.shape[0])],
                 "field_max_ref": [float(x) for x in fmax],
                 "n_cells_above_1e-6_field_normalized": [int((dn[f] > 1e-6).sum()) for f in range(dn.shape[0])],
                 "n_cells_above_1e-8_field_normalized": [int((dn[f] > 1e-8).sum()) for f in range(dn.shape[0])]}
    return out, per_field


# -------------------------------------------------------------------------------------------------------------
# M1
# -------------------------------------------------------------------------------------------------------------
def _m1(S, ts, lim, entries):
    fu_heater = src = None
    for e in entries:
        v = e["variant"]
        try:
            heater = None if v == "f" else False
            R = S.residual(ts, lim, heater=heater)
            ex = _common_extra(S, R, ts, lim)
            trow, fu = EC.time_jitted(R.f, (S.u,), keep=True)
            row, tex = _split(trow)
            ex.update(tex)
            if fu is not None:
                ex["f_norms"] = _norms(fu)
                if ts == "C" and lim == S.lane_limiters and ex["heater_in_f"] == S.has_heater:
                    rel = S.check_f_ref(R, fu)
                    ex["f_ref_rel_l2_vs_builder_f_C_lane"] = rel
                    if not (rel <= F_REF_TOL):
                        row["status"] = "error:f_ref_mismatch:rel=%.3e" % rel
                if v == "f" and S.has_heater and ts == "C":
                    fu_heater = np.asarray(fu)
                    src = np.asarray(R.source_array())
                    ex["source_norms"] = _norms(src)
                if v == "f_noheater" and fu_heater is not None:
                    if src.shape != fu_heater.shape:
                        ex["source_shape"] = list(src.shape)
                    else:
                        ex["f_heater_minus_f_noheater_vs_source_rel_l2"] = rel_l2(fu_heater - np.asarray(fu), src)
            del fu
        except Exception as exc:
            row, ex = _err_row(exc)
        _record(e, row, ex)
        gc.collect()


# -------------------------------------------------------------------------------------------------------------
# M2 (i) fresh jax.jvp
# -------------------------------------------------------------------------------------------------------------
def _jvp_fn(f):
    return lambda uu, vv: jax.jvp(f, (uu,), (vv,))[1]


def _m2i(S, ts, lim, entries):
    try:
        R = S.residual(ts, lim)
        fu = jax.block_until_ready(jax.jit(R.f)(S.u))
    except Exception as exc:
        for e in entries:
            _record(e, *_err_row(exc))
        return
    jfn = _jvp_fn(R.f)
    for e in entries:
        try:
            ex = _common_extra(S, R, ts, lim)
            if e["variant"] == "jvp_fu":
                v = fu
                ex["direction"] = "v = f(u) of the same set (not normalized)"
            else:
                v = EC.random_unit(S.u.shape, SEED_V)
                ex["direction"] = "random unit l2-norm v, jax.random.normal(PRNGKey(%d))/norm" % SEED_V
                ex["seed"] = SEED_V
            ex["v_norms"] = _norms(v)
            trow, out = EC.time_jitted(jfn, (S.u, v), keep=True)
            row, tex = _split(trow)
            ex.update(tex)
            ex["compile_note"] = ("jvp_fu and jvp_rand share one python function (same shapes): the second "
                                  "entry's compile_s is its first call on the already compiled executable")
            if out is not None:
                ex["jvp_norms"] = _norms(out)
            del out
        except Exception as exc:
            row, ex = _err_row(exc)
        _record(e, row, ex)
        gc.collect()


# -------------------------------------------------------------------------------------------------------------
# M2 (ii) jax.linearize once + f_lin(v)
# -------------------------------------------------------------------------------------------------------------
def _block_tree(x):
    return jax.block_until_ready(jax.tree_util.tree_leaves(x))


def _linearize_timed(f, u):
    """Warm-up linearize (compile_s), release it, then ONE timed linearize.  Returns (row, extra, y, apply, f_lin)."""
    row = {"status": "ok", "std_ms": None, "min_ms": None}
    ex = {"peak_bytes_before": EC.peak_bytes()}
    t0 = time.perf_counter()
    y, apply, f_lin = EC.linearize_op(f, u)
    _block_tree((y, f_lin))
    row["compile_s"] = time.perf_counter() - t0
    del y, apply, f_lin
    gc.collect()
    t0 = time.perf_counter()
    y, apply, f_lin = EC.linearize_op(f, u)
    _block_tree((y, f_lin))
    row["mean_ms"] = (time.perf_counter() - t0) * 1e3
    ex["raw_ms"] = [row["mean_ms"]]
    ex["peak_bytes_after"] = EC.peak_bytes()
    row["peak_mem_GB"] = None if ex["peak_bytes_after"] is None else ex["peak_bytes_after"] / EC.GB
    leaves = jax.tree_util.tree_leaves(f_lin)
    ex["f_lin_type"] = "%s.%s" % (type(f_lin).__module__, type(f_lin).__qualname__)
    ex["f_lin_is_Partial"] = isinstance(f_lin, jax.tree_util.Partial)
    ex["f_lin_n_leaves"] = len(leaves)
    ex["f_lin_residual_bytes"] = int(sum(getattr(l, "nbytes", 0) for l in leaves))
    ex["y_finite"] = EC.finite(y)
    if not ex["y_finite"]:
        row["status"] = "nonfinite"
    return row, ex, y, apply, f_lin


def _apply_cache_size():
    try:
        return int(EC._APPLY._cache_size())
    except Exception as exc:
        return "unavailable: %s" % EC.short_error(exc)


def _m2ii(S, ts, lim, entries):
    todo = {e["variant"]: e for e in entries}
    try:
        R = S.residual(ts, lim)
    except Exception as exc:
        for e in entries:
            _record(e, *_err_row(exc))
        return
    y = apply = f_lin = None
    lin_status = None
    try:
        row, lex, y, apply, f_lin = _linearize_timed(R.f, S.u)
        lin_status = row["status"]
    except Exception as exc:
        row, lex = _err_row(exc)
        lin_status = row["status"]
    lex.update(_common_extra(S, R, ts, lim))
    lex["recipe"] = "e2_common.linearize_op: y, f_lin = jax.linearize(jax.jit(f), u); apply = jit(lambda fl, v: fl(v))"
    if "linearize" in todo:
        _record(todo["linearize"], row, lex)
    for var in ("linapply_fu", "linapply_rand"):
        if var not in todo:
            continue
        e = todo[var]
        if apply is None:
            _record(e, {"status": lin_status if lin_status else "error:linearize_failed"},
                    {"note": "linearize failed in this process; see the linearize entry", "operator_mode": "none"})
            continue
        try:
            ex = _common_extra(S, R, ts, lim)
            if var == "linapply_fu":
                v = y
                ex["direction"] = "v = f(u) of the same set (= y of jax.linearize), not normalized"
            else:
                v = EC.random_unit(S.u.shape, SEED_V)
                ex["direction"] = "random unit l2-norm v, PRNGKey(%d)" % SEED_V
                ex["seed"] = SEED_V
            ex["apply_cache_size_before"] = _apply_cache_size()
            trow, out = EC.time_callable(lambda: apply(v))
            row, tex = _split(trow)
            ex.update(tex)
            ex["apply_cache_size_after"] = _apply_cache_size()
            ex["compile_note"] = ("compile_s = first f_lin(v) call (compiles _APPLY for this linearization in "
                                  "linapply_fu; linapply_rand reuses that executable)")
            ex["f_lin_is_Partial"] = isinstance(f_lin, jax.tree_util.Partial)
            if out is not None:
                ex["out_norms"] = _norms(out)
            del out
        except Exception as exc:
            row, ex = _err_row(exc)
        _record(e, row, ex)
        gc.collect()


# -------------------------------------------------------------------------------------------------------------
# M3 correctness per set
# -------------------------------------------------------------------------------------------------------------
def _m3(S, ts, lim, entries):
    todo = {e["variant"]: e for e in entries}
    fin = {}                                    # name -> finite flag of every output computed here
    try:
        R = S.residual(ts, lim)
        fj = jax.jit(R.f)
        jfn = jax.jit(_jvp_fn(R.f))
        u = S.u
        fu = jax.block_until_ready(fj(u))
        fin["f(u)"] = EC.finite(fu)
    except Exception as exc:
        for e in entries:
            _record(e, *_err_row(exc))
        return
    base = _common_extra(S, R, ts, lim)

    # (1) JVP vs central FD, v = f(u)  (e1_checks.check_d1_vs_fd; outputs captured for the localisation)
    if "fd_vs_jvp" in todo:
        e = todo["fd_vs_jvp"]
        try:
            cap_f, cap_d = [], []

            def f_cap(x):
                y = fj(x)
                cap_f.append(y)
                return y

            def d1_cap(x, v):
                y = jfn(x, v)
                cap_d.append(y)
                return y

            res = check_d1_vs_fd(f_cap, d1_cap, u, fu)
            fd = (np.asarray(cap_f[0]) - np.asarray(cap_f[1])) / (2 * res["eps"])
            ad = np.asarray(cap_d[0])
            fin["f(u+eps v)"], fin["f(u-eps v)"], fin["jvp(u, f(u))"] = (EC.finite(cap_f[0]), EC.finite(cap_f[1]),
                                                                         EC.finite(ad))
            recheck = rel_l2(fd, ad)
            cells, per_field = _cell_locations(fd, ad, S)
            ex = dict(base)
            ex.update({"check": res, "rel_l2_recomputed_from_captured": recheck,
                       "rel_l2_recompute_equal": recheck == res["rel_l2"],
                       "reference": "jax.jvp (b in e1_checks.cellwise); value = central FD",
                       "direction": "v = f(u) of the same set", "u_inf": float(jnp.max(jnp.abs(u))),
                       "v_inf": float(jnp.max(jnp.abs(fu))), "top_cells": cells, "per_field": per_field})
            cd = {"rel_l2": res["rel_l2"], "max_abs_over_maxref": res["max_abs_over_maxref"], "eps": res["eps"],
                  "n_cells_above": res["n_above"], "max_rel_floored": res["max_rel_floored"],
                  "max_abs_over_field_max": max(per_field["max_abs_diff_over_field_max"])}
            row = {"status": "ok", "count_detail": cd}
            del cap_f, cap_d, fd, ad
        except Exception as exc:
            row, ex = _err_row(exc)
        _record(e, row, ex)
        gc.collect()

    # (2b) linearity of the fresh-JVP operator in the tangent (supervisor request 2026-09-25; method of
    #      diag_linearity.py, sub-agent 3, diag job 23961685): additivity, homogeneity, oddness, repeatability
    if "jvp_linearity" in todo:
        e = todo["jvp_linearity"]
        try:
            ex = dict(base)
            nrm = lambda x: float(jnp.linalg.norm(x))  # noqa: E731
            J = lambda v: jax.block_until_ready(jfn(u, v))  # noqa: E731
            v1, v2 = EC.random_unit(u.shape, SEED_LIN[0]), EC.random_unit(u.shape, SEED_LIN[1])
            w = fu / jnp.linalg.norm(fu)
            cd, det = {}, {}
            for tag, a_, b_ in (("rand", v1, v2), ("fu", w, v1)):
                ja, jb = J(a_), J(b_)
                na, nb = nrm(ja), nrm(jb)
                jab = J(a_ + b_)
                d = jab - ja - jb
                fin["lin_J(%s)" % tag] = EC.finite(ja) and EC.finite(jb) and EC.finite(jab)
                r = {"norm_Ja": na, "norm_Jb": nb,
                     "additivity": nrm(d) / (na + nb),
                     "homogeneity_3": nrm(J(3.0 * a_) - 3.0 * ja) / (3.0 * na),
                     "homogeneity_1e-3": nrm(J(1e-3 * a_) - 1e-3 * ja) / (1e-3 * na),
                     "oddness": nrm(J(-a_) + ja) / na}
                jr = J(a_)
                r["repeat"] = nrm(jr - ja) / na
                r["repeat_bitwise"] = bool(jnp.array_equal(jr, ja))
                dn, ref = np.asarray(d), np.asarray(ja + jb)
                r["per_field"] = [{"field": c, "defect_l2": float(np.linalg.norm(dn[c])),
                                   "Ja_plus_Jb_l2": float(np.linalg.norm(ref[c])),
                                   "rel": float(np.linalg.norm(dn[c]) / max(np.linalg.norm(ref[c]), 1e-300)),
                                   "max_abs_defect": float(np.abs(dn[c]).max())} for c in range(5)]
                cells, pf = _cell_locations(np.asarray(jab), ref, S, top=10)
                r["top_defect_cells"] = cells
                r["defect_per_field_normalized"] = pf
                det[tag] = r
                for k in ("additivity", "homogeneity_3", "homogeneity_1e-3", "oddness", "repeat"):
                    cd["%s_%s" % (k, tag)] = r[k]
                del ja, jb, jab, d, jr
            del v1, v2, w
            ex.update({"jvp_linearity": det, "seeds": list(SEED_LIN), "route": "fresh jax.jvp (jitted)",
                       "directions": "rand: a = v1, b = v2 random unit (seeds); fu: a = f(u)/||f(u)||, b = v1",
                       "definitions": {"additivity": "||J(a+b) - Ja - Jb|| / (||Ja|| + ||Jb||)",
                                       "homogeneity_s": "||J(s a) - s Ja|| / (s ||Ja||)",
                                       "oddness": "||J(-a) + Ja|| / ||Ja||",
                                       "repeat": "||Ja (second call) - Ja|| / ||Ja||"},
                       "top_cells_note": "top_defect_cells: value = J(a+b), reference = Ja + Jb, ranked by "
                                         "|diff| / max|reference field|"})
            row = {"status": "ok", "count_detail": cd}
        except Exception as exc:
            row, ex = _err_row(exc)
        _record(e, row, ex)
        gc.collect()

    # (2) f_lin(v) vs jax.jvp, v = f(u) and random unit v.  Runs LAST among the JVP checks (after jvp_linearity):
    #     the jvp references are pulled to host numpy and every device output of the earlier checks is released
    #     BEFORE the linearization is built (production OOMs at 128^3 with limiters on: 24 entries, chain run
    #     2026-09-26); the linearization is released right after.
    if "lin_vs_jvp" in todo:
        e = todo["lin_vs_jvp"]
        y = apply = f_lin = None
        try:
            ex = dict(base)
            dirs = (("fu", fu), ("rand", EC.random_unit(u.shape, SEED_V)))
            ref = {}
            for name, v in dirs:
                b = jax.block_until_ready(jfn(u, v))
                fin["jvp(%s)" % name] = EC.finite(b)
                ref[name] = np.asarray(b, dtype=np.float64)
                del b
            fu_host = np.asarray(fu, dtype=np.float64)
            gc.collect()
            EC.free_memory()
            ex["bytes_in_use_before_linearize"] = EC.bytes_in_use()
            ex["peak_bytes_before_linearize"] = EC.peak_bytes()
            y, apply, f_lin = EC.linearize_op(R.f, u)
            jax.block_until_ready(jax.tree_util.tree_leaves((y, f_lin)))
            ex["peak_bytes_after_linearize"] = EC.peak_bytes()
            fin["linearize y"] = EC.finite(y)
            ex["f_lin_is_Partial"] = isinstance(f_lin, jax.tree_util.Partial)
            ex["f_lin_type"] = "%s.%s" % (type(f_lin).__module__, type(f_lin).__qualname__)
            ex["f_lin_residual_bytes"] = int(sum(getattr(l, "nbytes", 0) for l in jax.tree_util.tree_leaves(f_lin)))
            ex["y_vs_f_rel_l2"] = rel_l2(np.asarray(y), fu_host)
            cd = {}
            for name, v in dirs:
                a = np.asarray(jax.block_until_ready(apply(v)), dtype=np.float64)
                b = ref[name]
                fin["f_lin(%s)" % name] = bool(np.isfinite(a).all())
                cw = cellwise(a, b, 1e-10)
                cells, per_field = _cell_locations(a, b, S, top=5)
                ex["dir_" + name] = {"rel_l2": rel_l2(a, b), **cw, "top_cells": cells, "per_field": per_field}
                cd["rel_l2_" + name] = ex["dir_" + name]["rel_l2"]
                cd["max_abs_over_maxref_" + name] = cw["max_abs_over_maxref"]
                del a
            ex["peak_bytes_after_apply"] = EC.peak_bytes()
            ex["seed_rand"] = SEED_V
            ex["apply_cache_size"] = _apply_cache_size()
            ex["reference"] = ("jax.jvp(f,(u,),(v,))[1], jitted (fresh route), computed before the linearization and "
                               "held on the host; value = f_lin(v) via linearize_op")
            row = {"status": "ok", "count_detail": cd,
                   "peak_mem_GB": None if ex["peak_bytes_after_apply"] is None else ex["peak_bytes_after_apply"] / EC.GB}
            del ref, dirs
        except Exception as exc:
            row, ex2 = _err_row(exc)
            ex = dict(locals().get("ex") or {}, **ex2)
            fin["lin_vs_jvp_failed"] = None
        y = apply = f_lin = None
        gc.collect()
        EC.free_memory()
        _record(e, row, ex)

    # (4) every output finite
    if "finite" in todo:
        e = todo["finite"]
        known = {k: v for k, v in fin.items() if v is not None}
        allf = all(known.values()) if known else None
        row = {"status": "ok" if allf else ("nonfinite" if allf is False else "error:no_outputs"),
               "count": len(known), "count_detail": {"all_finite": allf, "n_outputs_checked": len(known)}}
        ex = dict(base)
        ex["outputs"] = fin
        _record(e, row, ex)


# -------------------------------------------------------------------------------------------------------------
# M3 additivity (decision 6)
# -------------------------------------------------------------------------------------------------------------
def _m3add(S, lim, entries):
    todo = {e["term_set"]: e for e in entries}
    lane = S.lane_limiters
    lim_of = {"C": lim, "E": lim, "A": lim}
    for t in ("G", "V"):
        lim_of[t] = lane if lim == "off" else lim        # G/V are planned only with the lane setting
    F, info = {}, {}

    def fval(ts, l, heater=False):
        key = (ts, l, heater)
        if key not in F:
            R = S.residual(ts, l, heater=heater)
            F[key] = np.asarray(jax.block_until_ready(jax.jit(R.f)(S.u)), dtype=np.float64)
            info["%s_%s%s" % (ts, l, "_heater" if heater else "")] = _norms(F[key])
            if heater:
                src = R.source_array()
                src = np.asarray(src if src.shape == F[key].shape else R.interior(src), dtype=np.float64)
                F[("S",)] = src
        return F[key]

    base = {"t": S.t, "h_RK3": S.h_rk3, "state": S.state, "grid": S.grid, "limiters": lim,
            "limiters_per_set": dict(lim_of),
            "heater_note": "heater EXCLUDED from f(C) (decision 5: a source, not a flux term)"}
    if "C=E+G" in todo:
        e = todo["C=E+G"]
        try:
            fC, fE, fG = fval("C", lim_of["C"]), fval("E", lim_of["E"]), fval("G", lim_of["G"])
            ex = dict(base)
            ex["C_vs_E_plus_G"] = {"rel_l2": rel_l2(fE + fG, fC), **cellwise(fE + fG, fC, 1e-10)}
            cells, per_field = _cell_locations(fE + fG, fC, S, top=10)
            ex["C_vs_E_plus_G"].update({"top_cells": cells, "per_field": per_field})
            cd = {"rel_l2": ex["C_vs_E_plus_G"]["rel_l2"],
                  "max_abs_over_maxref": ex["C_vs_E_plus_G"]["max_abs_over_maxref"]}
            if S.has_heater:
                fCh = fval("C", lim_of["C"], heater=True)
                src = F[("S",)]
                ex["C_heater_minus_S_vs_E_plus_G"] = {"rel_l2": rel_l2(fE + fG, fCh - src),
                                                      **cellwise(fE + fG, fCh - src, 1e-10)}
                ex["C_heater_minus_C_vs_S"] = {"rel_l2": rel_l2(fCh - fC, src)}
                cd["rel_l2_heater_minus_S"] = ex["C_heater_minus_S_vs_E_plus_G"]["rel_l2"]
            if lim == "off":
                g_off = fval("G", "off")
                ex["G_on_vs_G_off"] = {"rel_l2": rel_l2(g_off, fG), "max_abs_diff": float(np.abs(g_off - fG).max()),
                                       "bitwise_equal": bool(np.array_equal(g_off, fG))}
                cd["G_on_vs_off_rel_l2"] = ex["G_on_vs_G_off"]["rel_l2"]
            ex["norms"] = dict(info)
            row = {"status": "ok" if all(v["finite"] for v in info.values()) else "nonfinite", "count_detail": cd}
        except Exception as exc:
            row, ex = _err_row(exc)
        _record(e, row, ex)
    if "E=A+V" in todo:
        e = todo["E=A+V"]
        try:
            fE, fA, fV = fval("E", lim_of["E"]), fval("A", lim_of["A"]), fval("V", lim_of["V"])
            ex = dict(base)
            ex["E_vs_A_plus_V"] = {"rel_l2": rel_l2(fA + fV, fE), **cellwise(fA + fV, fE, 1e-10)}
            cells, per_field = _cell_locations(fA + fV, fE, S, top=10)
            ex["E_vs_A_plus_V"].update({"top_cells": cells, "per_field": per_field})
            cd = {"rel_l2": ex["E_vs_A_plus_V"]["rel_l2"],
                  "max_abs_over_maxref": ex["E_vs_A_plus_V"]["max_abs_over_maxref"]}
            if lim == "off":
                v_off = fval("V", "off")
                ex["V_on_vs_V_off"] = {"rel_l2": rel_l2(v_off, fV), "max_abs_diff": float(np.abs(v_off - fV).max()),
                                       "bitwise_equal": bool(np.array_equal(v_off, fV))}
                cd["V_on_vs_off_rel_l2"] = ex["V_on_vs_V_off"]["rel_l2"]
            ex["norms"] = dict(info)
            row = {"status": "ok" if all(v["finite"] for v in info.values()) else "nonfinite", "count_detail": cd}
        except Exception as exc:
            row, ex = _err_row(exc)
        _record(e, row, ex)


# -------------------------------------------------------------------------------------------------------------
def run_group(group, entries, ctx):
    gid, p = group["gid"], group["params"]
    kind = gid.split("|")[0]
    if kind.endswith("ST") and p.get("stable_tangent"):   # M2iST / M2iiST / M3ST: same protocol, stable-tangent JVP (supervisor edit)
        kind = kind[:-2]
    try:
        S = EC.State(p["state"], p["grid"])
    except Exception as exc:
        for e in entries:
            _record(e, *_err_row(exc))
        return
    print("== m_time %s: state %s_%d t=%.10g h_RK3=%.6e" % (gid, S.state, S.grid, S.t, S.h_rk3), flush=True)
    if kind == "M1":
        _m1(S, p["term_set"], p["limiters"], entries)
    elif kind == "M2i":
        _m2i(S, p["term_set"], p["limiters"], entries)
    elif kind == "M2ii":
        _m2ii(S, p["term_set"], p["limiters"], entries)
    elif kind == "M3":
        _m3(S, p["term_set"], p["limiters"], entries)
    elif kind == "M3add":
        _m3add(S, p["limiters"], entries)
    else:
        raise ValueError(gid)
