"""E11 Track D worker: one plan group (one cell, or the hot-bump build) in a fresh process.  Imports jax -> Slurm GPU jobs
only, NEVER the login node.      python d_worker.py --group <group id from d_paths.py --groups>

Imports READ-ONLY (nothing is ever written into E8 or E8b):
  * E8 production code (experiments/E8_implicit_slope_first_march/code) through e8b_gpu._jax_imports (the E8b loader),
    then E8's module-level output paths are redirected IN MEMORY to E11/results/trackD (so e8_worker.write_step and
    every other E8 helper write only here);
  * e8b_gpu2.build_hotcond (E8b Addendum 2, Part 4): the hot conduction-bump builder, with its output folder pointed IN
    MEMORY at E11/results/trackD/states (its module globals are set here instead of calling e8b_gpu2._imports, so
    the E9 import that E8b needed for its Part 3 is not made).
The scheme is e8_step.Step8 unchanged (E8 production: option-B weights, no top rung, exact-L predictor tau_P = 1e-3, A
frozen at u_n with two FD products, heat-only preconditioner, FGMRES(10), tau_in = 1e-3, S0 stop, FD slope c = 1e-7),
stepped by e8_worker.step_once unchanged.

run_cell is a copy of e8_worker.run_march (E8 sha in PROVENANCE) with three changes, all listed as deviations:
  (1) the half-step RK3 march that run_march carries alongside the reference for the reference's own error at EVERY
      step is dropped (it doubles the reference cost: 2 x M x steps RK3 steps; at M = 3000 that alone is > 1 GPU-hour);
      instead the reference's own error is measured at step 1 only (RK3 at h_RK3/2 over one dt from the same u_n);
  (2) the run-time spectra at the stored state (Arnoldi-40 of J_G for z_L, of the FD J - J_G for |z_N|, as in
      e8b_gpu2.build_hotcond / e8_worker.run_G_ARN) are measured and recorded next to the pre-registered values;
  (3) first-failure bookkeeping is added (first non-finite step + stage + cell; first capped / stalled / not converged
      step; first step with min rho, p or T <= 0 in u_{n+1}; no clipping anywhere), plus wall times of the scheme steps
      and of the reference.  Every other line (start history, warm-up step, per-step record fields) is run_march's.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d_paths as D

MAX_ATTEMPTS = 2


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(D.LOGS, exist_ok=True)
    with open(os.path.join(D.LOGS, "progress.log"), "a") as fh:
        fh.write("%s [%s] %s\n" % (_now(), os.environ.get("SLURM_JOB_ID"), msg))
    print(msg, flush=True)


def _sha(p):
    try:
        return hashlib.sha256(open(p, "rb").read()).hexdigest()
    except Exception as ex:
        return "unreadable: %s" % ex


def code_shas():
    out = {}
    for d, tag in ((HERE, "E11/code/trackD"), (D.E8_CODE, "E8/code"), (D.E8B_CODE, "E8b/code"), (D.E10_CODE, "E10/code")):
        for f in sorted(os.listdir(d)):
            if f.endswith(".py") or f.endswith(".json"):
                out["%s/%s" % (tag, f)] = _sha(os.path.join(d, f))
    return out


# ================================================================================================ jax part
def _imports():
    global np, P, C, S6, S8, WK, E, jax, jnp, f_, _n2, ST, G, G2
    sys.path.insert(0, D.E8B_CODE)
    import e8b_gpu as G
    G._jax_imports()                                          # E8 production modules (read-only)
    np, P, C, S6, S8, WK, E, jax, jnp, f_, _n2 = (G.np, G.P, G.C, G.S6, G.S8, G.WK, G.E, G.jax, G.jnp, G.f_, G._n2)
    for k, v in (("RESULTS_DIR", D.RES), ("ENTRIES_DIR", os.path.join(D.RES, "e8_redirect_entries")),
                 ("HIST_DIR", os.path.join(D.RES, "histories")), ("STEPS_DIR", D.STEPS),
                 ("ATTEMPTS_DIR", os.path.join(D.RES, "e8_redirect_attempts")),
                 ("CLAIMS_DIR", os.path.join(D.RES, "e8_redirect_claims")), ("LOGS_DIR", D.LOGS),
                 ("PROGRESS_LOG", os.path.join(D.LOGS, "e8_steps.log")), ("REPORT_DIR", os.path.join(D.E11, "report")),
                 ("STOP_FILE", D.STOP)):
        setattr(P, k, v)                                      # in-memory redirect: E8 / E8b files never written
    for k, v in D.NEW_CFG.items():
        assert P.NEW.get(k) == v, ("E8 production configuration changed", k, P.NEW.get(k), v)
    import e6_state as ST
    ST.STATES["HOTCOND"] = {"source": "e8", "limiters": "on", "heater": False}
    import e8b_gpu2 as G2                                     # module import only (no jax, no writes)


PC = {"installed": "production", "arm": None, "inst": None}


def install_l6c():
    """Follow-up D-6c: the heat preconditioner = E10's selectable preconditioner "l6c", built by E10's own code path
    (e10_prec.install("l6c") -> e10_lev6.make_mheat, arm 6c: production L_kappa factor + one exact-L Richardson
    correction per factor), imported read-only.  e10_prec.install puts the class into e10_reuse.MHeat (the reuse step's
    module global); the plain production step e8_step.Step8 resolves MHeat through e8_step's module global, so the SAME
    class is also assigned there (exactly what e10_lev6.run_cell does: S8.MHeat = MHeatX).  A one-line subclass only
    records the instance of each step, so the exact-L applications of M^-1 (n_Lx) can be counted; apply() is E10's."""
    sys.path.insert(0, D.E10_CODE)
    import e10_gpu as G10
    G10._jax_imports(redirect=False)                          # same E8 modules (already loaded); E8 paths stay ours
    import e10_prec
    arm = e10_prec.install("l6c")
    Base = G10.R.MHeat
    assert getattr(Base, "arm", None) is not None and Base.arm[0] == "6c", ("l6c install", getattr(Base, "arm", None))

    class MHeatL6cRec(Base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            PC["inst"] = self
    MHeatL6cRec.arm = Base.arm
    S8.MHeat = MHeatL6cRec
    PC.update(installed="l6c", arm=list(arm), base_class="%s.%s" % (Base.__module__, Base.__qualname__),
              e10_prec_sha256=_sha(os.path.join(D.E10_CODE, "e10_prec.py")),
              e10_lev6_sha256=_sha(os.path.join(D.E10_CODE, "e10_lev6.py")))
    return arm


def guarded(fn, *a):
    t0 = time.perf_counter()
    try:
        row = fn(*a)
    except Exception as ex:
        tb = traceback.format_exc()
        print("== raised:\n%s" % tb, flush=True)
        st = E.classify(ex)
        row = {"status": "OOM" if st == "OOM" else ("nonfinite" if isinstance(ex, FloatingPointError)
                                                    else "error:%s" % type(ex).__name__),
               "error": E.short_error(ex), "traceback": tb[-3000:]}
        gc.collect()
    row.setdefault("entry_wall_s", time.perf_counter() - t0)
    return row


def write(eid, row, extra=None):
    os.makedirs(D.ENT, exist_ok=True)
    rec = {"entry_id": eid, "row": WK._py(row), "extra": WK._py(extra or {}), "job_id": os.environ.get("SLURM_JOB_ID"),
           "finished_utc": _now(), "code_sha256": code_shas()}
    p = D.epath(eid)
    if os.path.exists(p):
        raise FileExistsError(eid)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    log("recorded %s status=%s" % (eid, row.get("status")))


# ------------------------------------------------------------------------------------------------ spectra
def spectra(cx):
    """Arnoldi-40 at the stored state: J_G (exact heat Jacobian) -> lambda_L; FD (J - J_G) -> lambda_N (unscaled)."""
    ops, u = cx.ops, cx.S.u
    unl2 = f_(_n2(u))
    f0, g0 = S6.sync(ops._f(u)), S6.sync(ops._fG(u))
    t0 = time.perf_counter()
    rL = WK._arnoldi_ritz(lambda v: ops._jG(u, v), u, 40, 7001)
    rN = WK._arnoldi_ritz(lambda v: WK.fd_prod(ops._f, u, f0, v, unl2) - WK.fd_prod(ops._fG, u, g0, v, unl2), u, 40, 7001)
    keep = ("steps", "extreme", "extreme_abs", "extreme_residual", "extreme_rel_residual")
    return {"lambda_L": {k: rL[k] for k in keep}, "lambda_N": {k: rN[k] for k in keep},
            "min_re_ritz_L": min(z[0] for z in rL["ritz"]), "wall_s": time.perf_counter() - t0,
            "at": "stored state (t_state), Arnoldi 40 vectors, seed 7001 (as e8b_gpu2.build_hotcond)"}


# ------------------------------------------------------------------------------------------------ hot bump build
def run_build():
    G2.np, G2.P, G2.C, G2.S6, G2.S8, G2.WK, G2.E, G2.jax, G2.jnp, G2.f_, G2._n2, G2.ST = (
        np, P, C, S6, S8, WK, E, jax, jnp, f_, _n2, ST)
    G2.E8_STATES_ORIG = P.E8_STATES                           # E8's states folder (only Q1a_64 is read: source e4)
    G2.STATES2 = D.STATES                                     # the builder writes HOTCOND_64 here (in-memory pointer)
    G2.P4_M = tuple(int(c["M"]) for c in D.cells() if c["track"] == "D3")
    E.assert_l40s()
    row = G2.build_hotcond()
    mine = json.load(open(os.path.join(D.STATES, "HOTCOND_64", "output", "state.json")))
    try:
        theirs = json.load(open(os.path.join(D.E8B_HOTCOND, "output", "state.json")))
        row["crosscheck_E8b_state"] = {"u_sha256_equal": mine.get("u_sha256") == theirs.get("u_sha256"),
                                       "u_sha256_mine": mine.get("u_sha256"), "u_sha256_E8b": theirs.get("u_sha256"),
                                       "h_RK3_mine": mine.get("h_RK3"), "h_RK3_E8b": theirs.get("h_RK3")}
    except Exception as ex:
        row["crosscheck_E8b_state"] = "unreadable: %s" % ex
    row["builder"] = "e8b_gpu2.build_hotcond (read-only import), output folder redirected in memory to %s" % D.STATES
    return row


# ------------------------------------------------------------------------------------------------ the march
def run_cell(cx, e, spec):
    """Copy of e8_worker.run_march with the three changes listed in the module doc."""
    M, c, nst = float(e["M"]), e["cfg"], int(e["nsteps"])
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    hs = dt / ns
    un1 = cx.S.u
    t_ref = 0.0
    t0r = time.perf_counter()
    hist0 = cx.start_hist(un1, cx.march_rk3(un1, ns, hs))
    t_ref += time.perf_counter() - t0r
    t0w = time.perf_counter()
    WK.step_once(cx, {"cfg": c}, hist0, dt, phase_diag=False)          # untimed warm-up step (compilation), discarded
    warm = time.perf_counter() - t0w
    hist = dict(hist0)
    uref = hist0["un"]
    t0r = time.perf_counter()
    uhalf1 = cx.march_rk3(uref, 2 * ns, hs / 2)                       # reference's own error, step 1 only
    t_ref += time.perf_counter() - t0r
    p0 = S6.phys(hist0["un"], *cx.gas)
    steps = []
    status, n_nc, prev_err = "ok", 0, None
    first = {"nonfinite": None, "capped": None, "stalled": None, "not_converged": None, "nonpositive": None}
    t_scheme = 0.0
    for k in range(1, nst + 1):
        ts = time.perf_counter()
        un_new, fn_new, info, nrm, st = WK.step_once(cx, {"cfg": c}, hist, dt)
        t_scheme += time.perf_counter() - ts
        t0r = time.perf_counter()
        uref_new = cx.march_rk3(uref, ns, hs)
        t_ref += time.perf_counter() - t0r
        isf = bool(S6._isfin(un_new))
        fin = isf and info["status"] != "nonfinite"
        err = nrm(un_new - uref_new) if isf else None
        err_rn = S6.Norm(uref_new)(un_new - uref_new) if isf else None
        ratio = (err / prev_err) if (err is not None and prev_err is not None and np.isfinite(err)
                                     and np.isfinite(prev_err) and prev_err > 0) else None
        nL = info.get("n_L") or 0
        nLk = info.get("n_Lk") or 0
        nLx = int(getattr(PC["inst"], "n_Lx", 0) or 0) if PC["installed"] == "l6c" else 0
        rec = {"step": k, "t_over_hrk3_from_un": k * M, "prec": PC["installed"], "n_Lx_precond": nLx, "finite": fin, "status": info["status"],
               "stop_fired": info["stop_fired"],
               "converged": bool(info["status"] == "ok" and not info.get("capped") and not info.get("stalled")),
               "capped": info.get("capped"), "capped_pass_cap": info.get("capped_pass_cap"),
               "capped_inner_any": info.get("capped_inner_any"), "stalled": info.get("stalled"),
               "passes": info["m_outer"], "inner_its_per_pass": [o.get("fgmres_its") for o in info["outer"]],
               "cg_its_total": info.get("cg_its_total"), "G0_abs": info["G0"], "G_norms": info["G_norms"],
               "G_final_over_G0": (info["G_norms"][-1] / info["G0"]) if (info["G0"] and np.isfinite(info["G0"])) else None,
               "floor": info.get("S0_floor"), "floor_over_G0": info.get("S0_floor_over_G0"),
               "dist_uP": info.get("dist_uP"), "phys_uP": info.get("phys_uP"), "phys_u_next": info.get("phys_u_next"),
               "first_nonfinite": info.get("first_nonfinite_any") or info.get("first_nonfinite"),
               "first_nonfinite_krylov": info.get("first_nonfinite_krylov"),
               "step_err": err, "step_err_refnorm": err_rn, "err_ratio": ratio,
               "rk3_ref_err_est": (nrm(uref_new - uhalf1) if k == 1 else None), "phys_ref": S6.phys(uref_new, *cx.gas),
               "n_f": info["n_f"], "n_L": nL, "n_Lk": nLk, "fgmres_its_total": info.get("fgmres_its_total"),
               "cost_tf_counted": info["n_f"] + WK.COST_L * (nL + nLx) + WK.COST_LK * nLk,
               "t_step_s": info["t_step_s"], "t_step_over_tf": info["t_step_s"] * 1e3 / cx.t_f,
               "cost_split_tf": {kk: v * 1e3 / cx.t_f for kk, v in (info.get("cost_split_s") or {}).items()},
               "chord_products_tf": (info.get("A_s") or 0.0) * 1e3 / cx.t_f,
               "precond_cg_tf": (info.get("Minv_s") or 0.0) * 1e3 / cx.t_f,
               "rk3_cost_tf_same_time": 3.0 * M,
               "pred": info.get("pred"), "passes_detail": [
                   {kk: o.get(kk) for kk in ("k", "fgmres_its", "fgmres_status", "G_norm", "G_over_G0", "ratio",
                                             "delta_norm", "thr_S0", "S0_floor", "would_stop", "phys_u_k")}
                   for o in info["outer"]],
               "mass_drift": None, "energy_drift": None}
        if isf:
            ph = S6.phys(un_new, *cx.gas)
            rec["mass_drift"] = (ph["mass"] - p0["mass"]) / p0["mass"]
            rec["energy_drift"] = (ph["energy"] - p0["energy"]) / p0["energy"]
            pn = rec["phys_u_next"] or {}
            if first["nonpositive"] is None and any((pn.get(q) is not None and pn.get(q) <= 0.0)
                                                    for q in ("min_rho", "min_p", "min_T")):
                first["nonpositive"] = {"step": k, "phys_u_next": pn}
        if not fin and first["nonfinite"] is None:
            first["nonfinite"] = {"step": k, "stage": (rec["first_nonfinite"] or {}).get("phase"),
                                  "detail": rec["first_nonfinite"], "krylov": rec["first_nonfinite_krylov"]}
        for kk, cond in (("capped", rec["capped"]), ("stalled", rec["stalled"]),
                         ("not_converged", fin and not rec["converged"])):
            if cond and first[kk] is None:
                first[kk] = {"step": k, "status": rec["status"], "stop_fired": rec["stop_fired"],
                             "passes": rec["passes"], "G_final_over_G0": rec["G_final_over_G0"]}
        WK.write_step(e, k, rec)
        steps.append(rec)
        if not fin:
            status = "nonfinite"
            break
        if not rec["converged"]:
            n_nc += 1
        prev_err = err
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": un_new,
                "fn": fn_new}
        uref = uref_new
        gc.collect()
    if status == "ok" and n_nc:
        status = "not_converged"
    fin_steps = [s for s in steps if s["finite"]]
    row = {"status": status, "track": e["track"], "state": cx.state, "grid": cx.grid, "h_mult": M, "dt": dt,
           "h_rk3": h, "nsub_ref": ns, "cfg": c, "label": e["label"], "pre": e["pre"], "spectra": spec,
           "z_runtime": {"z_L": [M * h * spec["lambda_L"]["extreme"][0], M * h * spec["lambda_L"]["extreme"][1]],
                         "abs_z_N_max": M * h * spec["lambda_N"]["extreme_abs"]} if spec else None,
           "n_steps_done": len(steps), "n_steps_planned": nst, "sim_time_planned": nst * dt,
           "sim_time_done": len(fin_steps) * dt,
           "n_capped": sum(1 for s in steps if s["capped"]), "n_stalled": sum(1 for s in steps if s["stalled"]),
           "n_converged": sum(1 for s in steps if s["converged"]),
           "all_finite_and_converged": bool(len(steps) == nst and all(s["finite"] and s["converged"] for s in steps)),
           "nonfinite_at_step": next((s["step"] for s in steps if not s["finite"]), None), "first": first,
           "t_f_job_ms": cx.t_f, "warmup_s": warm, "wall_scheme_s": t_scheme, "wall_reference_s": t_ref,
           "steps": steps, "peak_mem_GB": (E.peak_bytes() or 0) / 1e9,
           "preconditioner": {k: v for k, v in PC.items() if k != "inst"}}
    return row


def run_group(gid):
    groups = {g.replace("|", "__"): ents for g, ents in D.plan()}
    ents = groups[gid]
    if all(D.done(x) for x in ents):
        return
    os.makedirs(D.ATT, exist_ok=True)
    ap = os.path.join(D.ATT, gid + ".json")
    A = json.load(open(ap)) if os.path.exists(ap) else {"n": 0, "history": []}
    if A["n"] >= MAX_ATTEMPTS:
        for x in ents:
            if not D.done(x):
                os.makedirs(D.ENT, exist_ok=True)
                rec = {"entry_id": x, "row": {"status": "wall_limit_or_crash", "attempts": A}, "finished_utc": _now()}
                p = D.epath(x)
                json.dump(rec, open(p + ".tmp", "w"), indent=1)
                os.replace(p + ".tmp", p)
                log("recorded %s status=wall_limit_or_crash after %d attempts" % (x, A["n"]))
        return
    A["n"] += 1
    A["history"].append({"job": os.environ.get("SLURM_JOB_ID"), "start": _now()})
    json.dump(A, open(ap + ".tmp", "w"), indent=1)
    os.replace(ap + ".tmp", ap)
    _imports()
    E.assert_l40s()
    if gid == "D3build":
        write("D|D3|build", guarded(run_build))
        return
    e = next(c for c in D.cells() if c["entry_id"] == ents[0])
    if e["state"] == "HOTCOND":
        b = D.load("D|D3|build")
        if not b or b["row"].get("status") != "ok":
            write(e["entry_id"], {"status": "not_run:%s" % ((b or {}).get("row", {}).get("status", "build_missing"))})
            return
        P.E8_STATES = D.STATES
    if e.get("prec") == "l6c":
        try:
            install_l6c()
        except Exception as ex:
            write(e["entry_id"], {"status": "error:l6c_install:%s" % type(ex).__name__, "error": E.short_error(ex),
                                  "traceback": traceback.format_exc()[-3000:]})
            return
    log("start %s (preconditioner %s)" % (e["entry_id"], PC["installed"]))
    try:
        cx = WK.Ctx(e["state"], e["grid"])
    except Exception as ex:
        write(e["entry_id"], {"status": "error:context:%s" % type(ex).__name__, "error": E.short_error(ex),
                              "traceback": traceback.format_exc()[-3000:]})
        return
    h_rel = abs(cx.S.h_rk3 - e["pre"]["h_rk3"]) / e["pre"]["h_rk3"]
    if h_rel > 1e-3:                                          # a different state than the one the plan was made for
        write(e["entry_id"], {"status": "not_run:h_rk3_mismatch", "h_rk3_state": cx.S.h_rk3, "h_rk3_plan": e["pre"]["h_rk3"]})
        return
    spec = guarded(spectra, cx)
    spec_ok = spec if "lambda_L" in spec else None
    row = guarded(run_cell, cx, e, spec_ok)
    row.setdefault("spectra_raw", spec)
    row["h_rk3_rel_diff_vs_plan"] = h_rel
    write(e["entry_id"], row, {"unit": cx.unit})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    a = ap.parse_args()
    t0 = time.perf_counter()
    run_group(a.group)
    print("== group %s done in %.1f s" % (a.group, time.perf_counter() - t0), flush=True)


if __name__ == "__main__":
    main()
