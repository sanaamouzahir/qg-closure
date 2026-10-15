"""WRES laptop driver (CPU, float64): identity, f-law and one-step-difference checks of the WENO residual arms of
e31_run.py (+fwr_p, +fwr_n, +fwr_fix, +sweno<k>) on the real 64^3 states.  E35's laptop machinery is imported through
e36_lap (every output root re-pointed into experiments/E36_exact_product_variant); nothing of E35 is written.

  python e36_wres_lap.py beta <case> <out.json>                     beta statistics of the WENO5-Z inputs at u0 and
                                                                    the f change of +sweno<k>, k = 2..8 (choice of
                                                                    delta_w; one-step difference h_RK3 ||df||)
  python e36_wres_lap.py wz <case> <M> <nint> <arm> <out.json>      short march, +weno5z +e36, arm in
                                                                    base | fwroff | swenooff | fwr_p | fwr_n | fwr_fix
                                                                    | sweno<k>  ('*off': the WRES wrapper installed,
                                                                    switch off: must equal base bitwise); the state
                                                                    after every step is saved (data/wres/...)
  python e36_wres_lap.py fdreal <case> <out.json>                   Jacobian consistency of the frozen-weight
                                                                    residual on the real state: frozen tangent vs
                                                                    central FD of f_frz(.; W) (weights at u0 and at a
                                                                    perturbed state)
  python e36_wres_lap.py eval                                       verdicts -> results/checks/wres/lap_wres.json
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e36_lap as LAP      # noqa: E402  (re-points E35's roots into E36; sets JAX_PLATFORMS=cpu before jax)

C = LAP.C
CHK = os.path.join(C.RESULTS, "checks", "wres")
DATAW = os.path.join(C.DATA, "wres")
ARMS = ("base", "fwroff", "swenooff", "fwr_p", "fwr_n", "fwr_fix")


def arm_ok(arm):
    return arm in ARMS or (arm.startswith("sweno") and arm[5:].isdigit())


def wres_setup(R31, cx, case, arm):
    """The E36 + WRES part of e31_run.run_entry in its order after the context: WRES install (before any tangent is
    traced), tangent cost, exact-slope start quotient, instruments."""
    assert arm_ok(arm), arm
    R31.E36.update(xtan=True, xslope=True, on=True, mech=False, lin=False, start_tan=0)
    R31.FW.update(on=False, hllc=False, active=False, hllc_active=False, jC=None)
    R31.FWR.update(on=False, enabled=False, src=None, fix=False, W=None, armed=False, step=None, pred_override=None)
    R31.SWENO.update(on=False, delta=None, k=None)
    info = None
    if arm in ("fwroff", "fwr_p", "fwr_n", "fwr_fix"):
        a = "fwr_p" if arm == "fwroff" else arm
        src, fix = R31.FWR_ARMS[a]
        R31.FWR.update(on=True, enabled=(arm != "fwroff"), src=src, fix=fix)
        info = R31.install_fwr(cx)
        R31.install_fwr_predictor()
        info["cost"] = R31.fwr_cost(cx, n=3)
        info["installed_but_off"] = arm == "fwroff"
    elif arm == "swenooff":
        info = R31.install_sweno(cx, None)
    elif arm.startswith("sweno"):
        info = R31.install_sweno(cx, R31.sweno_k(arm))
    tcost = R31.tangent_cost(cx, n=3)
    R31.E36["unit"] = tcost

    def jf_tan(u, fu):
        if R31.E36.get("count_start"):
            R31.E36["start_tan"] += 1
        return cx.ops._jC(u, fu)
    cx.jf = jf_tan
    R31.INSTR["on"] = True
    ins = R31.install_instruments36(cx, hllc=(case in R31.E36_WENO))
    return {"wres": info, "tangent_cost": tcost, "instruments": ins}


def boot(tag, case, arm):
    R31 = C.bootstrap(tag)
    cx, binfo = C.base_install(R31, case, "weno5z")
    binfo["e36_wres"] = wres_setup(R31, cx, case, arm)
    return R31, cx, binfo


# ------------------------------------------------------------------------------------------------ beta / sweno choice
def job_beta(case, outp):
    import numpy as np
    R31 = C.bootstrap("wres_beta_" + case)
    cx, binfo = C.base_install(R31, case, "weno5z")
    Z = R31.Z
    jax, jnp = Z.jax, Z.jnp
    RC = cx.ops.RC
    rs = RC.ss.convective_flux_solver.reconstruction_stencil
    assert type(rs).__name__ == "WENO5Z", type(rs).__name__
    prev = rs.reconstruct_xi
    box = {"on": False, "b": []}

    def capb(buffer, axis, j, dx=None, **kw):
        if box["on"]:
            box["b"].append(jnp.stack(rs.smoothness(*[buffer[s] for s in rs.s_[j][axis]])))
        return prev(buffer, axis, j, dx=dx, **kw)
    rs.reconstruct_xi = capb

    def g(u):
        box.update(on=True, b=[])
        try:
            out = RC.f(u)
            bs = tuple(box["b"])
        finally:
            box["on"] = False
        return out, bs
    u0 = cx.S.u
    f0, bs = jax.jit(g)(u0)
    rs.reconstruct_xi = prev
    b = np.concatenate([np.asarray(x).reshape(3, -1) for x in bs], axis=1)
    d02 = np.abs(b[0] - b[2])
    qs = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999]
    out = {"case": case, "u0_shape": list(u0.shape), "n_outputs": int(b.shape[1]),
           "beta_all_quantiles": {str(q): float(np.quantile(b, q)) for q in qs},
           "beta_min_quantiles": {str(q): float(np.quantile(b.min(axis=0), q)) for q in qs},
           "abs_b0_minus_b2_quantiles": {str(q): float(np.quantile(d02, q)) for q in qs},
           "frac_beta_min_below": {"%.0e" % t: float(np.mean(b.min(axis=0) < t)) for t in
                                   (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2)},
           "frac_abs_b0_b2_below": {"%.0e" % t: float(np.mean(d02 < t)) for t in (1e-12, 1e-8, 1e-6, 1e-4, 1e-2)}}
    del bs, b, d02
    # f change of +sweno<k> at u0, one installation, delta switched per k (SWENO['delta'] read at trace; caches cleared)
    f_ref = np.asarray(cx.ops._f(u0))
    nrm = R31.Z.S6.Norm(u0)
    R31.install_sweno(cx, 6)
    ch = {}
    for k in (2, 3, 4, 5, 6, 7, 8):
        R31.SWENO.update(delta=10.0 ** (-k), k=k)
        jax.clear_caches()
        fk = jax.jit(RC.f)(u0)
        dfn = float(nrm(fk - jnp.asarray(f_ref)))
        ch["k%d" % k] = {"delta_w": 10.0 ** (-k),
                         "f_rel_change_L2": float(np.linalg.norm(np.asarray(fk) - f_ref) / np.linalg.norm(f_ref)),
                         "f_change_scheme_norm": dfn, "f_scheme_norm": float(nrm(jnp.asarray(f_ref))),
                         "one_step_diff_h_rk3_times_df": dfn * float(cx.S.h_rk3)}
        del fk
    out["sweno_f_change"] = ch
    out["h_rk3"] = float(cx.S.h_rk3)
    out["note"] = ("one_step_diff = h_RK3 * ||f_sweno(u0) - f(u0)|| (scheme norm): the leading-order change of one "
                   "step of size h_RK3; compare with the WENO5-Z temporal error bars (cloud 9.84e-9 per 400 h) and "
                   "the march-level difference from the wz runs (eval)")
    out["code_sha256"] = C.code_shas()
    C.atomic_json(outp, out)
    print(json.dumps(out, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ short marches
def job_wz(case, M, nint, arm, outp):
    import numpy as np
    R31, cx, binfo = boot("wres_wz_%s_x%s_%s" % (case, M, arm), case, arm)
    orig = R31.run_one_step
    fps, ins = [], []
    sdir = os.path.join(DATAW, "%s_x%s_%s" % (case, M, arm))
    os.makedirs(sdir, exist_ok=True)

    def wrapper(S, cx_, hist, dt, mem, e_hist, j, M_):
        out = orig(S, cx_, hist, dt, mem, e_hist, j, M_)
        u, fu, q, info, mo, rec, st = out
        k = len(fps)
        fps.append(R31.step_fingerprint(u, fu, q, rec, mo, info))
        np.save(os.path.join(sdir, "u_%02d.npy" % k), np.asarray(u))
        return out
    orig_post = R31.post_step

    def post(S, st, rec, fam, ramp=False):
        r = orig_post(S, st, rec, fam, ramp)
        ins.append({"j": rec.get("j"), "ramp": ramp, "instr": rec.get("instr"), "n_tan": rec.get("n_tan"),
                    "n_f": rec.get("n_f"), "f_law": rec.get("f_law"), "fwr": rec.get("fwr"),
                    "fwr_f_extra_eq": rec.get("fwr_f_extra_eq"), "passes": rec.get("passes"),
                    "stop": rec.get("stop_fired"), "G_over_G0": rec.get("G_final_over_G0")})
        return r
    R31.run_one_step, R31.post_step = wrapper, post
    t0 = time.perf_counter()
    row = R31.march(cx, case, M, nint, "WRESLAP|%s|x%s|%s" % (case, M, arm), "base", "ramp", set())
    acc = R31.e36_accounting(row, R31.CASES31[case]["fam"], R31.E36["unit"])
    res = {"case": case, "M": M, "nint": nint, "arm": arm, "status": row.get("status"), "fingerprints": fps,
           "instr": ins, "accounting": acc, "base_info": binfo, "wall_s": time.perf_counter() - t0,
           "peak_rss_gb": C.peak_rss_gb(), "state_dir": sdir, "code_sha256": C.code_shas()}
    C.atomic_json(outp, res)
    print("WZ %s x%s %s: %d steps status %s laws %s peak %.2f GB" % (
        case, M, arm, len(fps), row.get("status"), [(x["f_law"] or {}).get("ok") for x in ins],
        res["peak_rss_gb"] or -1))
    return 0


# ------------------------------------------------------------------------------------------------ real-state FD test
def _finite_min(tab, what):
    """min over the FINITE entries only (builtin min() returns NaN when NaN comes first: L016). Raises when no
    entry is finite, so a NaN can never become the verdict."""
    import numpy as np
    fin = [x for x in tab.values() if np.isfinite(x)]
    if not fin:
        raise RuntimeError("fdreal %s: no finite FD error in %r" % (what, tab))
    return min(fin)


def _order_fit(tab):
    """log-log slope of the finite FD errors vs h (2 = smooth central FD; 1 = kinks crossed in O(h) cells)."""
    import numpy as np
    hs = [(float(k), x) for k, x in tab.items() if np.isfinite(x) and x > 0]
    if len(hs) < 2:
        return None
    a = np.log10(np.array(hs))
    return float(np.polyfit(a[:, 0], a[:, 1], 1)[0])


def _fd_nonfinite_diag(u0, v, h, fp, fm):
    """Why f(u0 +- h v) is not finite: admissibility of the perturbed states (density and rho*e = E - |m|^2/(2 rho),
    both gamma-free) and the count of non-finite f entries."""
    import numpy as np
    d = {}
    for sgn, fx in (("+", fp), ("-", fm)):
        u = np.asarray(u0) + (1.0 if sgn == "+" else -1.0) * h * np.asarray(v)
        rho = u[0]
        rhoe = u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho
        fx = np.asarray(fx)
        d[sgn] = {"min_rho": float(rho.min()), "n_rho_le0": int((rho <= 0).sum()),
                  "min_rhoe": float(rhoe.min()), "n_rhoe_le0": int((rhoe <= 0).sum()),
                  "n_f_nonfinite": int((~np.isfinite(fx)).sum())}
    u = np.asarray(u0)
    d["u0"] = {"min_rho": float(u[0].min()),
               "min_rhoe": float((u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / u[0]).min())}
    return d


def job_fdreal(case, outp):
    import numpy as np
    R31 = C.bootstrap("wres_fdreal_" + case)
    cx, binfo = C.base_install(R31, case, "weno5z")
    R31.FWR.update(on=True, enabled=True, src="p", fix=False, W=None)
    info = R31.install_fwr(cx)
    Z = R31.Z
    jnp = Z.jnp
    u0 = cx.S.u
    rng = np.random.RandomState(5)
    nrm = Z.S6.Norm(u0)
    s = np.max(np.abs(np.asarray(u0).reshape(5, -1)), axis=1).reshape((5,) + (1,) * (u0.ndim - 1))
    v = jnp.asarray(rng.randn(*u0.shape) * s)                 # direction scaled per variable (scheme-norm O(1))
    out = {"case": case, "install_info": info, "tests": {}}
    for tag, upert in (("weights_at_u0", None), ("weights_at_perturbed_state", 1e-3)):
        if upert is None:
            uw = u0
        else:
            f0 = cx.ops._f(u0)
            uw = u0 + upert * float(cx.S.h_rk3) * 100.0 * f0       # a nearby state along the flow (as u^P vs u_n)
        _, W = R31.FWR["wcap"](uw)
        jv = R31.FWR["jC"](u0, v, W)
        nj = float(nrm(jv))
        if not (np.isfinite(nj) and nj > 0):
            raise RuntimeError("fdreal %s: frozen tangent norm not finite/positive: %r" % (tag, nj))
        tab, nonfin = {}, {}
        for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
            fp, fm = R31.FWR["f"](u0 + h * v, W), R31.FWR["f"](u0 - h * v, W)
            fd = (fp - fm) / (2 * h)
            tab["%.0e" % h] = float(nrm(fd - jv)) / nj
            if not np.isfinite(tab["%.0e" % h]):
                nonfin["%.0e" % h] = _fd_nonfinite_diag(u0, v, h, fp, fm)
        jl = cx.ops._jC(u0, v)
        tabl = {}
        for h in (1e-4, 1e-6, 1e-8):
            fd = (cx.ops._f(u0 + h * v) - cx.ops._f(u0 - h * v)) / (2 * h)
            tabl["%.0e" % h] = float(nrm(fd - jl)) / float(nrm(jl))
        out["tests"][tag] = {"frozen_fd_rel_err_by_h": tab, "frozen_best": _finite_min(tab, "frozen " + tag),
                             "frozen_nonfinite_h": nonfin,
                             "frozen_order_fit": _order_fit(tab),
                             "live_fd_rel_err_by_h": tabl, "live_best": _finite_min(tabl, "live " + tag),
                             "note": "real f also has HLLC / positivity-limiter kinks: a residual mismatch at small h "
                                     "can come from them; the 1e-7 criterion is the unit test's (WENO isolated)"}
        del W, jv, jl
    out["code_sha256"] = C.code_shas()
    C.atomic_json(outp, out)
    print(json.dumps(out["tests"], indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ verdicts
def _load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def job_eval():
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(LAP.E36), "E31_lock_scheme", "code"))
    from e31_rescore import norm_err
    out = {}
    u = _load(os.path.join(CHK, "unit_wres.json"))
    out["unit"] = {"PASS": u.get("PASS") if u else None,
                   "frozen_fd_best": (u or {}).get("2_fd_jacobian_frozen_residual", {}).get("frozen_best"),
                   "frozen_fd_best_weights_other_state": (u or {}).get("3_fd_jacobian_weights_from_other_state",
                                                                          {}).get("best")}
    a = _load(os.path.join(CHK, "idS_TGVm_64_x10.json"))
    if a and os.path.exists(LAP.E35_ID):
        fb = json.load(open(LAP.E35_ID))["fingerprints"]
        out["S_switch_off_vs_previous_runner"] = {"bitwise": a["fingerprints"] == fb, "n_steps": len(fb)}
    for case in ("SLABprm_64", "BLOBcm_64"):
        base = _load(os.path.join(CHK, "wz_%s_x1_base.json" % case))
        old = _load(os.path.join(C.RESULTS, "checks", "id", "wz_%s_x1_base.json" % case))
        if base and old:
            n = min(len(base["fingerprints"]), len(old["fingerprints"]))
            out["%s_base_new_runner_vs_1b_gate_base" % case] = {
                "bitwise": base["fingerprints"][:n] == old["fingerprints"][:n], "n_steps": n}
        for arm in ("fwroff", "swenooff"):
            r = _load(os.path.join(CHK, "wz_%s_x1_%s.json" % (case, arm)))
            if base and r:
                out["%s_%s_vs_base" % (case, arm)] = {"bitwise": r["fingerprints"] == base["fingerprints"],
                                                      "n_steps": len(base["fingerprints"])}
        for fn in sorted(os.listdir(CHK)) if os.path.isdir(CHK) else []:
            if not fn.startswith("wz_%s_x1_" % case) or not fn.endswith(".json"):
                continue
            arm = fn[len("wz_%s_x1_" % case):-5]
            if arm in ("base", "fwroff", "swenooff"):
                continue
            r = _load(os.path.join(CHK, fn))
            steps = []
            for k, x in enumerate(r["instr"]):
                fr = x.get("fwr") or {}
                e = {"k": k, "ramp": x["ramp"], "passes": x["passes"], "stop": x["stop"],
                     "f_law_ok": (x["f_law"] or {}).get("ok"), "n_f": x["n_f"], "n_tan": x["n_tan"],
                     "G_live_over_G0": fr.get("G_live_over_G0"), "G_frozen_final_over_G0": fr.get("G_frozen_final_over_G0"),
                     "w_live_vs_frozen_max": fr.get("w_live_vs_frozen_max"),
                     "f_returned_vs_live_rel": fr.get("f_returned_vs_live_rel"), "fix": (fr.get("fix") or {}).get(
                         "G_live_end_over_G0")}
                pb = os.path.join(DATAW, "%s_x1_base" % case, "u_%02d.npy" % k)
                pa = os.path.join(r["state_dir"], "u_%02d.npy" % k)
                if os.path.exists(pb) and os.path.exists(pa):
                    ub = np.load(pb)
                    e["du_vs_base_scheme_norm"] = norm_err(np.load(pa), ub)
                steps.append(e)
            out["%s_%s" % (case, arm)] = {"status": r["status"], "steps": steps,
                                          "all_f_laws_ok": all(s["f_law_ok"] for s in steps),
                                          "wres_info": (r["base_info"].get("e36_wres") or {}).get("wres"),
                                          "accounting": r.get("accounting"), "peak_rss_gb": r.get("peak_rss_gb")}
    for case in ("SLABprm_64", "BLOBcm_64", "KHr_64", "B2_64"):
        b = _load(os.path.join(CHK, "beta_%s.json" % case))
        if b:
            out["beta_%s" % case] = {k: b[k] for k in ("frac_beta_min_below", "abs_b0_minus_b2_quantiles",
                                                       "sweno_f_change")}
    f = _load(os.path.join(CHK, "fdreal_SLABprm_64.json"))
    if f:
        out["fdreal_SLABprm_64"] = {k: {"frozen_best": v["frozen_best"], "live_best": v["live_best"],
                                        "frozen_order_fit": v.get("frozen_order_fit"),
                                        "frozen_nonfinite_h": sorted((v.get("frozen_nonfinite_h") or {}).keys())}
                                    for k, v in f["tests"].items()}
        # L016: a NaN must never pass. Every best must be a finite float; the frozen tangent must match central FD
        # of its own residual to <= 1e-6 (measured 5.9e-8 at h = 1e-8; unit test 6e-11 with WENO isolated).
        fb = [v["frozen_best"] for v in out["fdreal_SLABprm_64"].values()]
        lb = [v["live_best"] for v in out["fdreal_SLABprm_64"].values()]
        fin = all(isinstance(x, (int, float)) and np.isfinite(x) for x in fb + lb)
        out["FDREAL_FINITE"] = bool(fin)
        out["FDREAL_PASS"] = bool(fin and all(x <= 1e-6 for x in fb))
    else:
        out["FDREAL_FINITE"] = None
        out["FDREAL_PASS"] = None
    need = ["S_switch_off_vs_previous_runner", "SLABprm_64_fwroff_vs_base", "SLABprm_64_swenooff_vs_base",
            "BLOBcm_64_fwroff_vs_base", "BLOBcm_64_swenooff_vs_base"]
    out["IDENTITY_PASS"] = all(k in out and out[k]["bitwise"] for k in need)
    out["IDENTITY_MISSING"] = [k for k in need if k not in out]
    out["F_LAWS_PASS"] = all(v.get("all_f_laws_ok") for k, v in out.items() if isinstance(v, dict) and
                             "all_f_laws_ok" in v)
    C.atomic_json(os.path.join(CHK, "lap_wres.json"), out)
    print(json.dumps({k: out[k] for k in ("IDENTITY_PASS", "IDENTITY_MISSING", "F_LAWS_PASS", "FDREAL_FINITE",
                                          "FDREAL_PASS")}, indent=1))
    return 0 if out["IDENTITY_PASS"] and out["F_LAWS_PASS"] and out["FDREAL_PASS"] is True else 1


def main():
    a = sys.argv[1:]
    if a and a[-2:-1] == ["--wrestag"]:
        a = a[:-2]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "beta":
        return job_beta(a[1], a[2])
    if a[0] == "wz":
        M = float(a[2])
        return job_wz(a[1], int(M) if M == int(M) else M, int(a[3]), a[4], a[5])
    if a[0] == "fdreal":
        return job_fdreal(a[1], a[2])
    if a[0] == "eval":
        return job_eval()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
