"""E35 sections 1.2-1.4: one saved step, one arm, one fresh process (laptop CPU, float64).

  python e35_replay.py rep  <STEP_ID> <slot> <arm>     slot in {fail, ctl_early, ctl_late}; arm in e35_arms.REPLAY_ARMS
                                                       (+ 'off_all': every switch's machinery installed, all off)
  python e35_replay.py rk3  <STEP_ID> <arm>            R10 one-step f change: RK3 at h_RK3/4 over one dt from u_n with
                                                       the arm's f (base = the hard limiter); state -> data/rk3/

Source 'rerun' (data/steps/<id>/<key>/, written by e35_save.py): the Stage-0 scheme is installed exactly as e31_run
installs it (e35_common.base_install), then the arm (e35_arms.install), then e31_run.step_setup; the saved inputs go
through e31_run.run_one_step + post_step (the runner's own code path; XREPLAY logic).  BASE REPLAY CHECK: the replayed
step's fingerprint (e31_run.step_fingerprint: G0, every |G_k| as repr, passes, inner its, clause, n_f, e_raw_final,
sha256 of u_{n+1}, f(u_{n+1}), q, kept-space sizes) must equal the saved one bit for bit (same laptop CPU, same code);
the comparison with the GPU record is reported beside it (same passes / clause / inner its; max relative |G_k| diff).
Source 'l1' (the weak-heater histories): l1_rep.job_rep (L1's harness, O2-31 configuration, imported read-only) with
the E35 switch installed between its setup and its class construction; its result is re-written in E35 form.
Recorded per replay (spec 1.2): |G_k|/|G0|, d_k, d_k/d_{k-1}, inner its per pass, inner cap hits, deferred passes, the
clause, accepted / failed, f of the step (and counted f-equivalents 'fcount'), |G0| and |u^0 - u_n| (predictor recorder),
the arm's own record (R2 alphas, R3 theta, R5 eta, R6 lagged / fresh, R9 cycle test and rescue), the f-count law under
the arm; R10 / R10_rh: the L1 quantities (faces with theta < 1, sum(1 - theta), theta = 0 count vs the hard mask per
f call, the accepted state's residual under the hard f, FD consistency at u_n and at the final state).
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e35_common as C      # noqa: E402
import e35_steps as ST      # noqa: E402
import e35_arms as A        # noqa: E402

HKEYS = ("un2", "fn2", "un1", "fn1", "un", "fn", "Jfn")


def out_path(step_id, slot, arm):
    return os.path.join(C.RESULTS, "replays", "%s__%s__%s.json" % (step_id, slot, arm))


def load_saved(step_id, slot):
    import numpy as np
    sdir = os.path.join(C.STEPDIR, step_id)
    man = json.load(open(os.path.join(sdir, "manifest.json")))
    key = man["slots"].get(slot)
    if key is None:
        return None, man, None
    d = os.path.join(sdir, key)
    z = np.load(os.path.join(d, "in.npz"))
    meta = json.load(open(os.path.join(d, "in.json")))
    fp = json.load(open(os.path.join(d, "out.json")))
    rec = json.load(open(os.path.join(d, "rec.json")))
    return {"z": z, "meta": meta, "fp": fp, "rec": rec, "key": key}, man, d


def reeval_history(R31, cx, hist, mem):
    """R10 / R10_rh: every f-value of the history with THIS process's f (states unchanged): f_{n-2}, f_{n-1}, f_n, Jf_n
    and the item-5 slope memory q = [Jf(u_{n-1}), Jf(u_n)] by the production quotient (cx.jf = e8_worker.fd_prod,
    bitwise Step8.Geval's).  Returns the new history, memory and the relative change of every replaced array."""
    S6 = R31.Z.S6
    f = cx.ops._f
    nrm = lambda a: S6.f_(S6._n2(a))
    out, rel = dict(hist), {}
    for uk, fk in (("un2", "fn2"), ("un1", "fn1"), ("un", "fn")):
        if hist.get(uk) is not None:
            fv = S6.sync(f(hist[uk]))
            rel[fk] = float(nrm(fv - hist[fk]) / nrm(hist[fk]))
            out[fk] = fv
    if hist.get("Jfn") is not None:
        jv = S6.sync(cx.jf(out["un"], out["fn"]))
        rel["Jfn"] = float(nrm(jv - hist["Jfn"]) / nrm(hist["Jfn"]))
        out["Jfn"] = jv
    mem2 = dict(mem)
    if mem.get("q"):
        import numpy as np
        srcs = [("un1", "fn1"), ("un", "fn")][-len(mem["q"]):]
        q = []
        for (uk, fk), q_old in zip(srcs, mem["q"]):
            qn = S6.sync(cx.jf(out[uk], out[fk]))
            rel["q_" + uk] = float(nrm(qn - R31.Z.jnp.asarray(q_old)) / nrm(R31.Z.jnp.asarray(q_old)))
            q.append(np.asarray(qn))
        mem2["q"] = q
    return out, mem2, rel


def summary_12(rec, fam, arm, cv):
    g = [x for x in (rec.get("G_norms_true") or [])]
    g0 = rec.get("G0")
    d = rec.get("d_per_pass") or []
    fin = [x for x in g if x is not None and x == x]
    out = {"G0": g0, "G_over_G0": [(x / g0) if (x is not None and g0) else None for x in g],
           "d_per_pass": d, "contraction_d": [d[i] / d[i - 1] if d[i - 1] else None for i in range(1, len(d))],
           "inner_its_per_pass": rec.get("inner_its_per_pass"), "inner_cap_hits": rec.get("inner_cap_hits"),
           "pass_cap_hit": rec.get("stop_fired") == "cap_hit", "deferred_passes": rec.get("deferred_passes"),
           "clause": rec.get("stop_fired"), "accepted": not rec.get("failed"), "passes": rec.get("passes"),
           "n_f": rec.get("n_f"), "fcount_f_equivalents": rec.get("fcount"), "heat_cg_per_Minv":
               rec.get("heat_cg_per_Minv"), "n_jvp_exact": rec.get("n_jvp_exact"),
           "monotone_residual": bool(len(fin) == len(g) and all(fin[i + 1] < fin[i] for i in range(len(fin) - 1))),
           "e_raw_final": rec.get("e_raw_final"),
           "n_f_incl_rescue": rec.get("n_f_rescue_total", rec.get("n_f"))}
    out["f_law_arm"] = A.f_law_arm(rec, arm, fam, cv)
    return out


def limiter_diag(R31, cx, st, u_fin, hist, Fv, kept_cap):
    """R10 diagnostics (L1 protocol, l1_rep.job_rep (a)-(b) on this step)."""
    import numpy as np
    sys.path.insert(0, C.L1C)
    import l1_common as LC
    import l1_rep as L1R
    Z = R31.Z
    jnp = Z.jnp
    if getattr(Z.L, "jnp", None) is None:
        Z.L.jnp = Z.jnp
    out = {"mode": dict(LC.MODE)}
    f_hard = L1R.make_mode_f(cx, Z, "hard")
    f_arm = cx.ops._f
    sfn = L1R.make_stats_fn(cx, Z)
    cols = ["n_theta_lt1", "sum_1_minus_theta", "n_theta0", "n_hard_m_lt_0", "jaxfluids_interp_counter",
            "flux_limiter_sum"]
    out["stats_cols"] = cols
    out["stats_un"] = [float(x) for x in np.asarray(sfn(hist["un"]))]
    out["stats_final"] = [float(x) for x in np.asarray(sfn(u_fin))] if bool(Z.F.finite(u_fin)) else None
    for nm, s in (("un", out["stats_un"]), ("final", out["stats_final"])):
        if s:
            out["theta0_equals_hard_%s" % nm] = s[2] == s[3]
    w = st.norm.w
    nrm = lambda a: float(jnp.sqrt(jnp.sum(a * a)))
    if bool(Z.F.finite(u_fin)) and Fv is not None:
        for name, ff in (("arm", f_arm), ("hard", f_hard)):
            cx.ops._f = ff
            G, _ = st.geval_diag(u_fin, Fv)
            out["G_final_%s_l2w" % name] = nrm(G * w)
        cx.ops._f = f_arm
        out["f_hard_vs_f_arm_rel_at_final"] = nrm(f_hard(u_fin) - f_arm(u_fin)) / nrm(f_hard(u_fin))
    eps_c = float(R31.F.R.S8.EPS_C)
    rs = np.random.RandomState(4321)
    zr = jnp.asarray(rs.randn(*hist["un"].shape))

    def fd_set(un_, fn_):
        unl2 = nrm(un_)
        e_of = lambda v, c: c * (1.0 + unl2) / nrm(v)

        def ref4(v, c):
            e = e_of(v, c)
            return (-f_arm(un_ + 2 * e * v) + 8 * f_arm(un_ + e * v) - 8 * f_arm(un_ - e * v) + f_arm(un_ - 2 * e * v)) \
                / (12 * e)
        res = []
        dirs = [("random", (zr / nrm(zr)) / w)]
        if kept_cap.get("kept") is not None and kept_cap["kept"].n:
            k_ = kept_cap["kept"]
            dirs = [("kept_first", k_.U[0] / w), ("kept_last", k_.U[k_.n - 1] / w)] + dirs
        for name, v in dirs:
            r7, r6 = ref4(v, eps_c), ref4(v, 10 * eps_c)
            rn = max(nrm(r7), 1e-300)
            e = e_of(v, eps_c)
            one = (f_arm(un_ + e * v) - fn_) / e
            res.append({"dir": name, "one_sided": nrm(one - r7) / rn, "ref_selfcheck_10eps": nrm(r6 - r7) / rn})
        return res
    out["fd_consistency_at_un"] = fd_set(hist["un"], hist["fn"])
    if bool(Z.F.finite(u_fin)):
        out["fd_consistency_final"] = fd_set(u_fin, f_arm(u_fin))
    out["diag_note"] = "diagnostic f calls (not in n_f), L1 l1_rep.job_rep protocol"
    return out


def rep_rerun(step_id, slot, arm):
    import numpy as np
    s = ST.STEPS[step_id]
    sv, man, sdir = load_saved(step_id, slot)
    if sv is None:
        C.atomic_json(out_path(step_id, slot, arm), {"step_id": step_id, "slot": slot, "arm": arm,
                                                     "status": "not_run:no_such_slot", "manifest": man})
        return 0
    tag = "rep_%s_%s_%s" % (step_id, slot, arm)
    R31 = C.bootstrap(tag, hot=(s["case"] == "HOT_64"))
    fam = s["fam"]
    pre = None
    pre_info = {}
    if arm.startswith("R10") or arm == "off_all":
        def pre():
            pre_info.update(A.pre_ctx_limiter(arm if arm.startswith("R10") else "hard", C.L1C))
    cx, binfo = C.base_install(R31, s["case"], s["recon"], pre_ctx=pre)
    A.reset_records()
    desc = A.install(R31, cx, arm, fam, binfo["set"])
    if arm in ("R9", "R9d"):
        desc["rescue"] = A.install_r9_rescue(R31.F, R31.Z)
    tcost = R31.tangent_cost(cx) if R31.JVP["on"] else None
    S = R31.step_setup(cx, s["case"])
    jnp = R31.Z.jnp
    z, meta = sv["z"], sv["meta"]
    hist = {k: jnp.asarray(z[k]) for k in HKEYS if k in z.files}
    mem = {"q": [np.asarray(z["q%d" % i]) for i in range(meta["nq"])]} if meta["nq"] else {}
    rh = None
    if arm.startswith("R10"):
        hist, mem, rh = reeval_history(R31, cx, hist, mem)
    kept_cap = {"kept": None, "F": None}
    R = R31.F.R
    G1 = R.GCRO

    class GCROk(G1):
        def solve(self, b, kept):
            o = G1.solve(self, b, kept)
            kept_cap["kept"] = kept
            return o
    if arm.startswith("R10"):
        R.GCRO = GCROk
        g_inst = R.StepR.geval_cat

        def geval_cat(self, u, Fv):
            kept_cap["F"] = Fv
            return g_inst(self, u, Fv)
        R.StepR.geval_cat = geval_cat
    is_ramp = bool(meta["is_ramp"])
    R31.RAMPSTEP["on"] = is_ramp
    t1 = time.perf_counter()
    try:
        out = R31.run_one_step(S, cx, hist, meta["dt"], mem, list(meta["e_hist"]), meta["j"], meta["M"])
    finally:
        R31.RAMPSTEP["on"] = False
    wall = time.perf_counter() - t1
    u, fu, q, info, mo, rec, st = out
    R31.post_step(S, st, rec, fam, ramp=is_ramp)
    rec["e35_r2_rejected"] = getattr(st, "_e35_nrej", 0)
    rec["e35_r6_fresh"] = getattr(st, "_e35_nfresh", 0)
    rec["e35_final_true_G_extra"] = "final_true_G_extra" in (info.get("diag") or {})
    fp = R31.step_fingerprint(u, fu, q, rec, mo, info) if (rec.get("e35_r9") is None) else None
    diff = sorted(k for k in sv["fp"] if fp is not None and fp.get(k) != sv["fp"].get(k))
    sys.path.insert(0, HERE)
    import e35_save as SV
    gsteps, lane = SV.gpu_steps(s["eid"])
    gpu = SV.compare_gpu(rec, gsteps.get(sv["key"]))
    res = {"step_id": step_id, "slot": slot, "key": sv["key"], "arm": arm, "arm_desc": desc, "case": s["case"],
           "M": s["M"], "recon": s["recon"], "family": fam, "is_ramp": is_ramp, "dt_over_unit": meta["dt_over_unit"],
           "status": "ok", "summary": summary_12(rec, fam, arm, R31.CV[fam]),
           "bitwise_vs_saved": (not diff) if fp is not None else None, "differs_in": diff,
           "vs_gpu_record": gpu, "saved_cpu_rec": {k: sv["rec"].get(k) for k in ("passes", "stop_fired",
                                                                                 "inner_its_per_pass", "n_f")},
           "records": {k: v for k, v in A.REC.items()}, "history_reevaluated": rh, "limiter_mode": pre_info or None,
           "tangent_cost": tcost, "base_info": binfo, "wall_s_incl_compile": wall, "peak_rss_gb": C.peak_rss_gb(),
           "cpu": R31._e35_cpu, "jaxfluids": R31._e35_jf, "code_sha256": C.code_shas(),
           "rec": {k: rec.get(k) for k in SV.REC_KEYS + ("e35_r9", "n_jvp_exact", "e35_r2_rejected", "e35_r6_fresh",
                                                        "e35_final_true_G_extra") if k in rec}}
    po = os.path.join(sdir, sv["key"], "out_u.npy")
    if os.path.exists(po) and bool(R31.Z.F.finite(u)):     # the step's u_{n+1} against the saved CPU base step
        ub = jnp.asarray(np.load(po))
        nrm = R31.Z.S6.Norm(hist["un"])
        du = float(nrm(u - ub))
        e_est = sv["rec"].get("e_raw_final")
        res["du_vs_saved_base"] = {"abs_scheme_norm": du, "rel": du / max(float(nrm(ub)), 1e-300),
                                   "over_e_est_base": (du / e_est) if e_est else None, "e_est_base": e_est}
    if arm.startswith("R10"):
        res["limiter"] = limiter_diag(R31, cx, st, u, hist, kept_cap["F"], kept_cap)
    C.atomic_json(out_path(step_id, slot, arm), res)
    sm = res["summary"]
    C.log("E35 REP %s %s %s: clause %s passes %s G/G0 %s accepted %s n_f %s law %s bitwise-vs-saved %s gpu %s" % (
        step_id, slot, arm, sm["clause"], sm["passes"], ["%.3g" % x for x in sm["G_over_G0"] if x is not None],
        sm["accepted"], sm["n_f"], sm["f_law_arm"].get("ok"), res["bitwise_vs_saved"],
        (gpu or {}).get("same_passes_clause_inner")))
    return 0


# ------------------------------------------------------------------------------------------------ source 'l1'
L1ARM = {"base": "base", "R10_d001": "e35_c2_001", "R10_d002": "e35_c2_002", "R10_rh": "base_rh"}


def rep_l1(step_id, slot, arm):
    """L1 weak-heater histories through l1_rep.job_rep (its O2-31 configuration and diagnostics, read-only), with the
    E35 switch installed in l1_rep.setup's return path (before job_rep builds the step class)."""
    s = ST.STEPS[step_id]
    if slot != "fail":
        C.atomic_json(out_path(step_id, slot, arm), {"step_id": step_id, "slot": slot, "arm": arm,
                                                     "status": "not_run:no_control_history",
                                                     "why": "the L1 histories hold the failing step only; controls "
                                                            "need the O2-31 march (not saved)"})
        return 0
    sys.path.insert(0, C.L1C)
    import l1_common as LC
    LC.RESULTS = os.path.join(C.RESULTS, "l1src")
    LC.DATA = os.path.join(C.DATA, "l1src")              # scratch (iterates) -> E35; the histories stay read in L1 POOL
    import l1_rep as L1R
    L1R.ARMS["e35_c2_001"] = ("cont", "C2", 0.01)
    L1R.ARMS["e35_c2_002"] = ("cont", "C2", 0.02)
    l1arm = L1ARM.get(arm, "base")
    rp = s["l1_replay"]
    orig_setup = L1R.setup
    info = {}

    def setup2(rp_, arm_, tag_):
        out = orig_setup(rp_, arm_, tag_)
        Z, F, S2, OG, O, GB, cx, inf = out
        import types
        ns = types.SimpleNamespace(F=F, Z=Z, O=O, STALL={}, CV={"H": 1, "S": 2, "K": 2}, JVP={"on": False},
                                   step_setup=None)
        A.reset_records()
        info["desc"] = A.install_l1(ns, cx, arm, s["fam"])
        return out
    L1R.setup = setup2
    tag = "e35_%s_%s" % (step_id, arm)
    L1R.job_rep(rp, l1arm)
    p = os.path.join(LC.RESULTS, "runs", "rep_%s_%s" % (rp, l1arm), "result.json")
    r = json.load(open(p))
    stp = r.get("step") or {}
    lg = r.get("e1_log") or []
    rec = dict(stp, deferred_passes=sum(1 for x in lg if x.get("o2_stall_deferred")))
    res = {"step_id": step_id, "slot": slot, "arm": arm, "l1_arm": l1arm, "arm_desc": info.get("desc"),
           "case": s["case"], "M": s["M"], "family": s["fam"], "status": "ok", "source": "l1 (O2-31 configuration)",
           "summary": summary_12(rec, s["fam"], arm, 1), "records": {k: v for k, v in A.REC.items()},
           "l1_result": r, "l1_result_path": p, "code_sha256": C.code_shas(), "tag": tag,
           "base_reference": "L1 base = O2-31 record reproduced to 4e-9 (L1 LOG 16:51); bitwise check = L1's own "
                             "selftest (hard mode = production f) in l1_result.frozen_selftest"}
    C.atomic_json(out_path(step_id, slot, arm), res)
    return 0


def job_rk3(step_id, arm):
    """R10 one-step accuracy (L1 spec section 4): RK3 at h_RK3/4 over one dt from the failing step's u_n with the arm's
    f (MODE before any trace); base = the hard limiter.  Writes data/rk3/<id>__<arm>.npy and f(u_n) of the arm."""
    import numpy as np
    s = ST.STEPS[step_id]
    if s["source"] == "l1":
        return job_rk3_l1(step_id, arm)
    sv, man, sdir = load_saved(step_id, "fail")
    tag = "rk3_%s_%s" % (step_id, arm)
    R31 = C.bootstrap(tag, hot=False)
    pre_info = {}

    def pre():
        pre_info.update(A.pre_ctx_limiter(arm if arm.startswith("R10_d") else "hard", C.L1C))
    cx, binfo = C.base_install(R31, s["case"], s["recon"], pre_ctx=pre, forbid=False)
    un = R31.Z.jnp.asarray(sv["z"]["un"])
    h = cx.S.h_rk3
    rk3 = R31.Z.rk3_counted(cx)
    nsub = int(round(4 * sv["meta"]["dt"] / h))
    d = os.path.join(C.DATA, "rk3")
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "f_un_%s__%s.npy" % (step_id, arm)), np.asarray(cx.ops._f(un)))
    t1 = time.perf_counter()
    u = un
    for _ in range(nsub):
        u = rk3(u, h / 4.0)
    u = R31.Z.S6.sync(u)
    p = os.path.join(d, "%s__%s.npy" % (step_id, arm))
    np.save(p, np.asarray(u))
    C.atomic_json(os.path.join(C.RESULTS, "rk3", "%s__%s.json" % (step_id, arm)),
                  {"step_id": step_id, "arm": arm, "nsub": nsub, "dt_sub": h / 4.0, "limiter": pre_info,
                   "finite": bool(np.isfinite(np.asarray(u)).all()), "path": p, "wall_s": time.perf_counter() - t1,
                   "e_est_base": sv["rec"].get("e_raw_final")})
    return 0


def job_rk3_l1(step_id, arm):
    """L1 histories: l1_rep.job_rk3 (read-only) with the E35 deltas added to its arm table and its scratch redirected to
    E35; the hard-limiter RK3 of the same u_n already exists in L1 data/scratch (kept by L1's cleanup policy) and is
    referenced read-only for arm 'base'."""
    s = ST.STEPS[step_id]
    sys.path.insert(0, C.L1C)
    import l1_common as LC
    rp = s["l1_replay"]
    l1_base = os.path.join(os.path.dirname(C.L1C), "data", "scratch", "rk3_%s_base.npy" % rp)
    hist_meta = json.load(open(os.path.join(os.path.dirname(C.L1C), "data", "pool", "E27", "O2", "stall",
                                            "hist_Q1a_128_%s_j%d.npz.json" % (rp, s["j_fail"]))))
    e_est = (hist_meta.get("e_hist") or [None])[-1]
    if arm == "base":
        path = l1_base
    else:
        LC.RESULTS = os.path.join(C.RESULTS, "l1src")
        LC.DATA = os.path.join(C.DATA, "l1src")
        import l1_rep as L1R
        L1R.ARMS["e35_c2_001"] = ("cont", "C2", 0.01)
        L1R.ARMS["e35_c2_002"] = ("cont", "C2", 0.02)
        l1arm = L1ARM[arm]
        L1R.job_rk3(rp, l1arm)
        path = os.path.join(LC.DATA, "scratch", "rk3_%s_%s.npy" % (rp, l1arm))
    C.atomic_json(os.path.join(C.RESULTS, "rk3", "%s__%s.json" % (step_id, arm)),
                  {"step_id": step_id, "arm": arm, "path": path, "exists": os.path.exists(path),
                   "e_est_base": e_est, "e_est_source": "L1 history e_hist[-1] (the step's own estimate is in the L1 "
                                                         "base replay: l1_result.step.e_raw_final)"})
    return 0


def main():
    a = sys.argv[1:]
    if a[0] == "rep":
        step_id, slot, arm = a[1], a[2], a[3]
        assert arm in A.REPLAY_ARMS + ("off_all",), arm
        if arm not in ST.arms_for(step_id) and arm != "off_all":
            raise SystemExit("E35: arm %s is not run on %s (spec rows; e35_steps.arms_for)" % (arm, step_id))
        if ST.STEPS[step_id]["source"] == "l1":
            return rep_l1(step_id, slot, arm)
        return rep_rerun(step_id, slot, arm)
    if a[0] == "rk3":
        return job_rk3(a[1], a[2])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
