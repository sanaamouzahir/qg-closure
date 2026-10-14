"""E36 batch 1b laptop driver (CPU, float64): identity checks, saves and replays of single Newton steps.
E35's laptop machinery is IMPORTED, never edited: e35_common.bootstrap / base_install (the E31 runner on the CPU with
every output path redirected), e35_save.write_step / REC_KEYS, e35_checks.idrun.  Every E35 output root is re-pointed
into experiments/E36_exact_product_variant (logs/, data/, results/) before anything runs.

  python e36_lap.py idS  <out.json>                         TGVm_64 10x (ramp + 1 step), no E36 switch: the runner's
                                                            switch-off path; compared bitwise with E35's fingerprints of
                                                            the previous runner (results/checks/id/TGVm_64_x10_a.json)
  python e36_lap.py wz   <case> <M> <nint> <arm> <out.json> short march, +weno5z +e36, arm in
                                                            base | fwoff | fwhoff | fw | fwh   ('*off': the 1b wrappers
                                                            installed, every freeze flag off: must equal base bitwise)
  python e36_lap.py save <SID>                              re-run the batch-1 cell (+weno5z +e36, base arm) on the CPU to
                                                            step j_target; save that step's inputs (and the first failing
                                                            step's, if earlier); stop after it
  python e36_lap.py rep  <SID> <arm>                        replay the saved step, arm base | fw | fwh, instruments on;
                                                            base must equal the saved step bitwise
  python e36_lap.py eval                                    identity verdicts -> results/checks/lap_identity.json
Step ids (SID): B264_x1_j201 (blast 1x step 201), BLOB64_x2_j4 (cloud 2x step 4).
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E36 = os.path.dirname(HERE)
EXP = os.path.dirname(E36)
E35C = os.path.join(EXP, "E35_robustness_cost_arms", "code")
sys.path.insert(0, E35C)
import e35_common as C      # noqa: E402  (sets JAX_PLATFORMS=cpu before any jax import)

# ---- every E35 output root -> E36 (E35's own folders are never written)
C.E35 = E36
C.DATA = os.path.join(E36, "data")
C.RESULTS = os.path.join(E36, "results")
C.STEPDIR = os.path.join(C.DATA, "steps")
CHK = os.path.join(C.RESULTS, "checks")
E35_ID = os.path.join(EXP, "E35_robustness_cost_arms", "results", "checks", "id", "TGVm_64_x10_a.json")

STEPS = {
    "B264_x1_j201": dict(case="B2_64", M=1, mode="base", j_target=201, eid="OURS|B2_64|x1|base+weno5z+e36",
                         note="blast 1x, batch-1 failure at step 201 (FAIL floor); weight moves 40705 / 17706 / 6618"),
    "BLOB64_x2_j4": dict(case="BLOBcm_64", M=2, mode="base", j_target=4, eid="OURS|BLOBcm_64|x2|base+weno5z+e36",
                         note="cloud 2x, batch-1 failure at step 4; only 2 weight moves > 0.1 in total, 0 limiter flips"),
}
HKEYS = ("un2", "fn2", "un1", "fn1", "un", "fn", "Jfn")
ARMS = ("base", "fwoff", "fwhoff", "fw", "fwh")


def e36_setup(R31, cx, case, arm):
    """The E36 part of e31_run.run_entry, in its order (after the context): the 1b wrappers (before any tangent is
    traced), tangent cost, exact-slope start quotient, instruments (WENO weights, beta sign, HLLC selection, limiter)."""
    assert arm in ARMS, arm
    R31.E36.update(xtan=True, xslope=True, on=True, mech=False, lin=False, start_tan=0)
    info = None
    if arm != "base":
        R31.FW.update(on=True, hllc=arm in ("fwh", "fwhoff"), active=False, hllc_active=False, jC=None)
        info = R31.install_fw(cx)
        if arm.endswith("off"):                           # wrappers stay installed; the chord keeps the exact tangent
            R31.FW["on"] = False
            info["installed_but_off"] = True
    else:
        R31.FW.update(on=False, hllc=False, jC=None)
    tcost = R31.tangent_cost(cx)
    R31.E36["unit"] = tcost

    def jf_tan(u, fu):
        if R31.E36.get("count_start"):
            R31.E36["start_tan"] += 1
        return cx.ops._jC(u, fu)
    cx.jf = jf_tan
    R31.INSTR["on"] = True
    ins = R31.install_instruments36(cx, hllc=(case in R31.E36_WENO))
    return {"fw": info, "tangent_cost": tcost, "instruments": ins}


def boot(tag, case, arm):
    R31 = C.bootstrap(tag)
    cx, binfo = C.base_install(R31, case, "weno5z")
    binfo["e36"] = e36_setup(R31, cx, case, arm)
    return R31, cx, binfo


def ram_ok(need_gb):
    f = C.free_ram_gb()
    return f is None or f >= need_gb


# ------------------------------------------------------------------------------------------------ identity runs
def job_idS(outp):
    import e35_checks as K
    return K.idrun("TGVm_64", 10, 2, "base", outp)


def job_wz(case, M, nint, arm, outp):
    R31, cx, binfo = boot("e36wz_%s_x%s_%s" % (case, M, arm), case, arm)
    orig = R31.run_one_step
    fps, ins = [], []

    def wrapper(S, cx_, hist, dt, mem, e_hist, j, M_):
        out = orig(S, cx_, hist, dt, mem, e_hist, j, M_)
        u, fu, q, info, mo, rec, st = out
        fps.append(R31.step_fingerprint(u, fu, q, rec, mo, info))
        return out
    orig_post = R31.post_step

    def post(S, st, rec, fam, ramp=False):
        r = orig_post(S, st, rec, fam, ramp)
        ins.append({"j": rec.get("j"), "ramp": ramp, "instr": rec.get("instr"), "n_tan": rec.get("n_tan"),
                    "f_law_ok": (rec.get("f_law") or {}).get("ok")})
        return r
    R31.run_one_step, R31.post_step = wrapper, post
    t0 = time.perf_counter()
    row = R31.march(cx, case, M, nint, "E36LAP|%s|x%s|%s" % (case, M, arm), "base", "ramp", set())
    res = {"case": case, "M": M, "nint": nint, "arm": arm, "status": row.get("status"), "fingerprints": fps,
           "instr": ins, "base_info": binfo, "wall_s": time.perf_counter() - t0, "peak_rss_gb": C.peak_rss_gb(),
           "code_sha256": C.code_shas()}
    C.atomic_json(outp, res)
    print("WZ %s x%s %s: %d steps status %s laws %s peak %.2f GB" % (case, M, arm, len(fps), row.get("status"),
                                                                  [x["f_law_ok"] for x in ins], res["peak_rss_gb"] or -1))
    return 0


# ------------------------------------------------------------------------------------------------ save / replay
class StopRerun(Exception):
    pass


def job_save(sid):
    import numpy as np
    import e35_save as SV
    s = STEPS[sid]
    R31, cx, binfo = boot("e36save_" + sid, s["case"], "base")
    sdir = os.path.join(C.STEPDIR, sid)
    os.makedirs(sdir, exist_ok=True)
    orig = R31.run_one_step
    st = {"ramp_i": 0, "fail": None, "written": [], "traj": []}

    def wrapper(S, cx_, hist, dt, mem, e_hist, j, M):
        is_ramp = bool(R31.RAMPSTEP["on"])
        key = ("ramp%02d" % st["ramp_i"]) if is_ramp else ("j%05d" % j)
        arr = {x: np.asarray(hist[x]) for x in HKEYS if hist.get(x) is not None}
        for i, qv in enumerate((mem or {}).get("q") or []):
            arr["q%d" % i] = np.asarray(qv)
        meta = {"sid": sid, "key": key, "case": s["case"], "M": M, "dt": dt, "j": j, "e_hist": list(e_hist),
                "is_ramp": is_ramp, "hist_keys": sorted(arr), "nq": len((mem or {}).get("q") or []),
                "eid_gpu": s["eid"], "source": "laptop CPU rerun (E36 base arm)"}
        out = orig(S, cx_, hist, dt, mem, e_hist, j, M)
        u, fu, q, info, mo, rec, stp = out
        failed = bool(rec.get("failed")) or info.get("status") == "nonfinite" or not R31.Z.F.finite(u)
        st["traj"].append({"key": key, "passes": rec.get("passes"), "clause": rec.get("stop_fired"),
                           "G0": rec.get("G0"), "failed": failed})
        if is_ramp:
            st["ramp_i"] += 1
        target = (not is_ramp) and j == s["j_target"]
        if target or (failed and st["fail"] is None):
            d = os.path.join(sdir, key)
            SV.write_step(d, arr, meta, np.asarray(u))
            C.atomic_json(os.path.join(d, "out.json"), R31.step_fingerprint(u, fu, q, rec, mo, info))
            R31.post_step(S, stp, rec, R31.CASES31[s["case"]]["fam"], ramp=is_ramp)
            C.atomic_json(os.path.join(d, "rec.json"), {x: rec.get(x) for x in SV.REC_KEYS + ("instr", "n_tan")
                                                        if x in rec})
            st["written"].append(key)
            if failed and st["fail"] is None:
                st["fail"] = key
        if target:
            raise StopRerun("target step %d done" % j)
        return out
    R31.run_one_step = wrapper
    nint = R31.n_intervals(s["case"], s["M"], "OURS", s["mode"])
    t0 = time.perf_counter()
    stop = None
    try:
        R31.march(cx, s["case"], s["M"], nint, "E36SAVE|%s|x%s|%s" % (s["case"], s["M"], s["mode"]), s["mode"],
                  "ramp", set())
    except StopRerun as ex:
        stop = str(ex)
    R31.run_one_step = orig
    man = {"sid": sid, "spec": s, "written": st["written"], "first_fail": st["fail"],
           "target_key": "j%05d" % s["j_target"], "stop": stop, "trajectory": st["traj"], "base_info": binfo,
           "wall_s": time.perf_counter() - t0, "peak_rss_gb": C.peak_rss_gb(), "code_sha256": C.code_shas()}
    C.atomic_json(os.path.join(sdir, "manifest.json"), man)
    C.log("E36 save %s: written %s first fail %s stop %s" % (sid, st["written"], st["fail"], stop))
    return 0 if ("j%05d" % s["j_target"]) in st["written"] else 2


def job_rep(sid, arm):
    import numpy as np
    s = STEPS[sid]
    sdir = os.path.join(C.STEPDIR, sid)
    man = json.load(open(os.path.join(sdir, "manifest.json")))
    key = man["target_key"]
    d = os.path.join(sdir, key)
    z = np.load(os.path.join(d, "in.npz"))
    meta = json.load(open(os.path.join(d, "in.json")))
    fp_saved = json.load(open(os.path.join(d, "out.json")))
    R31, cx, binfo = boot("e36rep_%s_%s" % (sid, arm), s["case"], arm)
    S = R31.step_setup(cx, s["case"])
    jnp = R31.Z.jnp
    hist = {k: jnp.asarray(z[k]) for k in HKEYS if k in z.files}
    mem = {"q": [np.asarray(z["q%d" % i]) for i in range(meta["nq"])]} if meta["nq"] else {}
    R31.RAMPSTEP["on"] = bool(meta["is_ramp"])
    t1 = time.perf_counter()
    try:
        out = R31.run_one_step(S, cx, hist, meta["dt"], mem, list(meta["e_hist"]), meta["j"], meta["M"])
    finally:
        R31.RAMPSTEP["on"] = False
    u, fu, q, info, mo, rec, st = out
    R31.post_step(S, st, rec, R31.CASES31[s["case"]]["fam"], ramp=bool(meta["is_ramp"]))
    fp = R31.step_fingerprint(u, fu, q, rec, mo, info)
    diff = sorted(k for k in fp_saved if fp.get(k) != fp_saved.get(k))
    g0 = rec.get("G0")
    res = {"sid": sid, "arm": arm, "key": key, "case": s["case"], "M": s["M"], "status": "ok",
           "accepted": not rec.get("failed"), "clause": rec.get("stop_fired"), "passes": rec.get("passes"),
           "inner_its_per_pass": rec.get("inner_its_per_pass"), "G0": g0,
           "G_over_G0": [(x / g0) if (x is not None and g0) else None for x in rec.get("G_norms_true") or []],
           "n_f": rec.get("n_f"), "n_tan": rec.get("n_tan"), "f_law": rec.get("f_law"), "instr": rec.get("instr"),
           "instr_per_iterate": rec.get("instr_per_iterate"), "e_raw_final": rec.get("e_raw_final"),
           "bitwise_vs_saved_base": (not diff), "differs_in": diff, "base_info": binfo,
           "wall_s_incl_compile": time.perf_counter() - t1, "peak_rss_gb": C.peak_rss_gb(),
           "code_sha256": C.code_shas()}
    po = os.path.join(d, "out_u.npy")
    if os.path.exists(po) and bool(R31.Z.F.finite(u)):
        ub = jnp.asarray(np.load(po))
        nrm = R31.Z.S6.Norm(hist["un"])
        du = float(nrm(u - ub))
        res["du_vs_saved_base"] = {"abs_scheme_norm": du, "e_est_base": rec.get("e_raw_final")}
    C.atomic_json(os.path.join(C.RESULTS, "replays", "%s__%s.json" % (sid, arm)), res)
    C.log("E36 REP %s %s: clause %s passes %s G/G0 %s accepted %s bitwise-vs-saved %s" % (
        sid, arm, res["clause"], res["passes"], ["%.3g" % x for x in res["G_over_G0"] if x is not None],
        res["accepted"], res["bitwise_vs_saved_base"]))
    if arm == "base" and diff:
        return 3                                         # base replay must reproduce the saved step bit for bit
    return 0


# ------------------------------------------------------------------------------------------------ verdicts
def job_eval():
    out = {}
    a = os.path.join(CHK, "id", "idS_TGVm_64_x10.json")
    if os.path.exists(a) and os.path.exists(E35_ID):
        fa, fb = json.load(open(a))["fingerprints"], json.load(open(E35_ID))["fingerprints"]
        out["S_switch_off_vs_previous_runner"] = {"bitwise": fa == fb, "n_steps": len(fa),
                                                  "previous_runner_sha": json.load(open(E35_ID))["code_sha256"]
                                                  .get("e31_run.py")}
    wz = {}
    for arm in ARMS:
        p = os.path.join(CHK, "id", "wz_SLABprm_64_x1_%s.json" % arm)
        if os.path.exists(p):
            wz[arm] = json.load(open(p))
    if "base" in wz:
        for arm in ("fwoff", "fwhoff"):
            if arm in wz:
                out["wz_%s_vs_base" % arm] = {"bitwise": wz[arm]["fingerprints"] == wz["base"]["fingerprints"],
                                              "n_steps": len(wz["base"]["fingerprints"])}
        for arm in ("fw", "fwh"):
            if arm in wz:
                out["wz_%s_smoke" % arm] = {"status": wz[arm]["status"],
                                            "f_u0_and_exact_tangent_unchanged":
                                                (wz[arm]["base_info"]["e36"]["fw"] or {}).get("f_u0_bitwise_unchanged"),
                                            "rel_diff_tangent": (wz[arm]["base_info"]["e36"]["fw"] or {})
                                                .get("rel_diff_frozen_vs_exact_tangent_along_f0"),
                                            "passes": [f["passes"] for f in wz[arm]["fingerprints"]],
                                            "passes_base": [f["passes"] for f in wz["base"]["fingerprints"]]}
    bl = {}
    for arm in ("base", "fwhoff"):
        p = os.path.join(CHK, "id", "wz_BLOBcm_64_x1_%s.json" % arm)
        if os.path.exists(p):
            bl[arm] = json.load(open(p))
    if len(bl) == 2:
        out["wz_BLOBcm_64_fwhoff_vs_base"] = {"bitwise": bl["fwhoff"]["fingerprints"] == bl["base"]["fingerprints"],
                                              "n_steps": len(bl["base"]["fingerprints"])}
    need = ["S_switch_off_vs_previous_runner", "wz_fwoff_vs_base", "wz_fwhoff_vs_base", "wz_BLOBcm_64_fwhoff_vs_base"]
    out["PASS"] = all(k in out and out[k]["bitwise"] for k in need)
    C.atomic_json(os.path.join(CHK, "lap_identity.json"), out)
    print(json.dumps(out, indent=1))
    return 0 if out["PASS"] else 1


def main():
    a = sys.argv[1:]
    if a and a[-2:-1] == ["--e36tag"]:
        a = a[:-2]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "idS":
        return job_idS(a[1])
    if a[0] == "wz":
        M = float(a[2])
        return job_wz(a[1], int(M) if M == int(M) else M, int(a[3]), a[4], a[5])
    if a[0] == "save":
        return job_save(a[1])
    if a[0] == "rep":
        return job_rep(a[1], a[2])
    if a[0] == "eval":
        return job_eval()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
