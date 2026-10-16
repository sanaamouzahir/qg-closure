"""X4N on the FULL E31 stack, laptop CPU, 8^3 E8b toy context (nonlinear heat kappa ~ T^3 + advection: f'' != 0), the
versioned runner e31_run_x4n.py itself (aliased as 'e31_run' for the E35 bootstrap, which imports that name), production
step code, exact base (+e36 part of run_entry: xtan + xslope + exact start quotient).  One fresh process per arm.
Arms (H-family context Q1a_128 and S-family TGVm_64, M = 20, 4 intervals):
  base | full (hpred+xhess+embest+conv) | adapt (adaptcorr) | one (onecorr) | noH (hpred+xnohess+embest+e1r) |
  nohpred (xhess+embest+e1r) | oldest (hpred+xhess+e1r) | d3full / d3adapt / d3one (the same on +edeg3)
Checks: (T1) base is bitwise the e31_run_x3 off path fingerprints recorded by the X4 toy (identity of the off path);
(T2) every X4N step's f-law (X4N law) holds and rec.x4n is present; (T3) the state after the FIRST march step and at the
end: one / adapt vs full Newton on the same set, relative to the step's own e_est; passes per step; post-correction
|G_1| / e_est; nested tangents per step.
    <jax python> x4_newton_toy.py            -> ../checks/toy_x4n.json (driver)
    <jax python> x4_newton_toy.py --one CASE M NINT ARM OUT.json   (child)
"""
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
CHK = os.path.join(HERE, "..", "checks")
CELLS = (("Q1a_128", 20, 4), ("TGVm_64", 20, 4))
ARMS = {"base_e31": "", "base": "", "full": "hpred+xhess+embest+conv", "adapt": "adaptcorr", "one": "onecorr",
        "noH": "hpred+xnohess+embest+e1r", "nohpred": "xhess+embest+e1r", "oldest": "hpred+xhess+e1r",
        "d3full": "edeg3+hpred+xhess+embest+conv", "d3adapt": "edeg3+adaptcorr", "d3one": "edeg3+onecorr"}


def one(case, M, nint, arm, outp):
    sys.path.insert(0, os.path.join(EXP, "E35_robustness_cost_arms", "code"))
    import e35_common as C                            # env first (JAX_PLATFORMS=cpu, lane, guards), no runner import
    sys.path.insert(0, E31C)
    import importlib
    R4 = None
    if arm != "base_e31":                             # base_e31: the plain e31_run.py (off-path identity reference)
        R4 = importlib.import_module("e31_run_x4n")  # sets the deterministic flag before jax
        sys.modules["e31_run"] = R4                   # the E35 bootstrap imports 'e31_run': run the versioned file
    tag = "x4n_toy_%s_%s_%d" % (case, arm, os.getpid())
    R31 = C.bootstrap(tag)
    assert R4 is None or R31 is R4
    sys.path.insert(0, os.path.join(EXP, "E8b_order_diagnosis", "code"))
    import e8b_toy as TOY
    cxo = TOY.FakeCtx(0.05)
    cxo.recon_info = {"flag": {"class": "TOY"}}
    toks = [t for t in ARMS[arm].split("+") if t] + ["e36"]
    sys.path.append(HERE)
    import x4s_newton as XN
    toks = XN.parse(toks, "OURS")
    cx, binfo = C.base_install(R31, case, "linear", cx_override=cxo,
                               setname=("pe_deg3" if "edeg3" in toks else None))
    R31.ref_path = lambda case_, c: None
    R31.E36.update(xtan=True, xslope=True, on=True, mech=False, lin=False, start_tan=0)
    R31.FW.update(on=False, hllc=False, jC=None)
    R31.INSTR["on"] = False

    def jf_tan(u, fu):
        if R31.E36.get("count_start"):
            R31.E36["start_tan"] += 1
        return cx.ops._jC(u, fu)
    cx.jf = jf_tan
    R31.EMB.update(on=False, ewom=None, info=None, mode=None)
    if hasattr(R31, "X4NS"):
        R31.X4NS.update(on=False, mod=None, tan=None)
    if arm not in ("base", "base_e31"):
        import x4s_switch as X4S
        R31.HEMS["mod"] = R31.EMB["mod"] = X4S
        XN.unlock_deg3_estimator(X4S, toks)
        if "hpred" in toks:
            R31.HPRED["on"] = True
            X4S.install_hpred(R31)
        if "embest" in toks:
            R31.EMB["ewom"], R31.EMB["info"] = X4S.load_ewom(binfo["set"], R31.O.SETS)
            R31.EMB["mode"] = "rational"
            R31.EMB["info"] = dict(R31.EMB["info"], mode="rational")
            R31.EMB["on"] = True
        if "conv" in toks:
            R31.install_conv()
        if XN.X4N["e1r"]:
            XN.install_rule(R31.F, R31.Z.X, XN.X4N["onecorr"])
        R31.X4NS.update(on=XN.X4N["tan"] is not None, mod=XN, tan=XN.X4N["tan"])
    import numpy as np
    fps, raw, states = [], [], []
    orig = R31.run_one_step

    def wrapper(S, cx_, hist, dt, mem, e_hist, j, M_):
        out = orig(S, cx_, hist, dt, mem, e_hist, j, M_)
        u, fu, q, info, mo, rec, st = out
        fps.append(R31.step_fingerprint(u, fu, q, rec, mo, info))
        states.append(np.asarray(u))
        raw.append((j, rec, type(st).__name__, str((info.get("pred") or {}).get("kind_detail"))[:40]))
        return out                                    # rec is completed by post_step AFTER this call: read it later
    R31.run_one_step = wrapper
    t0 = time.perf_counter()
    row = R31.march(cx, case, M, nint, "X4NTOY|%s|x%s|%s" % (case, M, arm), "base", "ramp", set())
    recs = [{"j": j, "clause": rec.get("stop_fired"), "passes": rec.get("passes"), "n_f": rec.get("n_f"),
             "failed": rec.get("failed"), "G_true": rec.get("G_norms_true"),
             "e_raw": [y.get("e_raw") for y in rec.get("e1_log") or []], "cls": cls_,
             "f_law_ok": (rec.get("f_law") or {}).get("ok"), "f_law_mode": (rec.get("f_law") or {}).get("mode"),
             "inner_per_pass": rec.get("inner_its_per_pass"), "x4n": rec.get("x4n") or {}, "pred": pred_}
            for j, rec, cls_, pred_ in raw]
    st = row.get("start") or {}
    res = {"case": case, "M": M, "nint": nint, "arm": arm, "tokens": toks, "status": row.get("status"),
           "set": binfo["set"], "fingerprints": fps, "per_step": recs, "n_ramp_steps": len(st.get("ramp_steps") or []),
           "wall_s": time.perf_counter() - t0, "peak_rss_gb": C.peak_rss_gb()}
    if states:
        np.save(outp + ".states.npy", np.stack(states))
    json.dump(res, open(outp, "w"), indent=1, default=str)
    print("X4NTOY %s %s: status %s, %d calls" % (case, arm, row.get("status"), len(recs)))
    return 0


def check(case, rows):
    import numpy as np
    out = {}
    fa, fb = rows["base"].get("fingerprints"), rows["base_e31"].get("fingerprints")
    out["T1_x4n_off_bitwise_vs_e31_run"] = bool(fa) and fa == fb       # same session, same harness, same toy

    for arm in ARMS:
        r = rows[arm]
        if arm in ("base", "base_e31") or "per_step" not in r:
            out[arm] = {"status": r.get("status"), "rc": r.get("rc")}
            continue
        ps = r["per_step"]
        d = {"status": r.get("status"), "f_law_all_ok": all(p["f_law_ok"] is True for p in ps),
             "x4n_present": all(bool(p["x4n"]) for p in ps), "passes": [p["passes"] for p in ps],
             "clauses": [p["clause"] for p in ps],
             "nested_tangents": [p["x4n"].get("nested_tangents") for p in ps],
             "post_corr_G_over_e": [(p["G_true"][1] / p["e_raw"][1]) if (p["G_true"] and len(p["G_true"]) > 1
                                                                        and p["e_raw"] and len(p["e_raw"]) > 1
                                                                        and p["e_raw"][1]) else None for p in ps],
             "one_corr_would_accept": [p["x4n"].get("one_correction_would_accept") for p in ps]}
        ref = "d3full" if arm.startswith("d3") else "full"
        pa = os.path.join(CHK, "toy_x4n", "%s_%s.json.states.npy" % (case, arm))
        pr = os.path.join(CHK, "toy_x4n", "%s_%s.json.states.npy" % (case, ref))
        if arm != ref and os.path.exists(pa) and os.path.exists(pr):
            ua, ur = np.load(pa), np.load(pr)
            n = min(len(ua), len(ur))
            sc = np.max(np.abs(ur[-1].reshape(ur.shape[1], -1)), axis=1).reshape((-1,) + (1,) * (ur.ndim - 2))
            diffs = [float(np.sqrt(np.mean(((ua[k] - ur[k]) / sc) ** 2))) for k in range(n)]
            d["state_rel_diff_vs_full_per_call"] = diffs
            ef = [p["e_raw"][-1] for p in rows[ref]["per_step"][:n]]
            d["e_est_full_per_call"] = ef
        out[arm] = d
    return out


def gate():
    """Before EVERY child: MemAvailable >= 2336 MB (peak 0.45 GB rounded to 0.8 + 1.5 GB), no E35 item in PAUSE and no
    e35_ process with RSS > 4 GB (coordinator rule 2026-10-15 ~19:45).  WSL only (no /proc elsewhere: no gate)."""
    if not os.path.exists("/proc/meminfo"):
        return
    q = os.path.join(EXP, "E35_robustness_cost_arms", "logs", "queue.out")
    while True:
        av = int([ln.split()[1] for ln in open("/proc/meminfo") if ln.startswith("MemAvailable")][0]) // 1024
        last = ""
        try:
            for ln in open(q):
                if " PAUSE " in ln or " RESUME " in ln:
                    last = ln.split()[1]
        except OSError:
            pass
        big = False
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                cmd = open("/proc/%s/cmdline" % pid, "rb").read().decode(errors="ignore")
                if "e35_" in cmd and "x4_newton" not in cmd:
                    rss = int([ln.split()[1] for ln in open("/proc/%s/status" % pid) if ln.startswith("VmRSS")][0])
                    big = big or rss > 4 * 1024 * 1024
            except (OSError, IndexError, ValueError):
                pass
        if av >= 2336 and last != "PAUSE" and not big:
            return
        print("gate: waiting (avail %d MB, e35 last %s, e35 RSS>4GB %s)" % (av, last, big), flush=True)
        time.sleep(60)


def main():
    os.makedirs(os.path.join(CHK, "toy_x4n"), exist_ok=True)
    allres = {}
    for case, M, nint in CELLS:
        rows = {}
        for arm in ARMS:
            gate()
            p = os.path.join(CHK, "toy_x4n", "%s_%s.json" % (case, arm))
            with open(p + ".log", "w") as fh:
                rc = subprocess.run([sys.executable, "-W", "ignore", os.path.abspath(__file__), "--one", case,
                                     str(M), str(nint), arm, p], stdout=fh, stderr=subprocess.STDOUT).returncode
            rows[arm] = json.load(open(p)) if (rc == 0 and os.path.exists(p)) else {"rc": rc}
            print(case, arm, "rc", rc, rows[arm].get("status"), rows[arm].get("peak_rss_gb"), flush=True)
        allres[case] = check(case, rows)
        print("CHECK", case, json.dumps(allres[case], default=str)[:3000], flush=True)
    json.dump(allres, open(os.path.join(CHK, "toy_x4n.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        a = sys.argv[2:]
        sys.exit(one(a[0], int(a[1]), int(a[2]), a[3], a[4]))
    main()
