"""E35 checks (logged in LOG.md before READY).

  python e35_checks.py --unit
      pure python (no jax), seconds: the arms' pure formulas (Eisenstat-Walker eta incl. the safeguard, Armijo test,
      cycle test, theta bisection, the f-count laws per arm), the control-slot rule, the StepR35 patch anchors against
      e10_reuse.StepR.run (each exactly once), the L1-path tangent class = e31_run.jvp_cls (text), the E33 T3a hook the
      R4 arm imports, the saved-step registry against the recorded GPU entries (case, M, failing j, clause), every spec
      arm present (R1-R11, M1-M9), and the table generator on an empty result tree.
  python e35_checks.py --idrun <case> <M> <nint> <arm> <out.json> [--recon weno5z] [--set pe_run]
      one short march (e31_run.march, ramp start) with <arm> installed ('base' = nothing installed); writes the per-step
      fingerprints (e31_run.step_fingerprint) and the f-law results.  Used by --identity and --smoke.
  python e35_checks.py --identity
      switch-off identity, bit for bit: for each family cell (S: TGVm_64 10x; K: B2_64 5x with the limiter active; H:
      Q1a_128 90x) base twice (run-to-run determinism) and 'off_all' (every E35 machinery installed with every switch
      off: StepR35, predictor recorder, R8 heat-state patch, heat-block wrapper, step_setup wrapper, the L1 limiter
      switch in hard mode) -> every step's fingerprint must be identical.  results/checks/identity.json
  python e35_checks.py --smoke
      every arm ON on a 2-interval cell (it runs, its f-law holds, its switch fires where expected); no verdicts.
      results/checks/smoke.json
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
E35 = os.path.dirname(HERE)
EXP = os.path.dirname(E35)
CHK = os.path.join(E35, "results", "checks")
PY = sys.executable
LF = chr(10)


# ------------------------------------------------------------------------------------------------ unit (pure)
def unit():
    import e35_arms as A
    import e35_steps as ST
    out = {}
    # Eisenstat-Walker
    tau = 3e-3
    assert A.ew_eta(0, [1.0], None, tau)[0] == tau
    e1, why = A.ew_eta(1, [1.0, 0.1], tau, tau)
    assert abs(e1 - 0.9 * 0.01) < 1e-18 or e1 == tau, (e1, why)
    assert e1 == tau and why == "capped_tau_in"                       # 0.009 > 3e-3: capped at tau_in
    e2, why2 = A.ew_eta(2, [1.0, 0.1, 0.001], 3e-3, tau)
    assert abs(e2 - 0.9 * 1e-4) < 1e-18 and why2 == "ratio", (e2, why2)
    e3, why3 = A.ew_eta(1, [1.0, 0.01], 0.5, 0.9)                     # safeguard: 0.9 * 0.25 = 0.225 > 0.1
    assert abs(e3 - 0.225) < 1e-15 and why3 == "safeguard", (e3, why3)
    assert A.ew_eta(1, [1.0, float("nan")], None, tau)[0] == tau
    out["ew_eta"] = "ok"
    # Armijo, cycle, bisection
    assert A.armijo_ok(0.5, 1.0, 1.0) and not A.armijo_ok(0.99991, 1.0, 1.0) and A.armijo_ok(0.99989, 1.0, 1.0)
    assert not A.armijo_ok(float("nan"), 1.0, 0.5) and A.armijo_ok(0.99, 1.0, 0.25)
    assert A.cycle_test(0.3, 0.302, -1.0) and not A.cycle_test(0.3, 0.302, 1.0) and not A.cycle_test(0.2, 1.0, -1.0)
    assert not A.cycle_test(0.3, 0.0, -1.0) and not A.cycle_test(float("nan"), 0.3, -1.0)
    th, hi = A.bisect_theta(lambda t: t <= 0.3125, 60)
    assert th == 0.3125 and hi > th, (th, hi)
    th, hi = A.bisect_theta(lambda t: t < 0.7, 60)
    assert 0.7 - 1e-15 < th < 0.7 and th < 0.7, th
    out["armijo_cycle_bisect"] = "ok"
    # f-count laws
    base = {"f_law": {"n_p": 3, "n_K": 10, "delta": 0, "pred": 2 * 4 + 2 * 10, "ok": True}, "n_f": 28}
    assert A.f_law_arm(base, "base", "S", 2)["ok"] is True
    r2 = dict(base, n_f=28 + 4, e35_r2_rejected=2)
    assert A.f_law_arm(r2, "R2", "S", 2)["ok"] is True
    r6 = dict(base, n_f=2 + 3 + 1 + 20, e35_r6_fresh=1)
    assert A.f_law_arm(r6, "R6", "S", 2)["ok"] is True and A.f_law_arm(r6, "M1", "S", 2)["ok"] is True
    r6x = dict(r6, n_f=2 + 3 + 0 + 20 + 2, e35_r6_fresh=0, e35_final_true_G_extra=True)
    assert A.f_law_arm(r6x, "R6", "S", 2)["ok"] is True
    h5 = {"f_law": {"n_p": 2, "n_K": 6, "delta": 1}, "n_f": (2 - 1) + 2 + 1 + 6, "e35_r6_fresh": 1}
    assert A.f_law_arm(h5, "R6", "H", 1)["ok"] is True                # spec: n_p + 3 - delta + c_v n_K
    out["f_laws"] = "ok"
    # control-slot rule
    acc = [("ramp00", True, 1), ("ramp01", True, 1), ("j00002", False, 2), ("j00003", False, 3), ("j00004", False, 4)]
    assert ST.choose_controls(acc) == {"ctl_early": "j00002", "ctl_late": "j00004"}
    assert ST.choose_controls(acc[:3]) == {"ctl_early": "ramp00", "ctl_late": "j00002"}
    assert ST.choose_controls(acc[:2]) == {"ctl_early": "ramp00", "ctl_late": "ramp01"}
    out["controls_rule"] = "ok"
    # StepR35 anchors (text of e10_reuse.StepR.run)
    src = open(os.path.join(EXP, "E10_step_reuse", "code", "e10_reuse.py")).read()
    m = src[src.index("    def run(self, mem=None):"):src.index("    def _identity(")]
    counts = [m.count(old) for old, _ in A.PATCHES]
    assert counts == [1, 1, 1, 1], counts
    out["stepr35_anchors"] = counts
    # tangent class copy == e31_run.jvp_cls (class body text)
    import inspect
    e31 = open(os.path.join(EXP, "E31_lock_scheme", "code", "e31_run.py")).read()
    a = e31[e31.index("    class JvpStep(base):"):e31.index("    JvpStep.__name__")]
    b = inspect.getsource(A.jvp_cls_copy)
    b = b[b.index("    class JvpStep(base):"):b.index("    JvpStep.__name__")]
    assert a == b, "jvp_cls_copy drifted from e31_run.jvp_cls"
    out["jvp_copy"] = "verbatim"
    e33 = open(os.path.join(EXP, "E33_additional_elements", "code", "e33_arms.py")).read()
    assert "def apply_class_arms(S, arms, fam, ns=None" in e33 and "def make_rebuild_class(base, ns):" in e33
    out["e33_hooks"] = "present"
    # registry vs the recorded GPU entries
    import e35_common as C
    reg = {}
    for sid, s in ST.STEPS.items():
        if s["source"] != "rerun":
            p = os.path.join(EXP, "L1_continuous_limiter", "data", "pool", "E27", "O2", "stall",
                             "hist_Q1a_128_%s_j%d.npz" % (s["l1_replay"], s["j_fail"]))
            reg[sid] = {"l1_history_on_laptop": os.path.exists(p)}
            continue
        ent, lane = C.gpu_entry(s["eid"])
        assert ent is not None, ("no recorded entry", s["eid"])
        row = ent["row"]
        if s.get("ramp_fail"):
            rs = row["start"]["ramp_steps"][s["ramp_fail"] - 1]
            ok = rs.get("failed") and rs.get("stop_fired") == s["clause"]
        else:
            f = [x for x in row["steps"] if x.get("failed")]
            ok = bool(f) and f[0]["j"] == s["j_fail"] and f[0]["stop_fired"] == s["clause"]
        assert ok, (sid, "registry differs from the recorded entry")
        reg[sid] = {"lane": lane, "recorded": "j=%s %s" % (s["j_fail"], s["clause"]), "case_in_entry": row.get("case")}
        assert row.get("case") == s["case"] and float(row.get("M")) == float(s["M"]), (sid, row.get("case"), row.get("M"))
    out["registry_vs_gpu_entries"] = reg
    # spec arm coverage
    have = set(A.REPLAY_ARMS) | set(A.MARCH_ARMS)
    for k in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R11", "M1", "M3", "M4", "M5", "M6", "M7"):
        assert k in have, k
    assert any(x.startswith("R10") for x in have) and any(x.startswith("M2") for x in have)
    assert os.path.exists(os.path.join(HERE, "e35_m8_design.py")) and os.path.exists(os.path.join(HERE, "e35_m9_1d.py"))
    out["spec_arms_covered"] = "R1-R11, M1-M9"
    for sid in ST.STEPS:
        arms = ST.arms_for(sid)
        assert "base" in arms and all(a_ in A.REPLAY_ARMS for a_ in arms), (sid, arms)
    out["arms_for"] = {sid: ST.arms_for(sid) for sid in ST.STEPS}
    # tables on the current tree (must not raise)
    import e35_tables as T
    T.main()
    out["tables_generator"] = "runs"
    os.makedirs(CHK, exist_ok=True)
    json.dump(out, open(os.path.join(CHK, "unit.json"), "w", newline="\n"), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in ("arms_for", "registry_vs_gpu_entries")}, indent=1))
    print("UNIT PASS (%d registry rows checked against the recorded GPU entries)" % len(reg))
    return 0


# ------------------------------------------------------------------------------------------------ one short march
def idrun(case, M, nint, arm, outp, recon="linear", setname=None, toy=False):
    import e35_common as C
    import e35_arms as A
    tag = "idrun_%s_x%s_%s_%s" % (case, M, arm, os.getpid())
    R31 = C.bootstrap(tag, hot=(case == "HOT_64"))
    fam = R31.CASES31[case]["fam"]
    pre = None
    if (arm.startswith("R10") or arm == "off_all") and not toy:
        def pre():
            A.pre_ctx_limiter(arm if arm.startswith("R10") else "hard", C.L1C)
    cxo = None
    if toy:                                       # 8^3 E8b toy context (production step code; f = toy heat + advection)
        sys.path.insert(0, os.path.join(EXP, "E8b_order_diagnosis", "code"))
        import e8b_toy as TOY
        cxo = TOY.FakeCtx(0.05)
        cxo.recon_info = {"flag": {"class": "TOY"}}
    cx, binfo = C.base_install(R31, case, recon, setname=setname, pre_ctx=pre, cx_override=cxo)
    if toy:
        R31.ref_path = lambda case_, c: None              # no reference for the toy
    desc = None
    if arm != "base" and os.environ.get("E35_TEST_L1PATH") == "1":   # the L1-source installer on the E31 stack (toy)
        import types
        A.reset_records()
        ns = types.SimpleNamespace(F=R31.F, Z=R31.Z, O=R31.O, STALL=R31.STALL, CV=dict(R31.CV), JVP={"on": False},
                                   step_setup=None)
        desc = A.install_l1(ns, cx, arm, fam)
        desc["TEST"] = "install_l1 path (E31 Table-1 assertion bypassed: job_rep has none)"
        R31.table1_check = lambda *a_, **k_: {"bypassed": "E35 install_l1 toy test"}
    elif arm != "base":
        A.reset_records()
        desc = A.install(R31, cx, arm, fam, binfo["set"])
        if arm in ("R9", "R9d"):
            A.install_r9_rescue(R31.F, R31.Z)
    orig = R31.run_one_step
    fps, recs = [], []

    def wrapper(S, cx_, hist, dt, mem, e_hist, j, M_):
        out = orig(S, cx_, hist, dt, mem, e_hist, j, M_)
        u, fu, q, info, mo, rec, st = out
        rec["e35_r2_rejected"] = getattr(st, "_e35_nrej", 0)
        rec["e35_r6_fresh"] = getattr(st, "_e35_nfresh", 0)
        rec["e35_final_true_G_extra"] = "final_true_G_extra" in (info.get("diag") or {})
        fps.append(R31.step_fingerprint(u, fu, q, rec, mo, info))
        recs.append(rec)
        return out
    R31.run_one_step = wrapper
    t0 = time.perf_counter()
    row = R31.march(cx, case, M, nint, "E35ID|%s|x%s|%s" % (case, M, arm), "base", "ramp", set())
    laws = []
    for rec in recs:
        lw = A.f_law_arm(rec, arm if arm != "off_all" else "base", fam, R31.CV[fam])
        laws.append({"j": rec.get("j"), "clause": rec.get("stop_fired"), "passes": rec.get("passes"),
                     "n_f": rec.get("n_f"), "pred": lw.get("pred"), "ok": lw.get("ok")})
    res = {"case": case, "M": M, "nint": nint, "arm": arm, "desc": desc, "status": row.get("status"),
           "TEST_MODE": {k: v for k, v in A.TEST.items() if v}, "toy": bool(toy),
           "fingerprints": fps, "f_laws": laws, "records": {k: v for k, v in A.REC.items()},
           "wall_s": time.perf_counter() - t0, "peak_rss_gb": C.peak_rss_gb(), "set": binfo["set"],
           "code_sha256": C.code_shas()}
    C.atomic_json(outp, res)
    print("IDRUN %s x%s %s: %d steps, status %s, laws %s, peak %.2f GB" % (case, M, arm, len(fps), row.get("status"),
                                                                        [x["ok"] for x in laws], res["peak_rss_gb"] or -1))
    return 0


def _run(args, log):
    env = dict(os.environ)
    with open(log, "w") as fh:
        p = subprocess.run([PY, "-W", "ignore", os.path.abspath(__file__)] + args, stdout=fh, stderr=subprocess.STDOUT,
                           env=env, cwd=HERE)
    return p.returncode


IDCELLS = (("TGVm_64", 10, 2, "linear"), ("B2_64", 5, 3, "linear"), ("Q1a_128", 90, 2, "linear"))


def identity(cells=None):
    os.makedirs(os.path.join(CHK, "id"), exist_ok=True)
    out = {"what": "switch-off identity: base x2 (determinism) and off_all (every machinery, every switch off)",
           "cells": {}}
    sel = [c for c in IDCELLS if cells is None or c[0] in cells]
    for case, M, nint, recon in sel:
        rows = {}
        for arm, k in (("base", "a"), ("base", "b"), ("off_all", "o")):
            p = os.path.join(CHK, "id", "%s_x%s_%s.json" % (case, M, k))
            rc = _run(["--idrun", case, str(M), str(nint), arm, p], p + ".log")
            rows[k] = json.load(open(p)) if (rc == 0 and os.path.exists(p)) else {"rc": rc}
        fa, fb, fo = (rows[k].get("fingerprints") for k in ("a", "b", "o"))
        cmp_ = lambda x, y: (x is not None and y is not None and len(x) == len(y) and all(
            p == q for p, q in zip(x, y)))
        diffs = []
        if fa and fo:
            for i, (p, q) in enumerate(zip(fa, fo)):
                d = sorted(k for k in p if p.get(k) != q.get(k))
                if d:
                    diffs.append({"step": i, "differs_in": d})
        out["cells"]["%s_x%s" % (case, M)] = {"n_steps": len(fa or []), "base_vs_base_bitwise": cmp_(fa, fb),
                                              "base_vs_off_all_bitwise": cmp_(fa, fo), "diffs": diffs,
                                              "f_laws_base": [x["ok"] for x in rows["a"].get("f_laws") or []],
                                              "status": [rows[k].get("status") for k in ("a", "b", "o")],
                                              "peak_rss_gb": [rows[k].get("peak_rss_gb") for k in ("a", "b", "o")]}
        json.dump(out, open(os.path.join(CHK, "identity.json"), "w", newline="\n"), indent=1, default=str)
        print(case, out["cells"]["%s_x%s" % (case, M)], flush=True)
    ok = all(v["base_vs_base_bitwise"] and v["base_vs_off_all_bitwise"] and v["n_steps"] > 0
             for v in out["cells"].values())
    out["PASS"] = ok
    json.dump(out, open(os.path.join(CHK, "identity.json"), "w", newline="\n"), indent=1, default=str)
    print("IDENTITY %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


SMOKES = ([("TGVm_64", 10, 2, a, "linear", None) for a in ("R1", "R2", "R3", "R4", "R5", "R6", "R9", "R9d", "M2_m5",
                                                          "M3", "M4", "M6")]
          + [("TGVm_64", 10, 2, "M7", "linear", "pe_run")]
          + [("B2_64", 5, 2, a, "linear", None) for a in ("R11", "R10_d001", "R10_rh")]
          + [("Q1a_128", 90, 2, a, "linear", None) for a in ("R7", "R8", "R6", "R4")])


def smoke(only=None):
    os.makedirs(os.path.join(CHK, "smoke"), exist_ok=True)
    sp = os.path.join(CHK, "smoke.json")
    out = json.load(open(sp)) if os.path.exists(sp) else {"cells": {}}
    for case, M, nint, arm, recon, setname in SMOKES:
        key = "%s_x%s_%s" % (case, M, arm)
        if (only and arm not in only and case not in only) or out["cells"].get(key, {}).get("rc") == 0:
            continue
        p = os.path.join(CHK, "smoke", key + ".json")
        args = ["--idrun", case, str(M), str(nint), arm, p] + (["--set", setname] if setname else [])
        rc = _run(args, p + ".log")
        r = json.load(open(p)) if (rc == 0 and os.path.exists(p)) else {}
        recs = r.get("records") or {}
        out["cells"][key] = {"rc": rc, "status": r.get("status"), "f_laws": [x.get("ok") for x in r.get("f_laws") or []],
                             "clauses": [x.get("clause") for x in r.get("f_laws") or []],
                             "passes": [x.get("passes") for x in r.get("f_laws") or []],
                             "fired": {k: (len(v) if isinstance(v, list) else v) for k, v in recs.items()},
                             "peak_rss_gb": r.get("peak_rss_gb"), "wall_s": r.get("wall_s")}
        json.dump(out, open(sp, "w", newline="\n"), indent=1, default=str)
        print(key, out["cells"][key], flush=True)
    return 0


TOYCELLS = (("TGVm_64", 20, 3), ("Q1a_128", 20, 3), ("B2_64", 20, 3))
TOYARMS = {"TGVm_64": ("R1", "R2", "R3", "R4", "R5", "R6", "R9", "R9d", "R11", "M2_m5", "M2_m20", "M3", "M4", "M6"),
           "Q1a_128": ("R2", "R4", "R5", "R6", "R7", "R8", "R9", "M6"), "B2_64": ("R2", "R6", "R11", "M3")}


def toy_suite():
    """Toy (8^3 E8b context, the full E31 Stage-0 stack): base x2 + off_all bit for bit per family (S, H with item 5,
    K with the chord rebuilt every pass), then every arm ON (runs, f-law per step, fires where expected)."""
    d = os.path.join(CHK, "toy")
    os.makedirs(d, exist_ok=True)
    out = {"what": "toy (8^3 E8b) identity + arm smokes on the full E31 stack", "identity": {}, "arms": {}}
    for case, M, nint in TOYCELLS:
        fps = {}
        for arm, k in (("base", "a"), ("base", "b"), ("off_all", "o")):
            p = os.path.join(d, "%s_%s.json" % (case, k))
            rc = _run(["--toyrun", case, str(M), str(nint), arm, p], p + ".log")
            fps[k] = (json.load(open(p)) if rc == 0 else {"rc": rc})
        fa, fb, fo = (fps[k].get("fingerprints") for k in ("a", "b", "o"))
        out["identity"][case] = {"n_steps": len(fa or []), "base_vs_base": bool(fa) and fa == fb,
                                 "base_vs_off_all": bool(fa) and fa == fo,
                                 "laws_base": [x["ok"] for x in fps["a"].get("f_laws") or []],
                                 "clauses_base": [x["clause"] for x in fps["a"].get("f_laws") or []]}
        print("TOY identity", case, out["identity"][case], flush=True)
        for arm in TOYARMS[case]:
            p = os.path.join(d, "%s_%s.json" % (case, arm))
            rc = _run(["--toyrun", case, str(M), str(nint), arm, p], p + ".log")
            r = json.load(open(p)) if rc == 0 else {}
            fp = r.get("fingerprints") or []
            recs = r.get("records") or {}
            out["arms"]["%s_%s" % (case, arm)] = {
                "rc": rc, "laws": [x.get("ok") for x in r.get("f_laws") or []],
                "clauses": [x.get("clause") for x in r.get("f_laws") or []],
                "passes": [x.get("passes") for x in r.get("f_laws") or []],
                "differs_from_base": (fp != fa) if fp else None,
                "fired": {k: (len(v) if isinstance(v, list) else v) for k, v in recs.items()}}
            print("TOY arm", case, arm, out["arms"]["%s_%s" % (case, arm)], flush=True)
        json.dump(out, open(os.path.join(CHK, "toy.json"), "w", newline=LF), indent=1, default=str)
    out["identity_PASS"] = all(v["base_vs_base"] and v["base_vs_off_all"] for v in out["identity"].values())
    out["arms_all_ran"] = all(v["rc"] == 0 for v in out["arms"].values())
    json.dump(out, open(os.path.join(CHK, "toy.json"), "w", newline=LF), indent=1, default=str)
    print("TOY identity %s; arms ran %s" % (out["identity_PASS"], out["arms_all_ran"]))
    return 0


def check_eval(kind):
    """Pre-queue gate items (queue_E35.txt 'chk_*'): exit 1 on any failure, which stops e35_queue.sh.
    kind 'identity': the real-state idrun files (base a / base b / off_all) of S (TGVm_64 10x) and K (B2_64 5x) must
    agree bit for bit at every step.  kind 'e2e': the B264_x1 saved step's base replays (fail / ctl_early / ctl_late) and
    the off_all replay must equal the saved CPU step bit for bit; the R2 / R10_d001 replays and the two RK3 jobs ran."""
    out, ok = {}, True
    d = os.path.join(CHK, "id")
    if kind == "identity":
        for cell in ("TGVm_64_x10", "B2_64_x5"):
            fs = {}
            for k in ("a", "b", "o"):
                p = os.path.join(d, "%s_%s.json" % (cell, k))
                fs[k] = json.load(open(p))["fingerprints"] if os.path.exists(p) else None
            r = {"steps": len(fs["a"] or []), "base_vs_base": bool(fs["a"]) and fs["a"] == fs["b"],
                 "base_vs_off_all": bool(fs["a"]) and fs["a"] == fs["o"]}
            out[cell] = r
            ok = ok and r["base_vs_base"] and r["base_vs_off_all"]
    else:
        R = os.path.join(E35, "results", "replays")
        for slot, arm in (("fail", "base"), ("ctl_early", "base"), ("ctl_late", "base"), ("fail", "off_all")):
            p = os.path.join(R, "B264_x1__%s__%s.json" % (slot, arm))
            r = json.load(open(p)) if os.path.exists(p) else {}
            out["%s_%s" % (slot, arm)] = {"bitwise_vs_saved": r.get("bitwise_vs_saved"),
                                          "vs_gpu": (r.get("vs_gpu_record") or {}).get("same_passes_clause_inner")}
            ok = ok and r.get("bitwise_vs_saved") is True
        for slot, arm in (("fail", "R2"), ("fail", "R10_d001")):
            p = os.path.join(R, "B264_x1__%s__%s.json" % (slot, arm))
            out["%s_%s_ran" % (slot, arm)] = os.path.exists(p)
            ok = ok and os.path.exists(p)
        for arm in ("base", "R10_d001"):
            p = os.path.join(E35, "results", "rk3", "B264_x1__%s.json" % arm)
            out["rk3_%s_ran" % arm] = os.path.exists(p)
            ok = ok and os.path.exists(p)
    out["PASS"] = bool(ok)
    os.makedirs(CHK, exist_ok=True)
    json.dump(out, open(os.path.join(CHK, "real_%s.json" % kind), "w", newline=LF), indent=1, default=str)
    print("REAL %s %s %s" % (kind, "PASS" if ok else "FAIL", out))
    return 0 if ok else 1


def main():
    a = sys.argv[1:]
    if a[0] == "--eval":
        return check_eval(a[1])
    if a[0] == "--unit":
        return unit()
    if a[0] in ("--idrun", "--toyrun"):
        recon = a[a.index("--recon") + 1] if "--recon" in a else "linear"
        setname = a[a.index("--set") + 1] if "--set" in a else None
        M = float(a[2])
        return idrun(a[1], int(M) if M == int(M) else M, int(a[3]), a[4], a[5], recon, setname, a[0] == "--toyrun")
    if a[0] == "--toy":
        return toy_suite()
    if a[0] == "--identity":
        return identity(a[1].split(",") if len(a) > 1 else None)
    if a[0] == "--smoke":
        return smoke(a[1].split(",") if len(a) > 1 else None)
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
