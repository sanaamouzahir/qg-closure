"""X4 switches on the FULL E31 stack, laptop CPU, 8^3 E8b toy context (E35 harness: e35_common.bootstrap /
base_install with cx_override; production step code; exact products = the E36 part of run_entry: xtan + xslope +
exact start quotient; instruments off).  One fresh process per arm.
Arms per family case (TGVm_64 = S, Q1a_128 = H): base, base2 (determinism), off_mod (x4s_switch imported and every X4
flag off: must equal base bit for bit), embnd, embest, hems, hems+embest.
Checks: status ok; f-law (E36 law) held on every step; +emb arms: every step from the second march step on reads
Ndot_n from the carried Jfn_emb, every e_emb finite, the estimator's own preconditioner counters recorded apart;
+hems: start.starter, no ramp steps, the HEMS step's f-law.
    <jax python> x4s_toy.py            -> ../checks/toy_x4s.json (driver)
    <jax python> x4s_toy.py --one CASE M NINT ARM OUT.json   (child)
"""
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CHK = os.path.join(HERE, "..", "checks")
CELLS = (("TGVm_64", 20, 4), ("Q1a_128", 20, 4))
ARMS = ("base", "base2", "off_mod", "embnd", "embest", "hems", "hems+embest", "hpred", "hpred+embnd", "edeg3",
        "edeg3+hems", "p9pc", "p9pc20")


def one(case, M, nint, arm, outp):
    sys.path.insert(0, os.path.join(EXP, "E35_robustness_cost_arms", "code"))
    import e35_common as C                         # sets JAX_PLATFORMS=cpu before any jax import
    tag = "x4s_toy_%s_%s_%d" % (case, arm.replace("+", "_"), os.getpid())
    R31 = C.bootstrap(tag)
    sys.path.insert(0, os.path.join(EXP, "E8b_order_diagnosis", "code"))
    import e8b_toy as TOY
    cxo = TOY.FakeCtx(0.05)
    cxo.recon_info = {"flag": {"class": "TOY"}}
    toks0 = arm.split("+")
    cx, binfo = C.base_install(R31, case, "linear", cx_override=cxo,
                               setname=("pe_deg3" if "edeg3" in toks0 else None))
    R31.ref_path = lambda case_, c: None
    R31.E36.update(xtan=True, xslope=True, on=True, mech=False, lin=False, start_tan=0)
    R31.FW.update(on=False, hllc=False, jC=None)
    R31.INSTR["on"] = False

    def jf_tan(u, fu):
        if R31.E36.get("count_start"):
            R31.E36["start_tan"] += 1
        return cx.ops._jC(u, fu)
    cx.jf = jf_tan
    starter = "ramp"
    toks = arm.split("+")
    R31.EMB.update(on=False, ewom=None, info=None, mode=None)
    if arm != "base" and arm != "base2":
        sys.path.append(HERE)
        import x4s_switch as X4S
        R31.HEMS["mod"] = R31.EMB["mod"] = X4S
        if "hems" in toks:
            starter = "hems"
            R31.HEMS["coef"], R31.HEMS["info"] = X4S.load_hems(binfo["set"], R31.O.SETS)
        if "p9pc" in toks or "p9pc20" in toks:
            import x4s_p9 as X4P
            R31.X4X.update(p9=(20 if "p9pc20" in toks else 10), p9mod=X4P)
        if "hpred" in toks:
            R31.HPRED["on"] = True
            X4S.install_hpred(R31)
        emb = [t for t in toks if t in ("embest", "embnd")]
        if emb:
            R31.EMB["ewom"], R31.EMB["info"] = X4S.load_ewom(binfo["set"], R31.O.SETS)
            R31.EMB["mode"] = "rational" if emb[0] == "embest" else "bound"
            R31.EMB["info"] = dict(R31.EMB["info"], mode=R31.EMB["mode"])
            R31.EMB["on"] = True
    fps, recs = [], []
    LAST = {"u": None}
    orig = R31.run_one_step

    def wrapper(S, cx_, hist, dt, mem, e_hist, j, M_):
        out = orig(S, cx_, hist, dt, mem, e_hist, j, M_)
        u, fu, q, info, mo, rec, st = out
        fps.append(R31.step_fingerprint(u, fu, q, rec, mo, info))
        LAST["u"] = u
        r = {"j": j, "clause": rec.get("stop_fired"), "passes": rec.get("passes"), "n_f": rec.get("n_f"),
             "un2": hist.get("un2") is not None, "Jfn_emb": hist.get("Jfn_emb") is not None,
             "e1_e_raw": [x.get("e_raw") for x in rec.get("e1_log") or []],
             "pred": (info.get("pred") or {}).get("kind_detail"), "G0": rec.get("G0"),
             "inner_per_pass": rec.get("inner_its_per_pass"), "cls": type(st).__name__,
             "p9": getattr(st, "p9_record", None)}
        recs.append(r)
        return out
    R31.run_one_step = wrapper
    t0 = time.perf_counter()
    row = R31.march(cx, case, M, nint, "X4TOY|%s|x%s|%s" % (case, M, arm), "base", starter, set())
    steps = row.get("steps") or []
    st = row.get("start") or {}
    laws = [(s.get("f_law") or {}).get("ok") for s in steps] + [(r.get("f_law") or {}).get("ok")
                                                                for r in st.get("ramp_steps") or []]
    if st.get("hermite_step"):
        laws.append((st["hermite_step"].get("f_law") or {}).get("ok"))
    emb = [s.get("embest") for s in steps]
    res = {"case": case, "M": M, "nint": nint, "arm": arm, "status": row.get("status"), "starter": st.get("starter"),
           "n_ramp_steps": len(st.get("ramp_steps") or []), "f_laws": laws, "fingerprints": fps, "per_step": recs,
           "embest": emb, "start_hems": st.get("hems"), "wall_s": time.perf_counter() - t0,
           "peak_rss_gb": C.peak_rss_gb()}
    if LAST["u"] is not None:
        import numpy as np
        np.save(outp + ".u.npy", np.asarray(LAST["u"]))
    res["set"] = binfo["set"]
    json.dump(res, open(outp, "w"), indent=1, default=str)
    print("X4TOY %s %s: status %s, %d steps, laws %s" % (case, arm, row.get("status"), len(steps), laws))
    return 0


def check(case, rows):
    out = {}
    fa = rows["base"].get("fingerprints")
    out["base_vs_base2_bitwise"] = bool(fa) and fa == rows["base2"].get("fingerprints")
    out["base_vs_off_mod_bitwise"] = bool(fa) and fa == rows["off_mod"].get("fingerprints")
    for arm in ARMS[3:]:
        r = rows[arm]
        ok = r.get("status") == "ok" and bool(r.get("f_laws")) and all(x is True for x in r["f_laws"])
        d = {"status": r.get("status"), "laws_all_ok": ok, "differs_from_base": r.get("fingerprints") != fa}
        if "emb" in arm:
            ev = [e for e in (r.get("embest") or []) if e]
            vals = [v for e in ev for v in e.get("e_emb") or []]
            d["n_e_emb"] = len(vals)
            d["all_e_emb_finite"] = bool(vals) and all(isinstance(v, float) and math.isfinite(v) for v in vals)
            d["carried_Jfn_emb_on_steps_with_un2"] = all(p["Jfn_emb"] for p in r["per_step"] if p["un2"])
            d["mode"] = ev[0].get("mode") if ev else None
            d["cost_first_step"] = ev[0].get("cost") if ev else None
            d["ratio_emb_over_7_1440"] = [x.get("ratio_emb_over_old") for e in ev for x in e.get("per_eval") or []][:8]
            ok = ok and d["all_e_emb_finite"] and d["carried_Jfn_emb_on_steps_with_un2"]
        if "hpred" in arm:
            d["pred_kinds"] = sorted(set(str(p["pred"])[:40] for p in r["per_step"]))
            d["G0_per_step"] = [p["G0"] for p in r["per_step"]]
            d["G0_base"] = [p["G0"] for p in rows["base"]["per_step"]]
            ok = ok and all(str(p["pred"]).startswith("explicit Hermite") for p in r["per_step"])
        if "edeg3" in arm:
            d["set"] = r.get("set")
            ok = ok and r.get("set") == "pe_deg3"
        if "p9pc" in arm:
            import numpy as np
            pb = os.path.join(CHK, "toy", "%s_base.json.u.npy" % case)
            pa = os.path.join(CHK, "toy", "%s_%s.json.u.npy" % (case, arm))
            ub, ua = np.load(pb), np.load(pa)
            sc = np.max(np.abs(ub.reshape(ub.shape[0], -1)), axis=1).reshape((-1,) + (1,) * (ub.ndim - 1))
            d["end_state_rel_diff_vs_base"] = float(np.sqrt(np.mean(((ua - ub) / sc) ** 2)))
            d["outer_vectors_per_step"] = [sum(p["inner_per_pass"] or []) for p in r["per_step"]]
            d["outer_vectors_per_step_base"] = [sum(p["inner_per_pass"] or []) for p in rows["base"]["per_step"]]
            d["p9_inner_its_per_step"] = [(p["p9"] or {}).get("inner_its_total") for p in r["per_step"]]
            d["p9_tangents_per_step"] = [(p["p9"] or {}).get("n_tan") for p in r["per_step"]]
        if "hems" in arm:
            d["starter"] = r.get("starter")
            d["n_ramp_steps"] = r.get("n_ramp_steps")
            ok = ok and r.get("starter") == "HEM-S (one-step Hermite start, no ramp)" and r.get("n_ramp_steps") == 0
        d["pass"] = bool(ok)
        out[arm] = d
    out["pass"] = out["base_vs_base2_bitwise"] and out["base_vs_off_mod_bitwise"] and all(
        out[a]["pass"] for a in ARMS[3:])
    return out


def main():
    os.makedirs(os.path.join(CHK, "toy"), exist_ok=True)
    allres = {}
    for case, M, nint in CELLS:
        rows = {}
        for arm in ARMS:
            p = os.path.join(CHK, "toy", "%s_%s.json" % (case, arm.replace("+", "_")))
            with open(p + ".log", "w") as fh:
                rc = subprocess.run([sys.executable, "-W", "ignore", os.path.abspath(__file__), "--one", case,
                                     str(M), str(nint), arm, p], stdout=fh, stderr=subprocess.STDOUT).returncode
            rows[arm] = json.load(open(p)) if (rc == 0 and os.path.exists(p)) else {"rc": rc}
            print(case, arm, "rc", rc, rows[arm].get("status"), rows[arm].get("f_laws"), flush=True)
        allres[case] = check(case, rows)
        print("CHECK", case, json.dumps(allres[case], default=str), flush=True)
    allres["PASS"] = all(v["pass"] for k, v in allres.items() if isinstance(v, dict))
    json.dump(allres, open(os.path.join(CHK, "toy_x4s.json"), "w"), indent=1, default=str)
    print("TOY X4S", "PASS" if allres["PASS"] else "FAIL")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        a = sys.argv[2:]
        sys.exit(one(a[0], int(a[1]), int(a[2]), a[3], a[4]))
    main()
