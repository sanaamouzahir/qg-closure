"""hl_job7.py -- the job steps of ruling 7 (Sanaa, 19 Nov): HERMES on the lock, the Part I case (TGC_64, 28 rungs) and the
trained conduction TGVL_64 (12 rungs).  No jax here; every solver run is a child process (hl_driver.py), packed by cs.py's
pool with cs9's card check (as hl_job.py).  Each step writes HL/done/<step>.json with 'ok' and the tree; a step refuses to
start unless the steps before it are ok at the same tree.
  stage7    (CPU)  (1) the Part I net price from the price-only table (HL/nettable, wp_table protocol, timed alone):
                   feq_measured + norm[n] + axpy[n] of that table; its f time against the rcs2 V2 table's f (> 2x or
                   < 0.5x = STOP); (2) the trained case's inputs: its V2 tables (wp16 main + rungs + agree.json) copied to
                   HL/inputs/wp16 sha-checked; its reference record (run_ltj2, staged on scratch) and every file it lists,
                   sha-checked; (3) the WP pricer reproduced: the published work-precision HERM / HERMES costs of TGVL_64
                   (report_wp_report2/runs_all.csv, C_measured_nn) recomputed by hl_v2price.WPPrice from the stored run
                   folders -- any difference > 1e-9 relative = STOP; (4) the champion net's sha
  dry7      (GPU)  3 steps after the start: HERM lock6 and HERMES lock6 on both cases; nof rc accepted; every charged key
                   priced by the case's own price (V2 + net / WP + net)
  smoke7    (GPU)  the same four runs again: the Section 10 record checks, the measured peaks (caps = the largest)
  campaign7 (GPU)  the identity runs FIRST (cs16 TGV kappa0 0.1 N 73 with all flags off: HERM and HERMES, each == the
                   stored run bit for bit), then the 132 runs of hl_driver.plan_rows7, longest first, then price7
  price7    (no jax) the Section 9 tables of every run priced by its case's price, hl_records_v2/ + report/runs7.csv
    python -B hl_job7.py stage7|dry7|smoke7|campaign7|price7 --hl HL [--run1 RUN1]"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import hl_job as J  # noqa: E402

S5 = J.S5
SCR = "/orcd/scratch/orcd/010/sanaamz"
WP16 = SCR + "/inloop1/wp16/run_1"
LTJ2 = SCR + "/inloop1/run_1/ladder/stage_pool"
TGVL_REF_SHA = "249ee5ef51ad3f41864a929e03d74731d007533bf34033d246f5148470251d23"
NET_DIR = SCR + "/inloop1/round2/stage/champ_r5_b8x64/model_zm"
NET_SHA = "6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364"
F_RATIO_MAX = 2.0
SHORT = (("TGC_64", "herm_lock6", 73), ("TGC_64", "hermes_lock6", 73), ("TGVL_64", "herm_lock6", 130),
         ("TGVL_64", "hermes_lock6", 130))


def f_seconds(T):
    """the mean over sample states of the f time (s) of a component table (rcs or wp_table: per_state[i].keys.f.mean)"""
    v = [float(ps["keys"]["f"]["mean"]) for ps in T.get("per_state", []) if "f" in (ps.get("keys") or {})]
    return sum(v) / len(v) if v else None


def case_env(hl, case, who, tag):
    """the child env of one run: the case's reference / setup root; HERMES: the champion net (as cs.solver_cmd)"""
    if case == "TGC_64":
        e = J.child_env(hl)
    else:
        e = dict(os.environ, G10P_SRC_OUT=LTJ2 + "/run_ltj2_out", G10P_SRC_WORK=LTJ2 + "/run_ltj2_work", IL_REC_OFF="1",
                 HL_PRICE_TABLE=os.path.join(hl, "inputs", "wp16", "tables", "TGVL_64__main.json"))
        e.pop("G10P_PRICE_ROOT", None)
        e.pop("LTJ_CASE_ROOT", None)
    if who == "HERMES":
        e.update(N2D3_NET=NET_DIR, N2D3_NET_SHA256=NET_SHA, N2D3_V3_NET_STOP_READS="D",
                 IL_DATA_ROOT=os.path.join(hl, "il_data7", tag))
    return e


def price_for(hl, case, N=None, run_dir=None):
    """the case's own price: TGC_64 = the rcs2 V2 table + the measured net price (stage7); TGVL_64 = the WP pricer"""
    import hl_v2price as V
    if case == "TGC_64":
        npj = J.done(hl, "stage7").get("net_price") or {}
        return V.V2Price(os.path.join(J.paths(hl)["inputs"], "v2", "TGC_64.json"), net_price=npj.get("price"))
    return V.WPPrice(os.path.join(hl, "inputs", "wp16"), "TGVL_64").bind(N or 1, run_dir)


# ------------------------------------------------------------------------------------------------ stage7
def reproduce_wp(hl, wp_out=WP16):
    """the published WP HERM / HERMES costs of TGVL_64 recomputed (WPPrice from the stored run folders)"""
    import hl_v2price as V
    pub = os.path.join(wp_out, "report_wp_report2", "runs_all.csv")
    rows = [r for r in csv.DictReader(open(pub, newline="")) if r["case"] == "TGVL_64" and r["arm"] in ("HERM", "HERMES")
            and r["source"].startswith("new")]
    out, ok = [], bool(rows)
    for r in rows:
        d = r["dir"].replace("/orcd/scratch/orcd/010/sanaamz/inloop1/wp16/run_1", wp_out)
        rw = J.rjson(os.path.join(d, "row.json"), {}) or {}
        P = V.WPPrice(os.path.join(hl, "inputs", "wp16"), "TGVL_64").bind(int(r["N"]), d)
        st = (rw.get("ledger_by_comp") or {}).get("start") or {}
        try:
            c = P.run_cost(rw.get("ledger") or {}, st)
        except Exception as ex:                                     # noqa: BLE001
            c = "%s: %s" % (type(ex).__name__, ex)
        w = float(r["C_measured_nn"]) if r.get("C_measured_nn") not in ("", None) else None
        eq = isinstance(c, float) and w is not None and abs(c - w) <= 1e-9 * max(1.0, abs(w))
        ok = ok and eq
        out.append(dict(arm=r["arm"], N=int(r["N"]), published=w, recomputed=c, equal=eq))
    return dict(ok=ok, n=len(out), rows=out, source=pub)


def stage7(a):
    J.need(a.hl, "stage", "ref_check")
    P = J.paths(a.hl)
    res = dict(tree_commit=J.tree())
    # (1) the Part I net price
    import hl_v2price as V
    nt = os.path.join(a.hl, "nettable", "tables", "TGC_64__net.json")
    T = J.rjson(nt, {}) or {}
    if not T.get("complete"):
        res.update(ok=False, why="no complete price-only table %s" % nt)
        J.wjson(os.path.join(a.hl, "done", "stage7.json"), res)
        return 3
    price, parts = V.net_price_of(nt)
    f_new = f_seconds(T)
    f_rcs2 = f_seconds(J.rjson(os.path.join(P["inputs"], "v2", "TGC_64.json"), {}) or {})
    ratio = (f_new / f_rcs2) if (f_new and f_rcs2) else None
    res["net_price"] = dict(price=price, parts=parts, table=nt, table_sha256=J.sha(nt), f_s=f_new, f_rcs2_s=f_rcs2,
                            f_ratio=ratio, f_ratio_ok=bool(ratio and 1.0 / F_RATIO_MAX <= ratio <= F_RATIO_MAX),
                            gpu=T.get("gpu"), node=T.get("node"), job=T.get("job"), net=T.get("nn_net"))
    # (2) the trained case's inputs
    log = []
    ok2 = True
    for f in ("TGVL_64__main.json", "TGVL_64__rungs.json", "agree.json"):
        src = os.path.join(WP16, "tables", f)
        if os.path.exists(src):
            ok2 = J.copy_checked(src, os.path.join(a.hl, "inputs", "wp16", "tables", f), log) and ok2
        elif f != "TGVL_64__rungs.json":
            ok2 = False
            log.append(dict(src=src, ok=False, missing=True))
    ref = os.path.join(LTJ2, "run_ltj2_out", "json", J.CAMP, "reference", "TGVL_64.json")
    rr = J.rjson(ref, {}) or {}
    bad = []
    for grp in ("files_read_sha256", "files_written_sha256"):
        for k, v in (rr.get(grp) or {}).items():
            p = v["path"]
            for old, new in (("/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2", LTJ2 + "/run_ltj2_work"),):
                if p.startswith(old):
                    p = new + p[len(old):]
            if not os.path.exists(p) or J.sha(p) != v["sha256"]:
                bad.append((grp, k, p))
    res["tgvl"] = dict(ok=bool(ok2 and J.sha(ref) == TGVL_REF_SHA and not bad and rr.get("complete")), files=log,
                       reference=ref, reference_sha256=J.sha(ref), reference_files_bad=bad[:10],
                       n_reference_files=sum(len(rr.get(g) or {}) for g in ("files_read_sha256", "files_written_sha256")))
    # (3) the WP pricer reproduced
    res["wp_reproduced"] = reproduce_wp(a.hl) if res["tgvl"]["ok"] else dict(ok=False, why="inputs not ok")
    # (4) the champion net
    res["net_sha_ok"] = J.sha(os.path.join(NET_DIR, "weights.pkl")) == NET_SHA
    res["ok"] = bool(res["net_price"]["f_ratio_ok"] and res["tgvl"]["ok"] and res["wp_reproduced"]["ok"] and
                     res["net_sha_ok"])
    with open(os.path.join(a.hl, "STAGED_SHA256.txt"), "a") as fh:
        for x in log:
            if x.get("ok") and x.get("sha256"):
                fh.write("%s  %s\n" % (x["sha256"], os.path.relpath(x["dst"], a.hl)))
    J.wjson(os.path.join(a.hl, "done", "stage7.json"), res)
    J.say("stage7 %s: net price %.4g f (f ratio %s), TGVL inputs %s, WP reproduced %s (%d rows), net sha %s" % (
        "OK" if res["ok"] else "STOP", price, ratio, res["tgvl"]["ok"], res["wp_reproduced"].get("ok"),
        res["wp_reproduced"].get("n", 0), res["net_sha_ok"]))
    return 0 if res["ok"] else 3


# ------------------------------------------------------------------------------------------------ dry7 / smoke7
def short_runs(hl, sub):
    import hl_driver as D
    out = []
    for case, arm, N in SHORT:
        root = os.path.join(hl, sub)
        cmd = [J.PY, "-B", os.path.join(CODE, "hl_driver.py"), "run", "--case", case, "--N", str(N), "--arm", arm,
               "--out-root", root, "--max-steps", str(J.SMOKE_STEPS)]
        e = case_env(hl, case, D.who_of(arm), "%s_%s_%s_N%d" % (sub, case, arm, N))
        e.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        J.say("%s: %s" % (sub, " ".join(cmd)))
        rc = subprocess.call(cmd, env=e, cwd=J.SI)
        out.append((case, arm, N, rc, D.run_folder(root, arm, case, N) + "_smoke"))
    return out


def dry7(a):
    J.need(a.hl, "stage", "ref_check", "stage7")
    res, ok = dict(tree_commit=J.tree(), runs=[]), True
    for case, arm, N, rc, d in short_runs(a.hl, "dry7"):
        row = J.rjson(os.path.join(d, "row.json"), {}) or {}
        na, why = J.nof_accept(d, rc)
        try:
            miss = price_for(a.hl, case, N, d).missing(row.get("ledger") or {})
        except Exception as ex:                                     # noqa: BLE001
            miss = ["%s: %s" % (type(ex).__name__, ex)]
        nn = sum(v for k, v in (row.get("ledger") or {}).items() if k.startswith("nn["))
        r = dict(case=case, arm=arm, N=N, rc=rc, nof=why, missing=miss, net_calls=nn, run=d,
                 ok=bool(na and row and not miss))
        ok = ok and r["ok"]
        res["runs"].append(r)
    res["ok"] = ok
    J.wjson(os.path.join(a.hl, "done", "dry7.json"), res)
    J.say("dry7 %s: %s" % ("OK" if ok else "STOP", [(r["case"], r["arm"], r["ok"], r["missing"]) for r in res["runs"]]))
    return 0 if ok else 3


def section10_7(checks, run_row, steps, flags_want):
    c = dict(checks)
    out = {k: v for k, v in c.items() if isinstance(v, bool)}
    out["flags_as_arm"] = json.loads(run_row.get("flags") or "{}") == flags_want
    out["start_tol_3e-10"] = c.get("start_tol") == [3e-10]
    out["exit_budget_19"] = c.get("exit_budget") in ([19], [])
    out["exact_estimate_recorded"] = all(r.get("est_exact") is not None for r in steps if r["outcome"] == "full")
    if flags_want.get("predictor_rational"):
        out["predictor_rational_every_full_step"] = all(str(r.get("predictor") or "").startswith(("rational", "linear",
                                                                                                   "u_n"))
                                                        for r in steps if r["outcome"] == "full")
    return out


def smoke7(a):
    J.need(a.hl, "stage", "ref_check", "stage7", "dry7")
    import hl_driver as D
    import hl_tables as T
    from integrators.scheme import hermlocked as HL
    res, ok, peaks = dict(tree_commit=J.tree(), runs=[]), True, []
    for case, arm, N, rc, d in short_runs(a.hl, "smoke7"):
        row = J.rjson(os.path.join(d, "row.json"), {}) or {}
        pm = (row.get("peak_memory") or {}).get("peak_bytes_in_use")
        na, why = J.nof_accept(d, rc)
        recj = J.rjson(os.path.join(d, "hl_records", "hl_rec.json"))
        s10, C = {}, None
        if recj:
            rd = T.RecData(recj["rec"])
            meta = dict(recj["meta"], counted_steps=len(rd.steps))
            P = price_for(a.hl, case, N, d)
            tabs = T.build(rd, meta, P)
            T.write(os.path.join(d, "hl_records_v2"), tabs, extra_json=dict(priced="ruling 7 price"))
            s10 = section10_7(tabs["checks"], tabs["runs"][0], tabs["steps"], HL.FLAGSETS[D.ARMS7[arm][1]])
            s10["steps_equal_max_steps"] = len(rd.steps) == J.SMOKE_STEPS
            C = tabs["runs"][0]["C"]
            s10["C_priced"] = C is not None and math.isfinite(C)
        r = dict(case=case, arm=arm, N=N, rc=rc, nof=why, peak_bytes=pm, C=C, section10=s10,
                 failed=[k for k, v in s10.items() if not v], ok=bool(na and recj and pm and s10 and all(s10.values())))
        ok = ok and r["ok"]
        peaks.append(pm or 0)
        res["runs"].append(r)
    res.update(ok=ok, peak_bytes=max(peaks) if peaks else None)
    J.wjson(os.path.join(a.hl, "done", "smoke7.json"), res)
    J.say("smoke7 %s: peak %s B; failed %s" % ("OK" if ok else "STOP", res["peak_bytes"],
                                              [(r["case"], r["arm"], r["failed"]) for r in res["runs"] if not r["ok"]]))
    return 0 if ok else 3


# ------------------------------------------------------------------------------------------------ campaign7
def campaign7(a):
    J.need(a.hl, "stage", "ref_check", "stage7", "dry7", "smoke7")
    import cs
    import cs9  # noqa: F401  (packing check + OOM-aware retries installed on cs)
    import hl_driver as D
    card = cs9.card_mib()
    mf, nproc = J.caps(J.done(a.hl, "smoke7").get("peak_bytes"), card)
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    cs.say("caps from the smoke7 peak: mf %.3f x card %.0f MiB, %d processes" % (mf, card, nproc))
    # 1. the identity runs (HERM and HERMES, all flags off), ALONE, first
    for who in ("HERM", "HERMES"):
        idj = os.path.join(a.hl, "done", "identity7_%s.json" % who)
        if (J.rjson(idj, {}) or {}).get("ok"):
            continue
        out = os.path.join(a.hl, "identity7", who)
        cmd_who, e = cs.solver_cmd(a.run1, who, J.IDENT[0], J.IDENT[1], out)
        sub_ = "IL2" if who == "HERMES" else "plain"
        env = dict(e, NOF_OUT=out)
        if who == "HERMES":
            env.update(N2D3_NET=NET_DIR, N2D3_NET_SHA256=NET_SHA, IL_DATA_ROOT=os.path.join(a.hl, "il_data7", "identity"))
        da = os.path.join(out, J.IDENT[0], "N%04d" % J.IDENT[1], sub_)
        T = [cs.Task("identity7_%s" % who, [J.PY, "-B", os.path.join(CODE, "hl_driver.py"), "identity", "--out", out,
                                            "--who", who], env, "solver", (), 1.0,
                     done=lambda da=da: os.path.exists(os.path.join(da, "hl_records", "runs.csv")))]
        cs.run_dag(a.hl, T, 1, "identity %s" % who)
        db = os.path.join(a.run1, "solver", who, J.IDENT[0], "N%04d" % J.IDENT[1], sub_)
        rec = dict(J.identity_compare(da, db), new=da, stored=db, tree_commit=J.tree(), who=who)
        J.wjson(idj, rec)
        if not rec["ok"]:
            J.say("identity %s FAILED: STOP (no campaign run started)" % who)
            return 3
    J.say("identities OK (HERM, HERMES)")
    # 2. the 132 runs
    root = os.path.join(a.hl, "campaign7")
    tasks = []
    gate = cs.Task("identity7_gate", ["true"], {}, "solver", (), 0.0,
                   done=lambda: all((J.rjson(os.path.join(a.hl, "done", "identity7_%s.json" % w), {}) or {}).get("ok")
                                    for w in ("HERM", "HERMES")))
    for r in D.plan_rows7(root):
        d = D.run_folder(root, r["arm"], r["case"], r["rung"])
        who = D.who_of(r["arm"])
        cmd = [J.PY, "-B", os.path.join(CODE, "hl_driver.py"), "run", "--case", r["case"], "--N", str(r["rung"]), "--arm",
               r["arm"], "--out-root", root]
        tid = "r7_%s_%s_N%04d" % (r["case"], r["arm"], r["rung"])
        env = case_env(a.hl, r["case"], who, tid)
        env = {k: v for k, v in env.items() if os.environ.get(k) != v}       # only the task's own settings
        tasks.append(cs.Task(tid, cmd, env, "solver", ["identity7_gate"], float(r["rung"]) * (2.0 if who == "HERMES" else 1.0),
                             done=lambda d=d: os.path.exists(os.path.join(d, "hl_records", "runs.csv")) and
                             J.nof_accept(d, None)[0]))
    rc = cs.run_dag(a.hl, [gate] + tasks, nproc, "ruling 7 campaign, %d runs" % len(tasks))
    return max(rc, price7(a))


# ------------------------------------------------------------------------------------------------ price7
def price7(a):
    import hl_tables as T
    import section9 as S9
    root = os.path.join(a.hl, "campaign7")
    rows, bad, failed = [], [], []
    for dp, _dn, fn in os.walk(root):
        if "hl_rec.json" in fn and os.path.basename(dp) == "hl_records":
            rd_dir = os.path.dirname(dp)
            parts = rd_dir.replace(root, "").strip(os.sep).split(os.sep)    # arm / case / N.... / sub
            arm, case, N = parts[0], parts[1], int(parts[2][1:])
            j = J.rjson(os.path.join(dp, "hl_rec.json"))
            try:
                tabs = T.build(T.RecData(j["rec"]), j["meta"], price_for(a.hl, case, N, rd_dir))
                T.write(os.path.join(rd_dir, "hl_records_v2"), tabs, extra_json=dict(priced="ruling 7 price"))
                rows.append(dict(tabs["runs"][0], arm=arm))
            except Exception as ex:                                     # noqa: BLE001  recorded
                bad.append((rd_dir, "%s: %s" % (type(ex).__name__, str(ex)[:200])))
        if "summary.json" in fn:
            ok_, why_ = J.nof_accept(dp, None)
            if not ok_:
                failed.append((dp, why_))
    os.makedirs(os.path.join(a.hl, "report"), exist_ok=True)
    with open(os.path.join(a.hl, "report", "runs7.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(("arm",) + S9.names(S9.RUNS))
        for r in rows:
            w.writerow([r.get("arm")] + [T._f(r.get(c)) for c in S9.names(S9.RUNS)])
    J.wjson(os.path.join(a.hl, "done", "price7.json"), dict(ok=not bad, tree_commit=J.tree(), n=len(rows), errors=bad,
                                                         failed_runs=failed))
    J.say("price7: %d runs, %d errors, %d failed runs" % (len(rows), len(bad), len(failed)))
    return 0 if not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stage7", "dry7", "smoke7", "campaign7", "price7"))
    ap.add_argument("--hl", required=True)
    ap.add_argument("--run1", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "campaign7" and not a.run1:
        raise SystemExit("campaign7 needs --run1 (the sweep's run_1: the identity inputs)")
    return {"stage7": stage7, "dry7": dry7, "smoke7": smoke7, "campaign7": campaign7, "price7": price7}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
