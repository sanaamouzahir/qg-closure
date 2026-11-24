"""pf10_job.py -- the locked 3-D conduction sweep (sweep10: TGV kappa0 0.2, 0.252, 0.317, 0.4, 0.8 and KH kappa0 0.0336) rerun
with "HERM lock6 (exit rule on) + piece floor 1e-7" (NOT the lock; pf_lock.py: the ONE change is the fallback-piece floor
3e-10 -> 1e-7) at every rung where the locked HERM run (sweep10, job 29741306, tree a4b5dcf8; priced price10_ld13c) fell
back or did not complete, plus the next 2 finer rungs as IDENTITY CONTROLS (no fallback -> no piece -> must be the locked
run exactly: priced row and bit for bit; a mismatch = STOP, exit 5).  Sanaa / coordinator 24 Nov: does the piece tolerance
change HERM's cost on the TGV sweep.  PREPARE ONLY (not submitted until Sanaa defines the combined job).
ONE ORCD GPU job (pf10_job.slurm, mit_normal_gpu, one L40S, requeue on).  No jax here: every GPU step is a child
(pf10_run.py -> hermlocked/hl_job10.py 'run', the locked sweep's own entry, with hl_job10.child10's own env: cs16 run_1's
case roots read in place, HL_PRICE_TABLE = this RUN's staged copy of the case's table), packed by cs.py's pool (cs9).
Every input is pinned to a file that EXISTS ON ORCD (sha checked at stage):
  sweep10/inputs/cs16/tables/<case>__main.json (the V2 price tables the locked runs were priced on)
  sweep10/price10_ld13c/runs10_ld13.csv, sweep10/price10_fallback_kbar/runs10_fallback_kbar.csv (the locked HERM rows)
  sweep10/CODE_SHA256_hl.txt (the locked sweep's code: every listed file must have the same sha in the deployed tree)
  cmp20/run_2/report/cost_at_targets.csv (the comparators RK3 / RK4 / ARK3 / ARK4 on these cases, the TGV delivery's)
  cs16/run_1/cases/<case>/setup.json (W, h_RK3) and the reference records (hl_job10.REF_SHA)
Phases (resumable: RUN/done/phase_<p>.json): stage (CPU) -> smoke (GPU: TGV 0.8 N 130 + KH 0.0336 N 160, 6 steps) ->
controls (GPU) -> ctlcheck (CPU, STOP on mismatch) -> ladders (GPU) -> price (CPU) -> deliver (CPU:
RUN/deliver/tgv_sweep_pf1e-7_<date>/) ; dry (laptop: plan + wall estimate from the fetched ld13c / kbar tables).
    python -B pf10_job.py stage|smoke|controls|ctlcheck|ladders|price|deliver|dry --out RUN [--ld13 P --kbar P]
Exit: 0 ok; 2 refused; 3 smoke failed; 5 identity controls FAILED (STOP); 6 a delivery check failed."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
HLD = os.path.join(S5, "hermlocked")
for _d in (HLD, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import pf_job as PJ  # noqa: E402  (kc_job helpers, compare_controls, estimate, code_same; pure python)
import pf_lock as PF  # noqa: E402
import pf10_price as PP  # noqa: E402

KJ = PJ.KJ
LABEL = "HERM lock6 (exit rule on) + piece floor 1e-7 (NOT the lock)"
SCR = "/orcd/scratch/orcd/010/sanaamz"
SW10 = SCR + "/hermlocked3d/sweep10"
CS16 = SCR + "/inloop1/cs16/run_1"
CMP20_REPORT = SCR + "/cmp20/run_2/report"
CASES = ("TGVk0p2_64", "TGVk0p252_64", "TGVk0p317_64", "TGVk0p4_64", "TGVk0p8_64", "KHk0p0336_64")
KAPPA = dict(zip(CASES, (0.2, 0.252, 0.317, 0.4, 0.8, 0.0336)))
W_PIN = dict(zip(CASES, (4270, 5479, 7010, 8974, 18472, 6732)))
H_PIN = dict(zip(CASES, (0.00019112007561223164, 0.00014895003672444007, 0.00011640355929482334, 9.093229155220568e-05,
                         4.417677549554212e-05, 0.00011391856016490714)))
SETUP_SHA = dict(zip(CASES, ("6c47edac27b61876bff57a140ca5f85ca922f64047a9c5df0a64b9caa3077b01",
                             "3afbdb22e29384d7f95532f2b544660120c930eabaca3ae08f4ee8fc40aedec9",
                             "999195d047bf5614670956395c24882e40e85d220300cfad16f240fcab283149",
                             "34e8e43830c4edeb7a5cd587f4204d997ed4cececa92ba8261ba7c30bbe46007",
                             "a71087425ed5b92abef8211b969ce80df21767d983421e40134b0a28b8ca40b4",
                             "121b69bf4e59a39a6045800ca0b1f1a9d94fe685f51e6b3cedb4ad9deaa239ff")))
TABLE_SHA = dict(zip(CASES, ("3c676bb90ab32d0251b77d7d3d411d92ea8cef31cbf37d734587910783eb7649",
                             "ae07a80a1cf1e0239758a383a08e120781719f99d96512ef8f304adb11d0b2bc",
                             "dfac3064b1e816057e0b5e3cf540b14489f6026b172befcac193d71159dc004f",
                             "218b57ccd07f72c6d75dd27848e946bc0dbee3ceff258a9e4cd6bad6027b68f5",
                             "b520308dcf4b7ae8102a50f7c6eef85a0082396c2ee8f59343d660557456910f",
                             "3bdd12eb72bbe066250910320e1692ca71322e258c38781eac5f5033701f1635")))
LD13C_SHA = "63e9bdd3d87a72f82a9ab4ded776988d617ea1f953600d2af51f4ceb27d6e2f1"
KBAR_SHA = "494078f48ca7dc520fa9cc267c7ba27137cbba7ba67ec491a25a173cb9e12a69"
CMP20_SHA = "413ecfa8ad9c5cf1d656f66217fb8e9ff03997026f4cdbd7306eb154e0573a9c"
SMOKE = (("TGVk0p8_64", 130, 6), ("KHk0p0336_64", 160, 6))
NPROC_MAX = 9
SMOKE_PEAK_FALLBACK = None

rjson, wjson, sha, copy_checked = KJ.rjson, KJ.wjson, KJ.sha, KJ.copy_checked
say = PJ.say


def P(out):
    return dict(inputs=os.path.join(out, "inputs"), tables=os.path.join(out, "inputs", "cs16", "tables"),
                plan=os.path.join(out, "plan10.json"), checks=os.path.join(out, "checks"), runs=os.path.join(out, "runs10"),
                smoke=os.path.join(out, "smoke10"), ld13=os.path.join(out, "inputs", "sweep10", "runs10_ld13c.csv"),
                kbar=os.path.join(out, "inputs", "sweep10", "runs10_fallback_kbar.csv"),
                locked_csv=os.path.join(out, "inputs", "sweep10", "locked_runs_by_rung.csv"),
                cmp_cat=os.path.join(out, "inputs", "cmp20", "cost_at_targets.csv"))


def cases_info():
    return {c: dict(W=W_PIN[c], kappa0=KAPPA[c]) for c in CASES}


def make_plan(locked_csv):
    plan = PJ.plan_from_locked(PJ.read_locked(locked_csv), CASES, KAPPA)
    plan.update(label=LABEL, source="sweep10 price10_ld13c (herm_lock6 rows)")
    plan["estimate"] = PJ.estimate(plan)
    return plan


def listing():
    return dict(cs16=KJ.listing(CS16, ("cases", "ref_out", "ref_work")),
                sweep10=KJ.listing(SW10, ("runs10/herm_lock6", "inputs", "price10_ld13c", "price10_fallback_kbar")))


# ------------------------------------------------------------------------------------------------ stage
def stage(a):
    import hl_job10 as J10
    p = P(a.out)
    res, ok = dict(cases={}), True
    for c in CASES:
        r = dict(table=copy_checked(os.path.join(SW10, "inputs", "cs16", "tables", "%s__main.json" % c),
                                    os.path.join(p["tables"], "%s__main.json" % c), TABLE_SHA[c]),
                 setup=copy_checked(os.path.join(CS16, "cases", c, "setup.json"),
                                    os.path.join(p["inputs"], "cases", c, "setup.json"), SETUP_SHA[c]),
                 reference=copy_checked(J10.REF % c, os.path.join(p["inputs"], "reference", c + ".json"), J10.REF_SHA[c]))
        s = rjson(os.path.join(p["inputs"], "cases", c, "setup.json"), {}) or {}
        r["W_h_pinned"] = (s.get("window") == W_PIN[c] and s.get("h_rk3") == H_PIN[c] and bool(s.get("complete")))
        r["ok"] = all(r.values())
        res["cases"][c] = r
        ok = ok and r["ok"]
    res["ld13c"] = copy_checked(os.path.join(SW10, "price10_ld13c", "runs10_ld13.csv"), p["ld13"], LD13C_SHA)
    res["kbar"] = copy_checked(os.path.join(SW10, "price10_fallback_kbar", "runs10_fallback_kbar.csv"), p["kbar"], KBAR_SHA)
    res["cmp20"] = copy_checked(os.path.join(CMP20_REPORT, "cost_at_targets.csv"), p["cmp_cat"], CMP20_SHA)
    okc, rows = PJ.code_same(os.path.join(SW10, "CODE_SHA256_hl.txt")) if os.path.isfile(
        os.path.join(SW10, "CODE_SHA256_hl.txt")) else (False, [])
    res["lock_code_same_as_sweep10"] = dict(ok=okc, n=len(rows), bad=[r for r in rows if not r["ok"]])
    ok = ok and res["ld13c"] and res["kbar"] and res["cmp20"] and okc
    if res["ld13c"] and res["kbar"]:
        PP.write_rbr(PP.ld13_to_rbr(p["ld13"], p["kbar"]), p["locked_csv"])
        plan = make_plan(p["locked_csv"])
        wjson(p["plan"], plan)
        res["plan"] = dict(n_runs=plan["n_runs"], n_controls=plan["n_controls"],
                           per_case={c: v["n_runs"] for c, v in plan["cases"].items()}, estimate=plan["estimate"])
    if not os.path.isfile(os.path.join(p["checks"], "inputs_listing_stage.json")):
        wjson(os.path.join(p["checks"], "inputs_listing_stage.json"), listing())
    res["ok"] = bool(ok)
    wjson(os.path.join(p["checks"], "stage.json"), res)
    say("stage10 %s: cases %s; ld13c %s kbar %s cmp20 %s; sweep10 code %s (%d files); plan %s" % (
        "OK" if ok else "REFUSED", {c: v["ok"] for c, v in res["cases"].items()}, res["ld13c"], res["kbar"],
        res["cmp20"], okc, len(rows), res.get("plan", {}).get("per_case")))
    if ok:
        PJ.done_phase(a.out, "stage", dict(ok=True))
    return 0 if ok else 2


# ------------------------------------------------------------------------------------------------ children
def child(out, case, N, root, max_steps=None):
    """hl_job10.child10's command and env (the locked sweep's own), with pf10_run.py in place of hl_job10.py"""
    import hl_job8 as J8
    import hl_job10 as J10
    cmd, env = J10.child10(out, J8.CS16, case, "herm_lock6", N, root, max_steps)
    assert os.path.basename(cmd[2]) == "hl_job10.py" and cmd[3] == "run", cmd
    cmd = [cmd[0], "-B", os.path.join(CODE, "pf10_run.py")] + list(cmd[3:])
    return cmd, env


def finished(d):
    return all(os.path.isfile(os.path.join(d, f)) for f in ("summary.json", "bn_pf.json"))


def tasks(out, plan, controls):
    import cs
    root = P(out)["runs"]
    T = []
    for r in plan["runs"]:
        if bool(r["control"]) != bool(controls):
            continue
        d = PJ.run_dir(root, r["case"], r["N"])
        cmd, env = child(out, r["case"], r["N"], root)
        env = {k: v for k, v in env.items() if os.environ.get(k) != v}          # only the task's own settings (runs10)
        env["BN_KHK_FRESH_DIR"] = d
        T.append(cs.Task("pf10_%s_N%04d" % (r["case"], r["N"]), cmd, env, "solver", (), float(r["locked_passes"] or 1),
                         done=lambda d=d: finished(d)))
    return T


def smoke(a):
    PJ.need(a.out, "stage")
    import cs9
    import hl_job as J
    root = P(a.out)["smoke"]
    res, ok, peaks = dict(runs=[]), True, []
    for c, n, steps in SMOKE:
        d = PJ.run_dir(root, c, n) + "_smoke"
        if not finished(d):
            cmd, e = child(a.out, c, n, root, steps)
            e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.30", BN_KHK_FRESH_DIR=d)
            rc = subprocess.call(cmd, env=e, cwd=SI)
        else:
            rc = 0
        pf = rjson(os.path.join(d, "bn_pf.json"), {}) or {}
        rw = rjson(os.path.join(d, "row.json"), {}) or {}
        pieces = list(csv.DictReader(open(os.path.join(d, "pieces.csv"), newline=""))) if \
            os.path.isfile(os.path.join(d, "pieces.csv")) else []
        na, why = J.nof_accept(d, None)
        r = dict(case=c, N=n, steps=steps, rc=rc, nof_ok=na, nof=why, pf_ok=bool(pf.get("ok") and pf.get("audit_ok")),
                 pf_why=pf.get("audit_why"), x64=rw.get("x64"), n_pieces=len(pieces),
                 piece_floors=sorted(set(x.get("floor") for x in pieces)),
                 peak_bytes=(rw.get("peak_memory") or {}).get("peak_bytes_in_use"),
                 records=os.path.isfile(os.path.join(d, "hl_records", "runs.csv")))
        r["ok"] = bool(na and r["pf_ok"] and r["records"] and r["x64"] is True and
                       all(float(f) == PF.PIECE_FLOOR_PF for f in r["piece_floors"] if f))
        ok = ok and r["ok"]
        peaks.append(int(r["peak_bytes"] or 0))
        res["runs"].append(r)
    res["peak_bytes"] = max(peaks) if peaks else None
    if ok and res["peak_bytes"]:
        os.environ["HL_NPROC_MAX"] = str(NPROC_MAX)
        card = cs9.card_mib()
        mf, nproc = J.caps(res["peak_bytes"], card)
        nproc = min(nproc, NPROC_MAX)
        pk, need_, lim = cs9.packing_ok(nproc, mf, card)
        res.update(card_mib=card, mf=mf, nproc=nproc, packing=dict(ok=pk, need_mib=need_, limit_mib=lim))
        ok = ok and pk
    else:
        ok = False
    res["ok"] = bool(ok)
    wjson(os.path.join(a.out, "done", "smoke.json"), res)
    say("smoke10 %s: %s; peak %s -> %s x %s" % ("OK" if ok else "STOP", [(r["case"], r["ok"], r["n_pieces"],
                                                                          r["piece_floors"]) for r in res["runs"]],
                                                res["peak_bytes"], res.get("nproc"), res.get("mf")))
    if ok:
        PJ.done_phase(a.out, "smoke", dict(ok=True, mf=res["mf"], nproc=res["nproc"]))
    return 0 if ok else 3


def pool_phase(a, controls):
    PJ.need(a.out, "stage", "smoke", *(() if controls else ("ctlcheck",)))
    sm = rjson(os.path.join(a.out, "done", "smoke.json"), {}) or {}
    os.environ["CS_MF_SOLVER"] = "%.3f" % float(sm["mf"])
    plan = rjson(P(a.out)["plan"])
    T = tasks(a.out, plan, controls)
    rc = KJ.pool(a.out, T, "%s: %s, %d runs" % (LABEL, "identity controls" if controls else "variant runs", len(T)),
                 int(sm["nproc"]))
    name = "controls" if controls else "ladders"
    nfin = sum(1 for t in T if t.done_fn())
    PJ.done_phase(a.out, name, dict(ok=True, rc=rc, n=len(T), n_finished=nfin))
    say("%s: pool rc %s, %d of %d runs finished" % (name, rc, nfin, len(T)))
    return 0


def ctlcheck(a):
    PJ.need(a.out, "stage", "smoke", "controls")
    hl = os.path.join(a.out, "price_ctl")
    rc = PP.main(["--run", a.out, "--hl", hl, "--plan", P(a.out)["plan"], "--only", "controls"])
    plan = rjson(P(a.out)["plan"])
    locked = PJ.read_locked(P(a.out)["locked_csv"])
    pf_rows = PJ.read_locked(os.path.join(hl, "pf_priced", "runs_by_rung.csv")) if rc == 0 else {}
    ok, rows = PJ.compare_controls(plan, locked, pf_rows, P(a.out)["runs"], os.path.join(SW10, "runs10"))
    rec = dict(ok=bool(ok and rc == 0), price_rc=rc, n=len(rows), n_ok=sum(1 for r in rows if r["ok"]), rows=rows,
               rule="a control (locked sweep10 run with 0 fallback steps) takes no piece, so the variant must reproduce it "
                    "EXACTLY: priced row (%s, vs price10_ld13c / kbar) and bit for bit (hl_job.identity_compare vs "
                    "sweep10/runs10).  A mismatch = STOP (no variant ladder run)" % ", ".join(PJ.ID_COLS))
    wjson(os.path.join(P(a.out)["checks"], "identity_controls.json"), rec)
    say("identity controls %s: %d of %d identical" % ("OK" if rec["ok"] else "FAILED -> STOP", rec["n_ok"], rec["n"]))
    PJ.done_phase(a.out, "ctlcheck", dict(ok=rec["ok"], n=rec["n"], n_ok=rec["n_ok"]))
    return 0 if rec["ok"] else 5


def price(a):
    PJ.need(a.out, "stage", "ctlcheck", "ladders")
    rc = PP.main(["--run", a.out, "--hl", os.path.join(a.out, "price_hl"), "--plan", P(a.out)["plan"], "--only", "all"])
    PJ.done_phase(a.out, "price", dict(ok=(rc == 0), rc=rc))
    return rc


def audit_runs(out, plan):
    rows = []
    for r in plan["runs"]:
        d = PJ.run_dir(P(out)["runs"], r["case"], r["N"])
        if not os.path.isdir(d):
            rows.append(dict(case=r["case"], N=r["N"], ok=False, why=["not run"]))
            continue
        rw = rjson(os.path.join(d, "row.json"), {}) or {}
        ok, why = PF.audit_record(rjson(os.path.join(d, "bn_lock.json"), {}), rjson(os.path.join(d, "bn_pf.json"), {}), rw)
        if rw.get("x64") is not True:
            ok, why = False, why + ["row.json x64 %r" % rw.get("x64")]
        rows.append(dict(case=r["case"], N=r["N"], ok=ok, why=why))
    return dict(n=len(rows), n_ok=sum(1 for x in rows if x["ok"]), bad=[x for x in rows if not x["ok"]],
                ok=all(x["ok"] for x in rows), rule="bn_lock.json (live settings) vs LOCK_WANT + FLAGS_LOCK6, bn_pf.json "
                "build assertion ok, row.json floor knobs piece_floor 1e-7 / start_tol / newton_tol 3e-10, x64")


def write_delivery(dst, runs, env, rat, ck, prov):
    import kc_tables as KT
    import pf_tables as PT
    KT.wcsv(os.path.join(dst, "runs_variant_vs_locked.csv"), runs, PT.RUN_COLS)
    KT.wcsv(os.path.join(dst, "herm_envelope_locked_vs_variant.csv"), env, PT.ENV_COLS)
    KT.wcsv(os.path.join(dst, "ratios_locked_vs_variant.csv"), rat, PT.RAT_COLS)
    wjson(os.path.join(dst, "checks.json"), ck)
    wjson(os.path.join(dst, "provenance.json"), prov)
    with open(os.path.join(dst, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(PT.readme(runs, env, rat, ck, prov))


def analyse(locked_csv, variant_csv, cmp_csv, plan, dst, checks_dir=None, run=None, date=None):
    import pf_tables as PT
    runs, env, rat, ck = PT.build(locked_csv, variant_csv, cmp_csv, plan, cases_info(), LABEL)
    for name, f in (("identity_controls", "identity_controls.json"), ("variant_audit", "variant_audit.json"),
                    ("inputs_untouched", "inputs_untouched.json")):
        j = rjson(os.path.join(checks_dir, f), None) if checks_dir else None
        ck[name] = dict(ok=None if j is None else bool(j.get("ok")), rule=(j or {}).get("rule", ""), n=(j or {}).get("n"),
                        n_ok=(j or {}).get("n_ok"))
    ck["ok"] = all(v.get("ok") is not False for v in ck.values() if isinstance(v, dict))
    prov = dict(date=date or time.strftime("%Y%m%d", time.gmtime()), label=LABEL, piece_floor=PF.PIECE_FLOOR_PF, run=run,
                job=os.environ.get("SLURM_JOB_ID"), tree=os.environ.get("PF_TREE"),
                title="# Conduction sweep (TGV κ₀ 0.2 to 0.8, KH κ₀ 0.0336): HERM, exit rule on, piece floor 1e-7 instead "
                      "of 3e-10 (%s)" % (date or time.strftime("%Y%m%d", time.gmtime())),
                cases_line="- Same cases as the locked sweep: TGV κ₀ 0.2, 0.252, 0.317, 0.4, 0.8 and KH κ₀ 0.0336; same "
                           "references, windows, norms and per-case cost tables. Competitor costs: the comparator run on "
                           "this sweep (its cost_at_targets.csv), unchanged.",
                inputs={k: (p_, sha(p_)) for k, p_ in (("locked", locked_csv), ("variant", variant_csv), ("cmp", cmp_csv))},
                plan_rule=(plan or {}).get("rule"), envelope_rule="cmp20_price.cost_at (kc_tables.cat_rows' rule)")
    write_delivery(dst, runs, env, rat, ck, prov)
    say("deliver: %d rerun rows, %d envelope cells -> %s; checks %s" % (len(runs), len(env), dst, "OK" if ck["ok"] else
                                                                        [k for k, v in ck.items() if isinstance(v, dict)
                                                                         and v.get("ok") is False]))
    return 0 if ck["ok"] else 6


def deliver(a):
    PJ.need(a.out, "stage", "ctlcheck", "price")
    plan = rjson(P(a.out)["plan"])
    au = audit_runs(a.out, plan)
    wjson(os.path.join(P(a.out)["checks"], "variant_audit.json"), au)
    st = rjson(os.path.join(P(a.out)["checks"], "inputs_listing_stage.json"), {}) or {}
    now = listing()
    diff = {k: sorted(x for x in set(st.get(k, {})) | set(now[k]) if st.get(k, {}).get(x) != now[k].get(x))[:50]
            for k in now}
    wjson(os.path.join(P(a.out)["checks"], "inputs_untouched.json"), dict(ok=not any(diff.values()), changed=diff,
                                                                          rule="size + mtime of cs16 run_1 / sweep10 inputs"))
    date = time.strftime("%Y%m%d", time.gmtime())
    rc = analyse(P(a.out)["locked_csv"], os.path.join(a.out, "price_hl", "pf_priced", "runs_by_rung.csv"),
                 P(a.out)["cmp_cat"], plan, os.path.join(a.out, "deliver", "tgv_sweep_pf1e-7_%s" % date),
                 P(a.out)["checks"], a.out, date)
    PJ.done_phase(a.out, "deliver", dict(ok=(rc == 0), rc=rc, audit_ok=au["ok"]))
    return rc


def dry(a):
    import cs9
    import hl_job as J
    os.makedirs(a.out, exist_ok=True)
    lc = os.path.join(a.out, "locked_runs_by_rung.csv")
    PP.write_rbr(PP.ld13_to_rbr(a.ld13, a.kbar), lc)
    plan = make_plan(lc)
    for c, v in plan["cases"].items():
        rs = [r for r in plan["runs"] if r["case"] == c]
        say("  %s: %d runs (N 6 .. %d variant, controls %s)" % (c, len(rs), v["n_max_fallback"],
                                                                 [r["N"] for r in rs if r["control"]]))
    os.environ["HL_NPROC_MAX"] = str(NPROC_MAX)
    card = float(os.environ.get("CS_CARD_MIB", "46068"))
    mf, nproc = J.caps(1512869376, card)
    pk, need_, lim = cs9.packing_ok(nproc, mf, card)
    say("runs %d (controls %d); estimate %s" % (plan["n_runs"], plan["n_controls"], json.dumps(
        {k: (round(v, 2) if isinstance(v, float) else v) for k, v in plan["estimate"].items() if k != "rule"})))
    say("packing at the six-KH smoke peak (the sweep's own peak is measured by smoke10): %d x %.3f -> %.0f of %.0f: %s" % (
        nproc, mf, need_, lim, "OK" if pk else "REFUSED"))
    wjson(os.path.join(a.out, "dry_plan10.json"), dict(plan=plan, packing=dict(mf=mf, nproc=nproc, ok=pk)))
    return 0 if pk else 2


PHASES = dict(stage=stage, smoke=smoke, controls=lambda a: pool_phase(a, True), ctlcheck=ctlcheck,
              ladders=lambda a: pool_phase(a, False), price=price, deliver=deliver, dry=dry)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=tuple(PHASES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ld13", default=None, help="dry: sweep10's price10_ld13c/runs10_ld13.csv (a fetched copy)")
    ap.add_argument("--kbar", default=None, help="dry: sweep10's price10_fallback_kbar/runs10_fallback_kbar.csv")
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, "done"), exist_ok=True)
    return PHASES[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
