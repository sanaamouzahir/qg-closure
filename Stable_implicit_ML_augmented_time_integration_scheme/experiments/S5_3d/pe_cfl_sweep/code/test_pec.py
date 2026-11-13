"""test_pec.py -- laptop / ORCD-CPU tests of the CFL x Peclet sweep wrappers against the REAL modules (cgp -> g1s -> ltj ->
sfc -> foc -> lowq -> hfa, ljc, ltj_sched, rhem3 presets, hfa_report); no jax, no simulation."""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pec as P  # noqa: E402
import pec_shim as SH  # noqa: E402
import pec_report as PR  # noqa: E402

R = []


def ok(name, cond):
    R.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def ns(d, phase="pilot", cases="TGV", budget=0.90):
    return argparse.Namespace(phase=phase, cases=cases, py="PY", out=d + "/out", work=d + "/work", code_root=d + "/tree",
                              case_root=d + "/cases", price_root=d + "/prices", stock_work=None, write=d + "/cfg.json",
                              budget=budget, margin_mib=2048, max_procs=12, labels=None, old_prices=False)


class FakeProbe:
    def __init__(self, np):
        self.np = np

    def __call__(self, u):
        a = self.np.asarray(u, dtype=float)
        fin = 1.0 if self.np.all(self.np.isfinite(a)) else 0.0
        return self.np.array([fin, fin, a.min(), a.min(), 0.0, 0.0])

    def pec_extra(self, u):
        a = self.np.asarray(u, dtype=float)
        return self.np.array([90.0, 2.5, a.mean(), 0.0, 0.0, 0.0, a.mean(), 1.0, 2.0])


def rec_fake(np):
    dx = [1.0 / 64] * 3
    rate, km = 90.0, 2.0
    h = 3e-5
    W = P.round_half_up(0.816 / h)
    table = P.rung_rows(W * h, h, rate, km, dx)
    return dict(label="PT5_64", case_family="TGV", row=5, kappa0=1.242, dx=dx, cfl_table=table, rungs=[r["N"] for r in table],
                window=W, h_rk3=h, T_window=W * h, pi_start=P.pi_of(rate, km, dx), acfl_per_dt=rate,
                kappa_max_cv_start=km, peclet_start=P.peclets("TGV", km, dx),
                kappa_calibration=dict(anchor=True, pi_target=0.0076, accepted="anchor"), complete=True)


def main():
    import numpy as np
    import ljc
    L = P.L
    # ---- patches + real arm
    ok("ljc labels extended (%d sweep labels)" % len(P.LABELS),
       all(x in ljc.LABELS for x in P.LABELS) and "TGC_64" in ljc.LABELS and len(P.LABELS) == 10)
    ok("ljc.setup dispatches to the sweep (old labels to the original)", ljc.setup is P.setup_x
       and P._ORIG["ljc_setup"].__module__ == "ljc")
    ok("ltj.JOBS['pec'] new, plain only, no identity", L.JOBS["pec"]["new"] is True and L.JOBS["pec"]["arms"] == ("plain",)
       and L.JOBS["pec"]["ident"] == {})
    ok("ltj.Monitor = PecMonitor; make_probe wrapped", getattr(L.Monitor, "_pec", False) and getattr(L.make_probe, "_pec", False))
    ok("ltj.Monitor.dump keeps g1s's fix", getattr(L.Monitor.dump, "_g1s", None) is True)
    try:
        P.CG.check_arm(P.ARM)
        ok("check_arm g10p_plain against the real rhem3 preset g10p", True)
    except Exception as ex:                              # noqa: BLE001
        ok("check_arm g10p_plain (%s)" % ex, False)
    ok("sfc.grid_of patched: reference stills at W/2 and T only (%s)" % P.S.grid_of(29130),
       P.S.grid_of(29130) == [14565, 29130] and P.S.grid_of(3) == [1, 3])
    # ---- parents: the real setup files, only kappa changes
    for lab in ("PT3_64", "PK3_64"):
        try:
            parent, num, src = ljc.load_src(lab)
            c2 = ljc.tgc_case(parent, 0.0123)
            diff = [k for k in parent if json.dumps(parent[k], sort_keys=True) != json.dumps(c2[k], sort_keys=True)]

            class _S:
                case = c2

            class _C:
                S = _S
            ok("%s parent %s found; ONLY material_properties change (%s); kappa parsed back %r" % (
                lab, os.path.basename(src["case"]), diff, P._kappa_of(_C)),
               diff == ["material_properties"] and P._kappa_of(_C) == 0.0123)
        except Exception as ex:                          # noqa: BLE001
            ok("%s parent setup (%s: %s)" % (lab, type(ex).__name__, ex), False)
    # ---- pure rules
    dx = [1.0 / 64] * 3
    rate, km, dt = 90.0, 3.0, 1e-3
    rcv, rcp = ljc.heat_number(dt, km, dx)
    ok("Pi = acoustic CFL / heat r_cp (%.6g)" % P.pi_of(rate, km, dx), abs(P.pi_of(rate, km, dx) - rate * dt / rcp) < 1e-12)
    a1, k1 = P.calibrate_step(0.25, 0.044, 0.042)
    a2, k2 = P.calibrate_step(0.25, 0.060, 0.042)
    ok("calibration: within 10 %% accepted (%s), else k1 = trial Pi/target (%r)" % (a1, k2),
       a1 and not a2 and abs(k2 - 0.25 * 0.060 / 0.042) < 1e-3 * k2)
    rec = rec_fake(np)
    t = rec["cfl_table"]
    ok("rungs: one per CFL, N descending, N >= 3, start CFL within 1 %% of target",
       [r["N"] for r in t] == sorted([r["N"] for r in t], reverse=True) and len(t) == len(P.CFLS)
       and all(r["N"] >= 3 and abs(r["acoustic_cfl_start"] / r["cfl_target"] - 1) < 0.01 for r in t))
    ok("ns_for pilot CFLs", P.ns_for(rec, (0.1, 0.4, 1.2)) == sorted(
        [r["N"] for r in t if r["cfl_target"] in (0.1, 0.4, 1.2)], reverse=True))
    try:
        P.ns_for(rec, (0.3,))
        ok("ns_for refuses a CFL not in the record", False)
    except P.Refused:
        ok("ns_for refuses a CFL not in the record", True)
    ljc._CFG["PT5_64"] = dict(rec=rec)
    av = P.resolve_rungs(["arms", "--case", "PT5_64", "--rungs", "cfl:0.4", "--window-h", "auto"])
    ok("resolve_rungs cfl:0.4 -> N %s" % av[4], av[4] == str(P.ns_for(rec, (0.4,))[0]))
    ljc._CFG.pop("PT5_64")
    ok("labels: pilot TGV = PT1/PT3/PT5", P.labels_of("pilot", ["TGV"]) == ["PT1_64", "PT3_64", "PT5_64"])
    ok("anchors: TGV rows 1, 5 (0.05, 1.242), KH row 1 (3e-3)",
       [r[2] for r in P.ROWS["TGV"] if r[3]] == [0.05, 1.242] and [r[2] for r in P.ROWS["KH"] if r[3]] == [3e-3])
    ok("all trial kappa0 inside their case bands", all(P.CASEDEF[c]["k_lo"] <= r[2] <= P.CASEDEF[c]["k_hi"]
                                                         for c in P.ROWS for r in P.ROWS[c]))
    # ---- task graph + the real scheduler preflight
    d = tempfile.mkdtemp(prefix="pec_t_")
    cfg = P.task_config(ns(d))
    T = {x["id"]: x for x in cfg["tasks"]}
    ok("pilot TGV: 3 labels x (setup, ref, 3 arms) = 15 tasks, no price task by default (%d)" % len(T),
       len(T) == 15 and not any(x.startswith("prices:") for x in T))
    ids = [x["id"] for x in cfg["tasks"]]
    ok("order: setups, then refs longest first (PT5, PT3, PT1), then arms smallest CFL first (%s)" % ids[:7],
       ids[:6] == ["setup:PT5_64", "setup:PT3_64", "setup:PT1_64", "ref:PT5_64", "ref:PT3_64", "ref:PT1_64"]
       and ids[6] == "arms:PT5_64:cfl0.1" and ids[-1] == "arms:PT1_64:cfl1.2")
    a2 = ns(d)
    a2.old_prices = True
    a2.labels = "PK5_64,PT1_64"
    c2 = P.task_config(a2)
    ok("--old-prices adds the exclusive price tasks; --labels overrides the set",
       sorted(c2["labels"]) == ["PK5_64", "PT1_64"] and sum(1 for x in c2["tasks"] if x["type"] == "prices") == 2
       and all(x["exclusive"] for x in c2["tasks"] if x["type"] == "prices"))
    ok("deps: ref after setup, arms after ref; ref gate; arms flagged",
       all(T["ref:%s" % c]["deps"] == ["setup:%s" % c] and T["ref:%s" % c].get("gate")
           and all(T["arms:%s:cfl%s" % (c, f)]["deps"] == ["ref:%s" % c] and T["arms:%s:cfl%s" % (c, f)].get("arms")
                   for f in (0.1, 0.4, 1.2)) for c in ("PT1_64", "PT3_64", "PT5_64")))
    ok("every command runs through pec_shim with cap = 1.25 x declared",
       all(cm[2].endswith("pec_shim.py") and cm[3] == "--cap-mib" and int(cm[4]) == round(1.25 * P.DECLARED_MIB[x["type"]])
           and cm[5] == "--" and cm[6].endswith("pec.py") for x in cfg["tasks"] for cm in x["cmds"]))
    ok("task env: LTJ_JOB pec + the case root; no memory fraction anywhere in the config",
       all(x["env"]["LTJ_JOB"] == "pec" and x["env"]["LTJ_CASE_ROOT"] == d + "/cases" for x in cfg["tasks"])
       and "MEM_FRACTION" not in json.dumps(cfg))
    ok("arms commands: g10p_plain, --rungs cfl:<c>, --window-h auto",
       all(("--arm" in cm and cm[cm.index("--arm") + 1] == "g10p_plain" and cm[cm.index("--rungs") + 1].startswith("cfl:"))
           for x in cfg["tasks"] if x["type"] == "arms_plain" for cm in x["cmds"]))
    import ltj_sched as LS
    env = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    bad = LS.check_config(cfg, 46068, env=env)
    ok("ltj_sched preflight accepts the pilot config on an L40S (%s)" % bad, bad == [])
    ok("ltj_sched preflight refuses a job-level memory fraction",
       LS.check_config(cfg, 46068, env=dict(env, XLA_PYTHON_CLIENT_MEM_FRACTION="0.2")) != [])
    try:
        P.config(ns(d, budget=0.95))
        ok("config refuses budget 0.95 (10 % headroom)", False)
    except P.Refused:
        ok("config refuses budget 0.95 (10 % headroom)", True)
    rc = P.config(ns(d, phase="fill", cases="TGV,KH"))
    cf = json.load(open(d + "/cfg.json"))
    ok("fill TGV+KH config written: 10 labels x (2 + 6 arms) = 80 tasks (%d)" % len(cf["tasks"]),
       rc == 0 and len(cf["tasks"]) == 80)
    a3 = ns(d, phase="all", cases="TGV,KH")
    a3.labels = "A"
    c3 = P.task_config(a3)
    ar = [x["id"] for x in c3["tasks"] if x["type"] == "arms_plain"]
    ok("phase all, GPU set A: 5 labels, 30 cells, the pilot cells first (%s ...)" % ar[:2],
       sorted(c3["labels"]) == sorted(P.GPU_SETS["A"]) and len(ar) == 30
       and all(P.row_of(t.split(":")[1])[1]["row"] in (1, 3, 5) and float(t.split("cfl")[1]) in (0.1, 0.4, 1.2)
               for t in ar[:3 * sum(1 for x in P.GPU_SETS["A"] if P.row_of(x)[1]["row"] in (1, 3, 5))]))
    ok("GPU sets A + B = all 10 labels, balanced by reference work within 5 %",
       sorted(P.GPU_SETS["A"] + P.GPU_SETS["B"]) == sorted(P.LABELS)
       and abs(sum(map(P.ref_work, P.GPU_SETS["A"])) / sum(map(P.ref_work, P.GPU_SETS["B"])) - 1) < 0.05)
    for ph, cs in (("fill", "TGV,KH"), ("fill", "TGV"), ("fill", "KH"), ("pilot", "TGV,KH"), ("all", "TGV,KH")):
        b2 = LS.check_config(P.task_config(ns(d, phase=ph, cases=cs)), 46068, env=env)
        ok("ltj_sched preflight accepts %s %s at max_procs 12 (%s)" % (ph, cs, b2), b2 == [])
    t2 = P.rung_rows(1.0, 0.1, 10.0, 1.0, dx, cfls=(1.0, 1.2, 4.0))
    ok("shared rung: CFL 4.0 -> N 3 = CFL 1.2's? rows kept for every CFL, duplicates point at the first",
       len(t2) == 3 and P.unique_ns(t2) == sorted({r["N"] for r in t2}, reverse=True)
       and all((r["same_rung_as_cfl"] is None) == (r["cfl_target"] == min(x["cfl_target"] for x in t2 if x["N"] == r["N"]))
               for r in t2))
    t3 = P.rung_rows(1.0, 0.1, 3.0, 1.0, dx, cfls=(0.9, 1.0))
    rec3 = dict(label="X", cfl_table=t3)
    ljc._CFG["PT2_64"] = dict(rec=rec3)
    ok("duplicate CFL task resolves to rc-0 skip (N %s / %s)" % (t3[0]["N"], t3[1]["N"]),
       t3[0]["N"] == t3[1]["N"] and P.duplicate_of(["arms", "--case", "PT2_64", "--rungs", "cfl:1.0"]) == 0.9
       and P.duplicate_of(["arms", "--case", "PT2_64", "--rungs", "cfl:0.9"]) is None)
    ljc._CFG.pop("PT2_64")
    # ---- shim
    ok("shim fraction cap / card, clipped", SH.fraction(12800, 46068) == 12800 / 46068 and SH.fraction(1e9, 46068) == 0.9
       and SH.fraction(10, None) is None)
    probe = os.path.join(d, "probe.py")
    with open(probe, "w") as fh:
        fh.write("import os, sys\nprint(os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION'), "
                 "os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'), sys.argv[1:])\n")
    e2 = dict(os.environ, PEC_CARD_MIB="46068")
    e2.pop("JAX_PLATFORMS", None)
    e2.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    out = subprocess.run([sys.executable, "-B", os.path.join(HERE, "pec_shim.py"), "--cap-mib", "12800", "--", probe, "a",
                          "b"], capture_output=True, text=True, env=e2)
    last = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
    ok("shim child: fraction %.4f, PREALLOCATE false, argv passed (%s)" % (12800 / 46068, last),
       out.returncode == 0 and last.startswith("%.4f false ['a', 'b']" % (12800 / 46068)))
    ok("parent environment untouched by the shim", "XLA_PYTHON_CLIENT_MEM_FRACTION" not in os.environ)
    # ---- monitor subclass (the real ltj.Monitor base)
    M = L.Monitor(FakeProbe(np), np, "t", dump_dir=None)
    for i in range(4):
        M.observe(0.1 * i, np.ones(5) * (1 + i))
    M.observe(0.5, np.ones(5), extra=(1e-3,))
    Rr = M.rows
    ok("monitor rows: 17 columns (probe 6 + dt + rate + kappa_max_cv + 5 field means + T min/max), dt nan for arms, kept for ref",
       Rr.shape == (5, 17) and math.isnan(Rr[0, 7]) and Rr[4, 7] == 1e-3 and Rr[0, 8] == 90.0 and Rr[0, 9] == 2.5)
    sp = os.path.join(d, "mon", "s.npz")
    sv = M.save(sp)
    z = np.load(sp)
    ok("monitor save: columns named (%s)" % list(z["columns"]), list(z["columns"]) == list(L.PROBE_COLS) + list(P.EXTRA_COLS)
       and sv["rows"] == 5)
    sm = M.summary()
    ok("monitor summary carries the base keys + rate / kappa extrema", sm["n_observed"] == 5 and sm["acoustic_rate_max"] == 90.0
       and "rho_min" in sm)
    try:
        M.observe(0.6, np.array([1.0, np.nan]))
        ok("finiteness guard still fires", False)
    except L.GuardAbort:
        ok("finiteness guard still fires", True)
    # ---- report on a synthetic sweep
    cr = os.path.join(d, "cases")
    rec = rec_fake(np)
    os.makedirs(os.path.join(cr, "PT5_64"), exist_ok=True)
    json.dump(rec, open(os.path.join(cr, "PT5_64", "setup.json"), "w"))
    M2 = L.Monitor(FakeProbe(np), np, "t2", dump_dir=None)
    for i in range(6):
        M2.observe(i * 0.01, np.ones(5))
    sp2 = os.path.join(d, "pool", "mon", "PT5.npz")
    M2.save(sp2)
    N = rec["rungs"][2]
    steps = []
    for i in range(6):
        steps.append(dict(i=i, t=i * 0.01, kind="full", fell_back=(i == 3), dt=0.01,
                          attempts=[dict(attempt=0, passes=[dict(k=0, d=1.0), dict(k=1, d=0.3, q_phi_uncapped=0.3),
                                                            dict(k=2, d=0.1, q_phi_uncapped=0.5 if i != 3 else 1.2)])],
                          pieces=([dict(npass=3, ok=True, gate=[[1, 0.2], [2, 0.4]], depth=1, h=0.005, t0=0.0, d=[1.0, 0.2, 0.08], D=[1.0, 0.2, 0.08], rates=[0.2, 0.4])]
                                  if i == 3 else [])))
    row = dict(case="PT5_64", N=N, arm_id="g10p_plain__T%d" % rec["window"], arm="g10p_plain", dt=0.01, status="ok",
               completed=True, steps_detail=steps, counters=dict(n_reject_rate_gt1=1, n_reject_cap=0),
               lean_monitor=dict(series=dict(path=sp2)), err_T_rel_l2=1e-8, err_T_scheme_norm=2e-8)
    rp = os.path.join(d, "out", "json", "camp", "runs", row["arm_id"], "PT5_64_N%04d.json" % N)
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    json.dump(row, open(rp, "w"))
    rc = PR.main(["--out", d + "/out", "--case-root", cr, "--price-root", d + "/prices"])
    import csv
    cells = list(csv.DictReader(open(os.path.join(d, "out", "tables", "cells_all_columns.csv"))))
    c = cells[0] if cells else {}
    ok("report rc 0, one cell (%d)" % len(cells), rc == 0 and len(cells) == 1)
    ok("q per pass kind: pass1 med 0.3, pass>=2 med 0.5, pieces med 0.3 (%s %s %s)" % (
        c.get("q_pass1_median"), c.get("q_pass_ge2_median"), c.get("q_pieces_median")),
       float(c["q_pass1_median"]) == 0.3 and float(c["q_pass_ge2_median"]) == 0.5 and abs(float(c["q_pieces_median"]) - 0.3) < 1e-12)
    ok("q_map = median over attempts of the median pass q (0.4)", abs(float(c["q_map"]) - 0.4) < 1e-12)
    ok("verdicts: strict 'net needed' (1 rejection), rate companion 'net needed' (1/6 > 0.5 %%) (%s / %s)" % (
        c.get("verdict_strict"), c.get("verdict_rate")), c["verdict_strict"] == "net needed" and c["verdict_rate"] == "net needed")
    ok("cfl target of the cell = the record's (%s)" % c.get("cfl_target"), float(c["cfl_target"]) == 0.2)
    ser = list(csv.DictReader(open(os.path.join(d, "out", "tables", "series", "PT5_64_N%04d.csv" % N))))
    ok("series: Pi per state = record Pi (%s), CFL = rate x dt" % (ser[1].get("Pi") if ser else None),
       ser and abs(float(ser[1]["Pi"]) - P.pi_of(90.0, 2.5, rec["dx"])) < 1e-9 and abs(float(ser[1]["acoustic_cfl"]) - 0.9) < 1e-9)
    ok("per-case md tables written", os.path.isfile(os.path.join(d, "out", "tables", "cells_TGV.md"))
       and "q_map" in open(os.path.join(d, "out", "tables", "cells_TGV.md")).read())
    ok("raw tables: attempts / passes_all / pieces / solves / stepsdetail written for the cell",
       all(os.path.isfile(os.path.join(d, "out", "tables", sub, "PT5_64_N%04d.csv" % N))
           for sub in ("attempts", "passes_all", "pieces", "solves", "stepsdetail", "stepslog", "rowseries"))
       and int(c.get("n_attempt_rows") or 0) == 6 and int(c.get("n_piece_rows") or 0) == 1)
    pa = list(csv.DictReader(open(os.path.join(d, "out", "tables", "passes_all", "PT5_64_N%04d.csv" % N))))
    ok("passes_all: 18 attempt passes + 3 piece passes, every pass key kept (q_phi_uncapped column)",
       len(pa) == 18 + 3 and "q_phi_uncapped" in pa[0])
    ok("field-mean drift columns from the monitor series", "series_mean_rho_drift_max" in c)
    real = os.environ.get("PEC_TEST_REAL_ROW")
    if real and os.path.isfile(real):
        rr = json.load(open(real))
        st_ = PR.raw_tables(rr, os.path.join(d, "realrow"), "real")
        ok("raw tables on a REAL stored hfa row (%s): %s" % (os.path.basename(real), {k: st_[k] for k in (
            "n_attempt_rows", "n_pass_rows", "n_piece_rows", "n_solve_rows", "n_steplog_rows")}),
           st_["n_pass_rows"] > 0 and st_["n_solve_rows"] > 0 and st_["n_steplog_rows"] > 0)
    # ---- 13 Nov: stall watchdog, pool-free roots, excludes
    wd = os.path.join(d, "wd.py")
    with open(wd, "w") as fh:
        fh.write("import sys, time\nsys.path.insert(0, %r)\nimport pec as P\nP.start_watchdog('test')\n"
                 "P.beat('one')\ntime.sleep(30)\nprint('NOT KILLED')\n" % HERE)
    e3 = dict(os.environ, PEC_STALL_S="2")
    t_ = __import__("time").time()
    o3 = subprocess.run([sys.executable, "-B", wd], capture_output=True, text=True, env=e3, timeout=120)
    ok("watchdog: no beat for PEC_STALL_S -> every thread's traceback + exit 75 (rc %s, %.0f s)" % (
        o3.returncode, __import__("time").time() - t_),
       o3.returncode == 75 and "pec watchdog" in o3.stderr and "Thread" in o3.stderr and "NOT KILLED" not in o3.stdout)
    ok("pool_paths: no imported module / parent setup under /orcd/pool on this machine", P.pool_paths() == [])
    bd2 = open(os.path.join(HERE, "pec_body.sh")).read()
    ok("body: refuses PEC_OUT / PEC_POOL / PEC_CASE_ROOT on /orcd/pool; timeouts on import check + report; keep copy "
       "sha-checked", "/orcd/pool*) echo \"== STOP" in bd2 and "timeout 900" in bd2 and "timeout 1800 $PY" in bd2
       and "sha256sum -c" in bd2)
    exc = "node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600"
    ok("11-node exclude on pec.slurm, pec_rcs.slurm, pec_dry.slurm",
       all(exc in open(os.path.join(os.path.dirname(HERE), f)).read() for f in ("pec.slurm", "pec_rcs.slurm",
                                                                                   "pec_dry.slurm")))
    sh = open(os.path.join(HERE, "pec_shim.py")).read()
    ok("shim: faulthandler on + periodic tracebacks", "faulthandler.enable" in sh and "dump_traceback_later" in sh)
    # ---- static checks of the job scripts
    sl = open(os.path.join(os.path.dirname(HERE), "pec.slurm")).read()
    bd = open(os.path.join(HERE, "pec_body.sh")).read()
    dr = open(os.path.join(os.path.dirname(HERE), "pec_dry.slurm")).read()
    ok("pec.slurm: mit_normal_gpu, l40s:1, 7-node exclude, requeue, USR1, no h_vmem / dependency",
       "-p mit_normal_gpu" in sl and "gpu:l40s:1" in sl and "--exclude=node3006,node4207,node4203,node4106,node1319,node3509,"
       "node3402,node3511,node4200,node4204,node1600" in sl and "--requeue" in sl and "USR1@900" in sl and "h_vmem" not in sl and "dependency" not in sl)
    ok("body: PREALLOCATE false, job-level fraction unset, import preflight before config, budget 0.90",
       "XLA_PYTHON_CLIENT_PREALLOCATE=false" in bd and "unset XLA_PYTHON_CLIENT_MEM_FRACTION" in bd
       and bd.index("pec.py importcheck") < bd.index("pec.py config --phase") and "PEC_BUDGET:-0.90" in bd)
    ok("dry: mit_quicktest, CPU only, 15 min", "-p mit_quicktest" in dr and "gres" not in dr and "00:15:00" in dr)
    ok("dry: the real setup must COMPLETE (want rc 0 only, a timeout fails), 16^3, k1 branch forced",
       '"E setup PK3_64 dry 16^3 to completion (CPU; timeout = FAIL)" $g "0"' in dr and "PEC_DRY_N=16" in dr
       and "PEC_DRY_FORCE_K1=1" in dr and '"0 124"' not in dr)
    os.environ.pop("PEC_DRY", None)
    os.environ["PEC_DRY_N"] = "16"
    try:
        P.dry_grid(False)
        ok("PEC_DRY_N refused outside a dry run", False)
    except P.Refused:
        ok("PEC_DRY_N refused outside a dry run", True)
    ok("PEC_DRY_N=16 accepted in a dry run", P.dry_grid(True) == 16)
    os.environ.pop("PEC_DRY_N")
    ok("production grid 64", P.dry_grid(False) == 64)
    # ---- the component-table wrapper (rcs.py imported LAST: it sets its own memory env at import)
    import pec_rcs as PRC
    env_keep = {k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION")}
    try:
        Rm = PRC.load_rcs()
        ok("rcs.py = the 65f87fd7 blob (byte copy, not edited)", PRC.git_blob_sha(Rm.__file__) == PRC.RCS_BLOB)
        ok("table rows: TGV 1, 3, 5 and KH 1, 3, 5", PRC.table_labels() == ["PT1_64", "PT3_64", "PT5_64", "PK1_64",
                                                                            "PK3_64", "PK5_64"])
        PRC.patch(Rm, "PT3_64", 184)
        ok("rcs patched: case, HERM only (N 184, arm g10p_plain), HERM solve families only, no RK step keys",
           Rm.CASE == "PT3_64" and Rm.CASE_OF[0] == "PT3_64" and list(Rm.SCHEMES) == ["hermes"]
           and Rm.SCHEMES["hermes"]["N"] == 184 and Rm.SCHEMES["hermes"]["arm"] == "g10p_plain"
           and [x[0] for x in Rm.TFAMILIES] == ["hermes_r", "hermes_c"] and list(Rm.TSCHEME) == ["hermes"]
           and Rm.rk_step_keys(None, None, None, None) == {})
        fam = {m: {p: dict(feq=dict(mean=v)) for p, v in (("a", 2.0), ("b", 0.5), ("c", 0.25))} for m in ("cold", "joint",
                                                                                                     "warm")}
        agg = dict(keys={"f": dict(feq=dict(mean=1.0)), "L_apply": dict(feq=dict(mean=0.3))},
                   fams={"hermes_r": dict(fam, setup=dict(feq=dict(mean=4.0))), "hermes_c": dict(fam, setup=dict(
                       feq=dict(mean=8.0)))})
        tb = Rm.feq_tables(agg)
        ok("feq_tables (real rcs code, patched): HERM table only, solve keys from the joint fits (%s)" % sorted(tb),
           list(tb) == ["hermes"] and tb["hermes"]["gmres_it_r"] == 0.5 and tb["hermes"]["warm_resid_c"] == 0.25)
        dd = tempfile.mkdtemp(prefix="pec_r_")
        for lab, pi in (("PT1_64", 0.2), ("PT5_64", 0.008)):
            Rm.wjson(os.path.join(Rm.rroot(dd), "table", "%s.json" % lab),
                     dict(complete=True, feq_tables=tb, pec=dict(pi_start=pi)))
        recs = {"PT1_64": dict(case_family="TGV", pi_start=0.2), "PT5_64": dict(case_family="TGV", pi_start=0.008),
                "PT3_64": dict(case_family="TGV", pi_start=0.05)}
        row = dict(case="PT3_64", ledger={"f": 10, "L_apply": 10, "gmres_it_r": 4, "warm_resid_r": 1},
                   ledger_start={"f": 2})
        rp = PRC.reprice(row, [dd], recs)
        want = 10 * 1.0 + 10 * 0.3 + 3 * 0.5 + 1 * 0.25
        ok("reprice: nearest table by Pi (%s), sum counts x f-eq with the warm residual at its own price (%s vs %s)" % (
            rp.get("component_table"), rp.get("feq_component"), want),
           rp["component_table"] == "PT1_64" and abs(rp["feq_component"] - want) < 1e-12
           and abs(rp["feq_component_ops"] - (want - 2.0)) < 1e-12)
        row["case"] = "PT5_64"
        rp2 = PRC.reprice(row, [dd], recs, cache={})
        ok("reprice: the row's own table when it exists", rp2["component_table"] == "PT5_64"
           and rp2["component_table_note"] == "own row")
        import shutil as _sh
        _sh.rmtree(dd, ignore_errors=True)
    finally:
        for k, v in env_keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    rs = open(os.path.join(os.path.dirname(HERE), "pec_rcs.slurm")).read()
    ok("pec_rcs.slurm: mit_normal_gpu l40s:1, 7-node exclude, requeue, import preflight, one table at a time",
       "gpu:l40s:1" in rs and "node3402" in rs and "--requeue" in rs and "importcheck" in rs and "pec_rcs.py table" in rs)
    import shutil
    shutil.rmtree(d, ignore_errors=True)                  # no test artefacts left behind
    n = sum(1 for _, v in R if v)
    print("== test_pec %d/%d" % (n, len(R)), flush=True)
    return 0 if n == len(R) else 1


if __name__ == "__main__":
    sys.exit(main())
