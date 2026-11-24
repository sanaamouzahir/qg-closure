"""test_g8_job.py -- laptop tests of the gate replay job's wiring on the REAL modules (hl_job / hl_job8 / hl_job10 /
hl_driver / eq_tables / v2_pacc / bn_classes imported as the job imports them; no solver run, no jax).
    python -B test_g8_job.py
 (a) the plan: 13 rungs x 4 arms = 52 runs on SELECT only; HERM runs carry no variant; every HERMES run a gate variant;
     the rungs are rungs of the dense HERM ladder; run folders distinct; the command line 'plan' and the refusal of a
     gate variant on the HERM arm (non-zero exit, REFUSED printed, nothing run)
 (b) with a decoy 'integrators' earlier on the path, g8_job binds integrators / rhem3 / hermlocked to THIS tree
 (c) g8_job.wrap_lock_patch on the toy (rhem5 net scheme): the gate variant inside, the lock (exit rule) outside;
     the run record (g8_gate.finish) is JSON
 (d) smoke_gate and cn_over_cp (pure rules); the child command and its run folder
 (e) the job script: mit_normal_gpu, one L40S, the 14-node exclude list, requeue, 4 h, no afterok, no pool path; every
     file of the code list exists; every local module the job imports is in the list
 (f) price() on a synthetic run tree with hl_job8.checks_of stubbed (test input only): report/g8_runs.csv has one row
     per planned run, HERM first for P_acc, P_acc = v2_pacc on the two run folders with c_n / c_p from the priced rows
 (h) regression, job 30226871: the smoke's control identity uses the step-limited rule (err_T_* absent in both rows
     counts as identical; any other difference still stops)
 (g) g8_tables on the DELIVERED 22 Nov files (skipped if they are not on this machine): the delivered HERMES rows
     relabelled as the control reproduce every delivered row and the delivered dense score (1.0787 / 1.0764); HERM
     rows relabelled as a gate variant give exactly 1 against HERM and 1 / 0.90889 against Anderson depth 1"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
sys.path.insert(0, os.path.join(SI, "integrators", "tests"))
import test_rhem3_phi_pretest as TP  # noqa: E402  (sets sys.path: SI first; the toy)
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import rhem5 as R5  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402

sys.path.insert(1, HERE)
import g8_job as GJ  # noqa: E402
import g8_gate as G  # noqa: E402

NF = [0]
DL = os.path.join(os.path.expanduser("~"), "Downloads")
EXCL = ("node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,"
        "node3505,node3512")
DENSE = (6, 8, 10, 14, 20, 23, 26, 29, 33, 46, 58, 65, 73, 92, 116, 130, 147, 184, 220, 260, 290, 310, 340, 368, 420,
         460, 520, 1040, 1470)                           # t1d/ladder_density.csv dense_rungs
ARM = dict(preset="g10p", substep_net="on", il_gate="on", il_gate_full_max=1e300, il_gate_piece_max=1e300,
           piece_floor_reads="d")


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def t_plan(tmp):
    P = GJ.plan()
    herm = [p for p in P if p[1] == "herm_lock6"]
    net = [p for p in P if p[1] == "hermes_lock6"]
    dirs = {GJ.run_dir(os.path.join(tmp, "hl"), "runs", p[1], p[2], p[3]) for p in P}
    check("(a) plan: %d runs = %d rungs x %d arms; HERM %d (no variant), HERMES %d (gate variants %s)" % (
        len(P), len(GJ.RUNGS), len(GJ.ARMS), len(herm), len(net), sorted({p[2] for p in net})),
        len(P) == 52 and len(GJ.RUNGS) == 13 and len(herm) == 13 and all(G.parse(p[2])[0] is None for p in herm)
        and len(net) == 39 and {p[2] for p in net} == {"gate:0.2", "gate:0.8", "gateoff:0.8"}
        and all(G.parse(p[2])[0] is not None for p in net) and GJ.CASE == "TGVk0p2_64" and len(dirs) == 52)
    check("(a) rungs are dense-ladder rungs and hold the asked ones (147 184 220 260 310 368 520)",
          all(n in DENSE for n in GJ.RUNGS) and all(n in GJ.RUNGS for n in (147, 184, 220, 260, 310, 368, 520)))
    sys.path.insert(1, os.path.join(S5, "eqerr_20261122"))
    import eq_common as EC
    check("(a) the case is SELECT (%s), in the sweep entry's case table" % EC.split_of(GJ.CASE),
          EC.split_of(GJ.CASE) == "SELECT" and GJ.CASE in GJ.J10.CASES10)
    r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "g8_job.py"), "plan"], capture_output=True, text=True,
                       timeout=300)
    check("(a) command line 'plan': %s" % r.stdout.strip().splitlines()[-1:],
          not r.returncode and r.stdout.strip().endswith("52 runs"))
    out = os.path.join(tmp, "refused")
    r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "g8_job.py"), "run", "--case", GJ.CASE, "--N", "184",
                        "--arm", "herm_lock6", "--variant", "gate:0.8", "--out-root", out], capture_output=True,
                       text=True, timeout=300)
    check("(a) a gate variant on the HERM arm is refused before anything runs (exit %s: %s)" % (
        r.returncode, r.stdout.strip()[-80:]), bool(r.returncode) and "[g8_job] REFUSED" in r.stdout
        and not os.path.exists(out))


def t_paths(tmp):
    td = os.path.join(tmp, "decoy")
    os.makedirs(os.path.join(td, "integrators", "scheme"))
    for f in ("integrators/__init__.py", "integrators/scheme/__init__.py"):
        open(os.path.join(td, f), "w").close()
    code = ("import sys; sys.path.insert(0, %r); sys.path.insert(0, %r); import g8_job, integrators;"
            "from integrators.scheme import hermlocked as HL; from integrators.scheme import rhem3 as R3;"
            "print(integrators.__file__); print(HL.__file__); print(R3.__file__)") % (td, HERE)
    r = subprocess.run([sys.executable, "-B", "-c", code], env=dict(os.environ, PYTHONPATH=td), capture_output=True,
                       text=True, timeout=300)
    out = r.stdout.strip().splitlines()
    check("(b) g8_job binds integrators to this tree over a decoy on the path: %d %s" % (len(out), r.stderr[-300:]),
          not r.returncode and len(out) == 3 and all(
              os.path.normcase(os.path.abspath(x)).startswith(os.path.normcase(os.path.abspath(SI))) for x in out))


def t_wrap():
    built = []
    hl0 = GJ.wrap_lock_patch("gateoff:0.8", built)
    try:
        K = types.SimpleNamespace(build_scheme_class=lambda orig, cls, R3m, prob, **o: R5.RHEM5(
            prob, **HL.scheme_options(HL.FLAGS_LOCK6, **o)))
        HL.patch_nof_core(K, HL.FLAGS_LOCK6, allow_net=True)

        class F(object):
            def __new__(cls, prob, **o):
                return K.build_scheme_class(None, None, R3, prob, **o)
        ns = types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)
        out = TP.march(ns, dict(ARM), 0.5, net=TP.StubNet(), corr=lambda d: -0.5 * d)
        sch = out[0]
        fin = G.finish(sch)
        check("(c) wrap_lock_patch: built %d, kind %s, lock installed %s, exit tests %d, net calls %d, steps latched %d, "
              "record json ok" % (len(built), sch.g8["kind"], getattr(sch, "hl_installed", False),
                                  sch.v3cnt.get("r4_exit_tests", 0), len(out[3]), sch.g8_cnt["steps_latched"]),
              len(built) == 1 and built[0] is sch and sch.g8["kind"] == "gateoff" and sch.g8["gate"] == 0.8
              and getattr(sch, "hl_installed", False) and getattr(sch, "r4_exit_installed", False)
              and sch.v3cnt.get("r4_exit_tests", 0) > 0 and fin["pass_gate_live"] == 0.2
              and fin["g8_cnt"]["calls_full"] + fin["g8_cnt"]["calls_piece"] == len(out[3]) and bool(json.dumps(fin)))
    finally:
        HL.patch_nof_core = hl0
    check("(c) hermlocked.patch_nof_core restored", HL.patch_nof_core is hl0)


def t_pure(tmp):
    ev = dict(gate_installed=True, exit_installed=True, has_net=True, pass_gate_live=0.2)
    r = dict(missing=[], C=12.5, peak_bytes=1500000000)
    check("(d) smoke_gate: a complete gate run passes; HERM needs no gate record",
          GJ.smoke_gate("gate:0.8", True, r, ev) and GJ.smoke_gate("herm", True, r, {}))
    bad = [GJ.smoke_gate("gate:0.8", False, r, ev), GJ.smoke_gate("gate:0.8", True, dict(r, missing=["nn"]), ev),
           GJ.smoke_gate("gate:0.8", True, dict(r, C=None), ev), GJ.smoke_gate("gate:0.8", True, dict(r, peak_bytes=0), ev),
           GJ.smoke_gate("gateoff:0.8", True, r, dict(ev, exit_installed=False)),
           GJ.smoke_gate("gateoff:0.8", True, r, dict(ev, gate_installed=False)),
           GJ.smoke_gate("gate:0.2", True, r, dict(ev, pass_gate_live=0.8)),
           GJ.smoke_gate("gate:0.2", True, r, dict(ev, has_net=False))]
    check("(d) smoke_gate: nof refused / unpriced key / no cost / no peak / no exit rule / not installed / gate not "
          "restored / no net each fail (%s)" % bad, not any(bad))
    h = dict(C=13796.6, passes_total=1096)
    x = GJ.cn_over_cp(dict(net_calls=900, C_net=264.5), h)
    check("(d) c_n / c_p = (C_net / calls) / (C_HERM / passes) = %.6f; no call -> 0; no HERM passes -> None" % x,
          abs(x - (264.5 / 900) / (13796.6 / 1096)) < 1e-15 and GJ.cn_over_cp(dict(net_calls=0, C_net=0.0), h) == 0.0
          and GJ.cn_over_cp(dict(net_calls=5, C_net=1.0), dict(C=1.0, passes_total=0)) is None
          and GJ.cn_over_cp(dict(net_calls=5), h) is None)
    hl = os.path.join(tmp, "hl")
    cmd, _env = GJ.child(hl, GJ.J8.CS16, "hermes_lock6", "gateoff:0.8", 260, "runs")
    d = GJ.run_dir(hl, "runs", "hermes_lock6", "gateoff:0.8", 260)
    check("(d) child: g8_job.py run ... --variant gateoff:0.8 --out-root <hl>/runs/gateoff_0p8; folder %s" % (
        os.path.relpath(d, hl).replace(os.sep, "/")),
        cmd[2].endswith("g8_job.py") and cmd[3] == "run" and cmd[cmd.index("--variant") + 1] == "gateoff:0.8"
        and cmd[cmd.index("--out-root") + 1] == os.path.join(hl, "runs", "gateoff_0p8")
        and os.path.relpath(d, hl).replace(os.sep, "/") == "runs/gateoff_0p8/hermes_lock6/TGVk0p2_64/N0260/IL2"
        and GJ.run_dir(hl, "smoke", "herm_lock6", "herm", 184, True).replace(os.sep, "/").endswith(
            "smoke/herm/herm_lock6/TGVk0p2_64/N0184/plain_smoke"))


REC_30226871 = {"err_T_rel_l2": {"identical": False}, "err_T_scheme_norm": {"identical": False},
                "errors": {"identical": True}, "ledger": {"identical": True}, "ledger_by_comp": {"identical": True},
                "ok": False, "passes.csv": {"identical": True}, "pieces.csv": {"identical": True},
                "steps.csv": {"identical": True}}      # done/smoke_g8.json control_identity of job 30226871


def t_identity(tmp):
    """regression for job 30226871 (smoke STOP: control identity False only on err_T_*, absent in step-limited rows)"""
    da, db = os.path.join(tmp, "ida"), os.path.join(tmp, "idb")
    for d in (da, db):
        os.makedirs(d)
    row = dict(errors=[1.0], ledger_by_comp=dict(f=3))   # a step-limited row: no err_T_* key
    seen = []
    ic0 = GJ.J.identity_compare

    def run(ra, rb, rec):
        json.dump(ra, open(os.path.join(da, "row.json"), "w"))
        json.dump(rb, open(os.path.join(db, "row.json"), "w"))
        GJ.J.identity_compare = lambda a, b: (seen.append((a, b)), dict(rec))[1]
        try:
            return GJ.control_identity(da, db)
        finally:
            GJ.J.identity_compare = ic0
    r = run(row, row, REC_30226871)
    check("(h) job 30226871's control record: identical once err_T_* is absent in both step-limited rows (%s)" % (
        r["err_T_rel_l2"].get("note")), r["ok"] and seen[-1] == (da, db))
    check("(h) err_T present in one row: still not identical",
          not run(dict(row, err_T_rel_l2=1e-9), row, REC_30226871)["ok"])
    check("(h) a ledger / pass difference still stops the smoke",
          not run(row, row, dict(REC_30226871, ledger={"identical": False}))["ok"]
          and not run(row, row, dict(REC_30226871, **{"passes.csv": {"identical": False}}))["ok"])
    src = open(os.path.join(HERE, "g8_job.py"), encoding="utf-8").read()
    body = src[src.index("def smoke(a):"):src.index("def runs(a):")]
    check("(h) the smoke's identity gate goes through control_identity (no bare identity_compare)",
          "control_identity(" in body and "J.identity_compare(" not in body)
    # the real hl_job.identity_compare on two real step-limited folders (same files): absent err_T must not fail
    for d in (da, db):
        for f in ("passes.csv", "pieces.csv", "steps.csv"):
            open(os.path.join(d, f), "w").write("k,d" + chr(10) + "0,1.0" + chr(10))
        json.dump(dict(row, ledger=dict(f=3)), open(os.path.join(d, "row.json"), "w"))
    try:
        raw = GJ.J.identity_compare(da, db)
        fix = GJ.control_identity(da, db)
        check("(h) real hl_job.identity_compare on two step-limited folders: raw ok %s (the 30226871 stop), with the "
              "rule ok %s" % (raw["ok"], fix["ok"]), (not raw["ok"]) and fix["ok"])
    except Exception as ex:                              # noqa: BLE001  r4.cmp_dirs needs columns this toy lacks
        print("SKIP (h) real identity_compare on a toy folder: %s: %s" % (type(ex).__name__, str(ex)[:120]), flush=True)


def t_script():
    sl = open(os.path.join(HERE, "g8_gpu.slurm"), encoding="utf-8").read()
    files = [x.strip() for x in open(os.path.join(HERE, "g8_code_files.txt"), encoding="utf-8")
             if x.strip() and not x.startswith("#")]
    miss = [f for f in files if not os.path.isfile(os.path.join(SI, f))]
    need = ["experiments/S5_3d/gate08_20261123/" + f for f in ("g8_job.py", "g8_gate.py", "g8_gpu.slurm")] + [
        "experiments/S5_3d/v2_trainer_20261122/v2_pacc.py", "experiments/S5_3d/nn2_inloop1/benign_v1/bn_classes.py",
        "experiments/S5_3d/nn2_inloop1/benign_v1/bn_config_v2.json", "integrators/scheme/rhem3.py",
        "integrators/scheme/rhem4.py", "integrators/scheme/rhem5.py", "integrators/scheme/hermlocked.py",
        "experiments/S5_3d/hermlocked/hl_job.py", "experiments/S5_3d/hermlocked/hl_job8.py",
        "experiments/S5_3d/hermlocked/hl_job10.py", "experiments/S5_3d/nn2_inloop1/code/il_gen_nocap.py"]
    check("(e) job script: partition, one L40S, 14-node exclude, requeue, 4 h, no afterok, no pool path, g8_job all; "
          "code list %d files, %d missing, %d needed files not listed %s" % (
              len(files), len(miss), len([n for n in need if n not in files]), [n for n in need if n not in files]),
          "#SBATCH -p mit_normal_gpu" in sl and "#SBATCH --gres=gpu:l40s:1" in sl
          and ("#SBATCH --exclude=" + EXCL + "\n") in sl and "#SBATCH --requeue" in sl
          and "#SBATCH --time=04:00:00" in sl and "afterok" not in sl.replace("No afterok chains", "")
          and "g8_job.py all --hl $HL" in sl and "/orcd/pool" not in sl and "g8_code_files.txt" in sl
          and "HL_NPROC_MAX=9" in sl and not miss and all(n in files for n in need))
    eq = open(os.path.join(S5, "eqerr_20261122", "eq_gpu.slurm"), encoding="utf-8").read()
    body = lambda s: s[s.index("set -u"):]                                    # noqa: E731
    same = body(sl).replace("g8", "eq").replace("gate08_20261123", "eqerr_20261122") == body(eq).replace(
        ' "${EQ_TRACKS:?}"   # EQ_TRACKS: C1,C5 (job X) | T1d (job Y)', "").replace(" --tracks $EQ_TRACKS", "")
    check("(e) the script body is eq_gpu.slurm's (stop path, tree / code sha checks, pool trace, L40S + GPU smoke, net "
          "sha, memory fraction) with the entry swapped", same)


def _solves(d, rows, costs=None):
    os.makedirs(os.path.join(d, "hl_records_v2"), exist_ok=True)
    os.makedirs(os.path.join(d, "hl_records"), exist_ok=True)
    json.dump({}, open(os.path.join(d, "hl_records", "hl_rec.json"), "w"))
    json.dump(dict(rc=6), open(os.path.join(d, "summary.json"), "w"))
    with open(os.path.join(d, "solves.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "step", "npass", "reason", "q_phi_list", "D_list", "floor", "nu"])
        w.writeheader()
        for st, n, why in rows:
            w.writerow(dict(kind="full", step=st, npass=n, reason=why, q_phi_list=json.dumps([None] + [0.5] * (n - 1)),
                            D_list=json.dumps([1.0] * n), floor=3e-10, nu=1.0))
    if costs is not None:
        with open(os.path.join(d, "hl_records_v2", "step_costs.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["run", "step", "net_calls"])
            w.writerows([["x", st, n] for st, n in costs])


def t_price(tmp):
    hl = os.path.join(tmp, "hlp")
    os.makedirs(os.path.join(hl, "done"))
    for name, arm, v, N in GJ.plan():
        d = GJ.run_dir(hl, "runs", arm, v, N)
        if name == "gate08off" and N == 520:
            continue                                     # one run never started: must be RECORDED, not dropped
        if arm == "herm_lock6":
            _solves(d, [(5, 8, "theta"), (6, 12, "theta"), (7, 9, "pass_budget")])
        else:
            _solves(d, [(5, 6, "theta"), (6, 9, "theta"), (7, 5, "theta")], costs=[(5, 2), (6, 4), (7, 1)])
            json.dump(dict(g8_cnt=dict(calls_full=7, calls_piece=0, harmful=2, steps_latched=1)),
                      open(os.path.join(d, "g8_variant.json"), "w"))
    seen = []
    co0 = GJ.J8.checks_of

    def checks_of(hl_, case, arm, N, d, rc, short):
        seen.append((arm, N))
        net = arm == "hermes_lock6"
        rr = dict(C=1000.0 + (5.0 if net else 0.0), passes_total=100, counted_steps=10, net_calls=(7 if net else 0),
                  C_net=(1.75 if net else 0.0), err_rel_l2=1e-9, err_scheme_norm=2e-9, full_steps_accepted=10,
                  steps_fell_back=0)
        return dict(nof="rc 6", failed=[], missing=[]), rr
    GJ.J8.checks_of = checks_of
    try:
        rc = GJ.price(types.SimpleNamespace(hl=hl))
    finally:
        GJ.J8.checks_of = co0
    rows = list(csv.DictReader(open(os.path.join(hl, "report", "g8_runs.csv"), newline="")))
    x = (1.75 / 7) / (1000.0 / 100)
    want = ((8 - 6 - 2 * x) + (12 - 9 - 4 * x)) / 2
    net = [r for r in rows if r["arm"] == "hermes_lock6" and r["ok"] == "True"]
    lost = [r for r in rows if r["ok"] != "True"]
    dn = json.load(open(os.path.join(hl, "done", "price_g8.json")))
    check("(f) price: %d rows (one per planned run), %d priced, the run that never started recorded (%s); HERM priced "
          "before the HERMES runs of its rung" % (len(rows), dn["n_ok"], [(r["name"], r["N"], r["nof"]) for r in lost]),
          not rc and len(rows) == 52 and dn["n_ok"] == 51 and len(lost) == 1 and lost[0]["name"] == "gate08off"
          and lost[0]["N"] == "520" and all(seen.index(("herm_lock6", N)) < seen.index(("hermes_lock6", N))
                                             for N in GJ.RUNGS))
    check("(f) P_acc = v2_pacc on the two run folders: %s on %s steps (want %.6f on 2), c_n / c_p %s; gate counters "
          "carried; HERM rows carry none" % (net[0]["P_acc"], net[0]["n_steps_both_accept"], want, net[0]["cn_over_cp"]),
          all(abs(float(r["P_acc"]) - want) < 1e-12 and r["n_steps_both_accept"] == "2" and
              abs(float(r["cn_over_cp"]) - x) < 1e-15 and r["g8_steps_latched"] == "1" and r["g8_harmful"] == "2"
              and r["track"] == "G8" for r in net)
          and all(r["P_acc"] == "" and r["g8_harmful"] == "" for r in rows if r["arm"] == "herm_lock6"))


def t_tables(tmp):
    eqr = os.path.join(DL, "hermes_equal_error_investigation_20261122", "t1d", "eq_runs_merged.csv")
    j5 = os.path.join(DL, "PartII_data_J5_20261120")
    if not (os.path.isfile(eqr) and os.path.isdir(j5)):
        print("SKIP (g) the delivered 22 Nov folder is not on this machine", flush=True)
        return
    import pandas as pd
    import g8_tables as GT
    dH, dM = GT.delivered(j5, eqr)
    rows = []
    for name, arm, v, N in GJ.plan():
        src = dM if name == "control" else dH            # test input: gate variants := HERM's delivered rows
        if N not in src.index:
            continue
        o = src.loc[N]
        rows.append(dict(track="G8", name=name, arm=arm, variant=v, N=N, ok=True, C=o.C, err_rel_l2=o.e_rl2,
                         err_scheme_norm=o.e_sn, counted_steps=o.counted_steps, passes_total=4 * o.counted_steps,
                         full_steps_accepted=o.full_steps_accepted, steps_fell_back=o.steps_fell_back,
                         net_calls=o.net_calls, full_rejected_rate=0, full_rejected_exit_rule=0))
    f = os.path.join(tmp, "g8_runs.csv")
    pd.DataFrame(rows).to_csv(f, index=False)
    per, sc, ctl = GT.tables(f, eqr, j5)
    c = ctl[ctl.what.str.startswith("control")]
    s = sc.set_index(["arm", "against", "norm"])
    a = s.loc[("control", "HERM", "relative l2"), "S_eq"]
    b = s.loc[("control", "HERM", "scheme norm"), "S_eq"]
    check("(g) control = the delivered HERMES rows: %d of %d rungs reproduced; S_eq %.4f relative l2, %.4f scheme norm "
          "(delivered dense 1.0787 / 1.0764)" % (int(c.reproduced.astype(bool).sum()), len(c), a, b),
          len(c) == 13 and bool(c.reproduced.astype(bool).all()) and abs(a - 1.0787) < 5e-5 and abs(b - 1.0764) < 5e-5)
    g1 = s.loc[("gate08", "HERM", "relative l2")]
    ga = s.loc[("gate08", "Anderson depth 1", "relative l2"), "S_eq"]
    check("(g) HERM rows relabelled as gate 0.8: S_eq %.12f and S_acc %.12f against HERM; %.6f against Anderson depth 1 "
          "(1 / 0.908890 = %.6f); %d per-rung rows" % (g1.S_eq, g1.S_acc, ga, 1 / 0.9088899309408713, len(per)),
          abs(g1.S_eq - 1.0) < 1e-12 and abs(g1.S_acc - 1.0) < 1e-12 and abs(ga - 1 / 0.9088899309408713) < 1e-9
          and len(per) == len(rows))
    bad = pd.DataFrame(rows)
    bad.loc[(bad.name == "control") & (bad.N == 260), "net_calls"] += 1
    bad.loc[(bad.name == "control") & (bad.N == 184), "C"] *= 1.0 + 1e-9
    bad.to_csv(f, index=False)
    c = GT.tables(f, eqr, j5)[2]
    c = c[c.what.str.startswith("control") & ~c.reproduced.astype(bool)]
    check("(g) the control check catches one more net call (N 260) and a cost off by 1e-9 (N 184): flagged %s" % (
        sorted(c.N)), sorted(c.N) == [184, 260])


def main():
    tmp = tempfile.mkdtemp(prefix="g8_j_")
    try:
        t_plan(tmp)
        t_paths(tmp)
        t_wrap()
        t_pure(tmp)
        t_script()
        t_identity(tmp)
        t_price(tmp)
        t_tables(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_g8_job: %d failed" % NF[0])
    return 1 if NF[0] else 0


if __name__ == "__main__":
    sys.exit(main())
