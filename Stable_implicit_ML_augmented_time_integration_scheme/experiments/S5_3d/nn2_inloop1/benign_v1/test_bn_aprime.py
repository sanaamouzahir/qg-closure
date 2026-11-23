"""test_bn_aprime.py -- laptop tests of stage A' on the REAL modules (bn_v2_config, bn_aprime, bn_lock_run, bn_census,
bn_census_join, bn_classes, cs, cs9, hl_job, hermlocked; no jax, no GPU):
 (a) merged config: bn_config_v2.json == build(); input shas pinned; patch keys win, v1 keys kept; twin quintic_lock6,
     use_nn1 false, classes.use alt17, eval rungs 260/520 + 320/640, <= 9 processes; any of these changed -> refused
 (b) plan: 10 cases x 12 rungs = 120 census+eval runs; KH 0.0101 reference ladder adds 16 rungs; routing of each case
     (cs path with its own roots / wp path with no case root)
 (c) bn_lock_run: config refusal; live settings ok only for lock6 + quintic + exit rule + no NN1
 (d) the lock's code bytes in THIS tree == sweep10 / campaign7 / item7 (lock_code_sha256)
 (e) lock_budget split and table_cfg (classes = alt17)
 (f) packing (cs9.packing_ok) and the dry mode; smoke task list (3 entry paths + hl_job10 identity)
 (g) tables end to end on real census_3 runs (BN_TEST_CENSUS3_TREE) standing in for A' runs: 120 rows, joins ok,
     class sums ok, missing rungs listed
    python -B test_bn_aprime.py"""
import copy
import csv
import json
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bn_v2_config as VC  # noqa: E402
import bn_aprime as AP  # noqa: E402
import bn_lock_run as LR  # noqa: E402
import bn_census as BN  # noqa: E402

CFG = os.path.join(HERE, "bn_config_v2.json")
NFAIL = [0]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NFAIL[0] += 1


def test_config():
    cfg = BN.load_cfg(CFG)
    v1 = json.load(open(VC.V1))
    check("(a) inputs at their pinned shas (v1 5276c3c8, patch 2eaa9a9c, rulings 11ed0e83)", VC.inputs_ok())
    check("(a) bn_config_v2.json == build()", VC.main(["check"]) == 0)
    check("(a) config_ok", AP.config_ok(cfg)[0])
    check("(a) patch wins: G4 2.5, exit rule on, KH flag on, eval rungs, max_procs 9",
          cfg["gate"]["G4_q_upper"] == 2.5 and cfg["gate"]["exit_rule_generation"] == "on"
          and cfg["build_optional"]["KH_0p0101"] is True and cfg["eval_extra_rungs"] == {"TGV": [260, 520], "KH": [320, 640]}
          and cfg["job"]["max_procs"] == 9)
    check("(a) v1 kept: ladders, quotas, stage_d tight tol, classes_alt17, split",
          cfg["ladders"] == v1["ladders"] and cfg["quotas"] == v1["quotas"] and cfg["stage_d"] == v1["stage_d"]
          and cfg["classes_alt17"] == v1["classes_alt17"] and cfg["split"] == v1["split"])
    check("(a) twin quintic_lock6, use_nn1 false, classes.use alt17", cfg["twin"]["predictor"] == "quintic_lock6"
          and cfg["use_nn1"] is False and cfg["classes"]["use"] == "classes_alt17")
    for name, mut in (("use_nn1 true", lambda c: c.__setitem__("use_nn1", True)),
                      ("predictor rational", lambda c: c["twin"].__setitem__("predictor", "rational")),
                      ("10 processes", lambda c: c["a_prime"].__setitem__("nproc_max", 10))):
        c2 = copy.deepcopy(cfg)
        mut(c2)
        check("(a) refused: %s" % name, not AP.config_ok(c2)[0])
    check("(a) merge: dict recursive, scalars replaced", VC.merge({"a": {"x": 1, "y": 2}, "b": 1}, {"a": {"y": 3}, "b": [2]})
          == {"a": {"x": 1, "y": 3}, "b": [2]})


def test_plan():
    cfg = BN.load_cfg(CFG)
    cr = AP.census_runs(cfg)
    cases = sorted(set(c for c, *_ in cr))
    check("(b) 10 cases x 12 rungs = 120 census+eval runs", len(cr) == 120 and len(cases) == 10
          and all(sum(1 for x in cr if x[0] == c) == 12 for c in cases))
    check("(b) eval rungs present (TGV 260 520, KH 320 640)", all(
        ((c, 260) in [(x[0], x[4]) for x in cr] and (c, 520) in [(x[0], x[4]) for x in cr]) if f == "TGV" else
        ((c, 320) in [(x[0], x[4]) for x in cr] and (c, 640) in [(x[0], x[4]) for x in cr]) for c, f, *_ in cr))
    rr = [n for _c, n in AP.ref_runs(cfg)]
    check("(b) KH 0.0101 reference ladder adds 16 rungs: %s" % rr,
          rr == [6, 8, 10, 14, 20, 24, 28, 34, 40, 57, 70, 80, 90, 113, 1280, 1810] and len(AP.all_runs(cfg)) == 136)
    e1, e2, e3 = (AP.case_env(cfg, c) for c in ("KHk0p0101_64", "TGVk0p2_64", "KHr_64"))
    check("(b) routing: KH 0.0101 its own roots; sweep case cs16 roots; KHr wp (no case root)",
          e1["LTJ_CASE_ROOT"].endswith("benign_v1/kh0101_1/cases") and e2["LTJ_CASE_ROOT"].endswith("cs16/run_1/cases")
          and "LTJ_CASE_ROOT" not in e3 and e3["G10P_SRC_OUT"].endswith("run_ltj2_out")
          and all(e["IL_REC_OFF"] == "1" for e in (e1, e2, e3)))


def test_lock_run():
    from integrators.scheme import hermlocked as HL
    cfg = BN.load_cfg(CFG)
    check("(c) lock_run config ok", LR.check_config(cfg)[0])
    c2 = copy.deepcopy(cfg)
    c2["use_nn1"] = True
    check("(c) lock_run refuses use_nn1 true", not LR.check_config(c2)[0])

    class S:
        pass
    s = S()
    s.o = dict(pred="quintic", preset="g10p", start_tol=3e-10)
    s.hl_flags = dict(HL.FLAGS_LOCK6)
    s.hl_tags = dict(budget=19)
    s.r4_exit_installed = True
    check("(c) live lock6 + quintic + exit + no NN1 -> ok", LR.live_settings(s)["ok"])
    for name, f in (("rational", lambda x: x.o.__setitem__("pred", "rational")),
                    ("nn1", lambda x: x.o.__setitem__("pred", "nn1")),
                    ("flags locked (rational set)", lambda x: setattr(x, "hl_flags", dict(HL.FLAGS_LOCKED))),
                    ("no exit rule", lambda x: setattr(x, "r4_exit_installed", False)),
                    ("an NN1 net attached", lambda x: setattr(x, "nn1_net", object()))):
        t = copy.deepcopy(s)
        f(t)
        check("(c) live check refuses: %s" % name, not LR.live_settings(t)["ok"])


def test_lock_code():
    cfg = BN.load_cfg(CFG)
    ok, rows = AP.lock_code_ok(cfg)
    check("(d) lock code bytes == sweep10/campaign7/item7: %s" % [r["file"].split("/")[-1] for r in rows if not r["ok"]],
          ok)


def test_budget():
    cfg = BN.load_cfg(CFG)
    d = tempfile.mkdtemp(prefix="bnap_b_")
    try:
        p = os.path.join(d, "steps.csv")
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=("case", "split", "rung", "reason", "passes", "rates"))
            w.writeheader()
            w.writerow(dict(case="X", split="FIT", rung=160, reason="pass_budget", passes=8,
                            rates=json.dumps([None, .5, .9, .95, .96, .97, .98, .99])))    # count 8 >= 6, not wild: late
            w.writerow(dict(case="X", split="FIT", rung=160, reason="pass_budget", passes=3,
                            rates=json.dumps([None, .5, .99])))                             # count 3: early
            w.writerow(dict(case="X", split="FIT", rung=160, reason="pass_budget", passes=5,
                            rates=json.dumps([None, .5, 2.0, .9, .99])))                    # wild before the reject pass
            w.writerow(dict(case="X", split="FIT", rung=160, reason="floor", passes=4, rates=json.dumps([None, .3, .3, .3])))
        r = AP.budget_rows(p, cfg)[0]
        check("(e) budget split late 1 / early 1 / wild 1 of 3, 4 steps", (r["pass_budget"], r["pass_budget_late_not_wild"],
              r["pass_budget_early"], r["pass_budget_wild"], r["steps"]) == (3, 1, 1, 1, 4))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    tc = AP.table_cfg(cfg)
    check("(e) table classes = alt17 (count, wild excludes the reject pass)", tc["classes"] == cfg["classes_alt17"])


def test_packing_dry():
    import cs9
    cfg = BN.load_cfg(CFG)
    check("(f) 9 x 0.057 (sweep10 cap) passes; 10 x 0.085 refused", cs9.packing_ok(9, 0.057, 46068)[0]
          and not cs9.packing_ok(10, 0.085, 46068)[0])
    import hl_job as J
    os.environ["HL_NPROC_MAX"] = "9"
    mf, n = J.caps(1.42e9, 46068)
    check("(f) caps from a 1.42 GB peak: %s x %s, n <= 9" % (n, mf), n <= 9 and cs9.packing_ok(n, mf, 46068)[0])
    d = tempfile.mkdtemp(prefix="bnap_d_")
    try:
        os.environ["CS_CARD_MIB"] = "46068"
        rc = AP.main(["dry", "--config", CFG, "--out", d])
        p = json.load(open(os.path.join(d, "dry_plan.json")))
        check("(f) dry rc 0, 136 runs planned", rc == 0 and len(p["runs"]) == 136)
        S = AP.smoke_tasks(cfg, d)
        check("(f) smoke: 3 bn_lock_run (KH 0.0336, KH 0.0101, TGVL) + hl_job10 identity, 3 steps",
              [os.path.basename(t.cmd[2]) for t in S] == ["bn_lock_run.py"] * 3 + ["hl_job10.py"]
              and all("--max-steps" in t.cmd and t.cmd[t.cmd.index("--max-steps") + 1] == "3" for t in S))
        T = AP.runs_tasks(cfg, d)
        check("(f) runs: 136 tasks, NaN-guard final markers, config passed",
              len(T) == 136 and all(t.env["BN_FINAL_MARK"].endswith(t.id + ".final") and CFG in t.cmd for t in T))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_smoke_rc5():
    """regression (21 Nov): a smoke run that nof ends with rc 5 because ONLY the cost-priced check failed (in-run
    pricing off) is accepted by the pool, exactly as hl_job.nof_accept does; any other failed check is not"""
    import cs
    cfg = BN.load_cfg(CFG)
    d = tempfile.mkdtemp(prefix="bnap_s_")
    try:
        T = AP.smoke_tasks(cfg, d)
        cost = dict(check="cost priced: cost_status ok, cost_head / total finite", ok=False)
        other = dict(check="finite state", ok=False)
        for t in T:
            rd = t.done_fn.__defaults__[0]
            os.makedirs(rd, exist_ok=True)
            json.dump(dict(rc=5, smoke_checks=[cost, dict(check="x", ok=True)]), open(os.path.join(rd, "summary.json"), "w"))
            if os.path.basename(t.cmd[2]) == "bn_lock_run.py":
                json.dump(dict(ok=True), open(os.path.join(rd, "bn_lock.json"), "w"))
        check("(h) rc 5 with only 'cost priced' failed: every smoke task done for the pool (cs.ok)",
              all(cs.ok(d, t) for t in T))
        rd = T[0].done_fn.__defaults__[0]
        json.dump(dict(rc=5, smoke_checks=[cost, other]), open(os.path.join(rd, "summary.json"), "w"))
        check("(h) rc 5 with another failed check: not done", not cs.ok(d, T[0]))
        json.dump(dict(rc=1), open(os.path.join(rd, "summary.json"), "w"))
        check("(h) rc 1: not done", not cs.ok(d, T[0]))
        json.dump(dict(rc=6), open(os.path.join(rd, "summary.json"), "w"))
        os.remove(os.path.join(rd, "bn_lock.json"))
        check("(h) no bn_lock.json: not done (lock live check missing)", not cs.ok(d, T[0]))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_shadow_integrators():
    """regression (job 29901776): on ORCD the venv's editable install puts the HOME repo's integrators (no
    hermlocked.py) on sys.path; stage's provenance() then failed with ImportError.  A shadow 'integrators' package on
    PYTHONPATH must lose to this tree, for bn_aprime (provenance) and bn_lock_run (hermlocked + live check)"""
    import subprocess
    d = tempfile.mkdtemp(prefix="bnap_sh_")
    try:
        os.makedirs(os.path.join(d, "integrators", "scheme"))
        open(os.path.join(d, "integrators", "__init__.py"), "w").write("")
        open(os.path.join(d, "integrators", "scheme", "__init__.py"), "w").write("")
        code = ("import sys, json; sys.path.insert(0, %r); import bn_aprime as AP, bn_census as BN; "
                "cfg = BN.load_cfg(%r); p = AP.provenance(cfg); import bn_lock_run as LR; "
                "from integrators.scheme import hermlocked as HL; import os; "
                "print(json.dumps(dict(pred=p['twin']['predictor'], nn1=p['use_nn1'], flags=p['twin']['flags'], "
                "hl=os.path.abspath(HL.__file__))))" % (HERE, CFG))
        env = dict(os.environ, PYTHONPATH=d)
        r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, cwd=d)
        out = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else {}
        si = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
        check("(i) shadow integrators on PYTHONPATH: provenance() and hermlocked come from THIS tree (rc %d %s)" % (
            r.returncode, r.stderr[-300:]), r.returncode == 0 and out.get("hl", "").startswith(si)
              and out.get("pred") == "quintic_lock6" and out.get("nn1") is False and out.get("flags", {}).get("exit_rule"))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_identity_vs_stored():
    """regression (job 30083312): the identity comparison against the stored lock runs must run (its json folder
    exists first) and tell identical (rc 0) from differing (rc 4); rc 1 (a raised exception) was the defect"""
    tree = os.environ.get("BN_TEST_CENSUS3_TREE")
    if not tree or not os.path.isdir(tree):
        print("SKIP (j): BN_TEST_CENSUS3_TREE not set")
        return
    cfg = BN.load_cfg(CFG)
    d = tempfile.mkdtemp(prefix="bnap_j_")
    try:
        def stand_in(dst, src):
            shutil.copytree(src, dst)
            for f, txt in (("passes.csv", "step,k\n1,1\n"), ("pieces.csv", "step,x\n1,0\n")):
                open(os.path.join(dst, f), "w").write(txt)
            json.dump(dict(ledger={"a": 1}, nsteps=3, t_end=1.0), open(os.path.join(dst, "row.json"), "w"))
            json.dump(dict(rc=6), open(os.path.join(dst, "summary.json"), "w"))
            json.dump(dict(ok=True), open(os.path.join(dst, "bn_lock.json"), "w"))
            os.makedirs(os.path.join(dst, "hl_records"), exist_ok=True)
            open(os.path.join(dst, "hl_records", "runs.csv"), "w").write("x\n")
        for n in (130, 147):
            src = os.path.join(tree, "TGVk0p2_64", "N%04d" % n, "plain")
            stand_in(AP.run_dir(os.path.join(d, "runs"), "TGVk0p2_64", n), src)
            stand_in(os.path.join(d, "stored", "sweep10", "TGVk0p2_64", "N%04d" % n, "plain"), src)
        sp = os.path.join(d, "stored", "sweep10", "TGVk0p2_64", "N0147", "plain", "row.json")
        json.dump(dict(ledger={"a": 2}, nsteps=3, t_end=1.0), open(sp, "w"))           # one stored run differs
        cfg2 = dict(cfg, a_prime=dict(cfg["a_prime"], stored_lock_runs=dict(
            sweep10=os.path.join(d, "stored", "sweep10"), item7=os.path.join(d, "none"), campaign7=os.path.join(d, "none"))))

        class A:
            out = d
        AP.tables(A, cfg2)
        rows = {int(r["N"]): r for r in csv.DictReader(open(os.path.join(d, "census", "identity_vs_stored_lock_runs.csv")))}
        check("(j) identity vs stored: N130 identical (rc 0), N147 differs (rc 4), json written for both",
              rows[130]["rc"] == "0" and rows[130]["identical"] == "True" and rows[147]["rc"] == "4"
              and all(os.path.isfile(os.path.join(d, "checks", "identity", "TGVk0p2_64_N%04d.json" % n)) for n in (130, 147)))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_hook_error_rc():
    """rc-acceptance machine check (93a2d0c3): a scalar-recorder hook error fails ANY run nof accepts (rc 0 / 6 / 5 with
    only the cost check failed) -- bn_herm's own check read rc == 0 only -- and the guarded entry applies it"""
    import bn_herm_guard as G
    import bn_herm as BH
    d = tempfile.mkdtemp(prefix="bnap_k_")
    try:
        def summ(obj):
            json.dump(obj, open(os.path.join(d, "summary.json"), "w"))
        summ(dict(rc=6))
        a1 = G.hook_error_rc(6, ["E: x"], d) == 8 and G.hook_error_rc(6, [], d) == 6
        summ(dict(rc=5, smoke_checks=[dict(check="cost priced: x", ok=False)]))
        a2 = G.hook_error_rc(5, ["E: x"], d) == 8
        summ(dict(rc=1))
        a3 = G.hook_error_rc(1, ["E: x"], d) == 1
        check("(k) hook error -> 8 on rc 6 and on rc 5 cost-only; rc 6 clean stays 6; rc 1 stays 1", a1 and a2 and a3)
        argv = ["run", "--case", "KHk0p0101_64", "--N", "151", "--arm", "plain", "--out", d, "--no-save", "--no-eps"]
        rd = os.path.join(d, "KHk0p0101_64", "N0151", "plain")
        os.makedirs(rd)
        json.dump(dict(rc=6), open(os.path.join(rd, "summary.json"), "w"))
        m0 = BH.main

        def fake_main(av):
            BH.BOX["err"].append("ValueError: recorder")
            return 6                                     # bn_herm's own check (rc == 0) lets this through
        BH.main = fake_main
        BH.BOX.update(rows=[], err=[], n_events=0)
        try:
            rc = G.main(list(argv))
        finally:
            BH.main = m0
            BH.BOX.update(rows=[], err=[], n_events=0)
        check("(k) guarded entry: rc-6 run with a hook error -> 8", rc == 8)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_tables():
    tree = os.environ.get("BN_TEST_CENSUS3_TREE")
    if not tree or not os.path.isdir(tree):
        print("SKIP (g): BN_TEST_CENSUS3_TREE not set")
        return
    cfg = BN.load_cfg(CFG)
    d = tempfile.mkdtemp(prefix="bnap_t_")
    try:
        for case in os.listdir(tree):                       # census_3's raw runs stand in for the A' runs
            for n in os.listdir(os.path.join(tree, case)):
                src = os.path.join(tree, case, n, "plain")
                dst = AP.run_dir(os.path.join(d, "runs"), case, int(n[1:]))
                shutil.copytree(src, dst)
                json.dump(dict(rc=0), open(os.path.join(dst, "summary.json"), "w"))
                json.dump(dict(ok=True), open(os.path.join(dst, "bn_lock.json"), "w"))
                os.makedirs(os.path.join(dst, "hl_records"))
                open(os.path.join(dst, "hl_records", "runs.csv"), "w").write("x\n")
        cfg2 = dict(cfg, a_prime=dict(cfg["a_prime"], stored_lock_runs={k: os.path.join(d, "none")
                                                                        for k in cfg["a_prime"]["stored_lock_runs"]}))

        class A:
            out = d
        rc = AP.tables(A, cfg2)
        r = json.load(open(os.path.join(d, "census", "aprime_checks.json")))
        miss = [x for x in csv.DictReader(open(os.path.join(d, "census", "census.csv"))) if x["status"] != "ok"]
        check("(g) 120 census rows, 90 ok (census_3 stand-ins), class sums ok, 0 join refused",
              r["n_census_rows"] == 120 and r["n_census_ok"] == 90 and r["class_sums_ok"] and not r["refused"])
        check("(g) the 30 rows not stood in = eval rungs + KH 0.0101, status 'missing run'",
              len(miss) == 30 and all(x["status"] == "missing run" for x in miss))
        check("(g) no stored lock runs here -> identity n 0 -> overall not ok (rc 6)", r["identity"]["n"] == 0 and rc == 6)
        check("(g) lock_budget.csv written (no pass_budget in plain census runs)", all(
            int(x["pass_budget"]) == 0 for x in csv.DictReader(open(os.path.join(d, "census", "lock_budget.csv")))))
        hdr = open(os.path.join(d, "census", "census.csv")).readline().strip().split(",")
        check("(g) census.csv keeps the v1 schema", tuple(hdr) == BN.CENSUS_COLS)
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    test_config()
    test_plan()
    test_lock_run()
    test_lock_code()
    test_budget()
    test_packing_dry()
    test_smoke_rc5()
    test_shadow_integrators()
    test_identity_vs_stored()
    test_hook_error_rc()
    test_tables()
    print("== %d failed" % NFAIL[0])
    sys.exit(1 if NFAIL[0] else 0)
