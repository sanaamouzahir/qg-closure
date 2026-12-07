"""test_bn_khk.py -- laptop tests of the 6-new-KH locked HERM job on the REAL modules (bn_khk, bn_aprime, bn_lock_run,
bn_census, bn_census_join, bn_v2_config, cs, cs9, cs_case, cs_wire, cs_spinguard2, hl_job, hl_job10; no jax, no GPU):
 (a) config: bn_config_khk.json == build_config(); = bn_config_v2.json + the khk block only; config_ok; refusals
     (use_nn1 true, predictor rational, 10 processes, a stock KH kappa0)
 (b) plan: labels == cs_case.label_of and none is a stock case; 28 rungs per case = sweep10's ladder (== hl_job10.LADDER_KH)
     U census U eval; 168 ladder runs; the 3 existing KH cases are not in the plan
 (c) the entry hook: a child run through `bn_khk.py entry SCRIPT` sees the 6 cases in cs_case.CASES (via cs_wire's real
     job_entry and cs_spinguard2's real import), sys.path[0] == the script's folder, the script's rc passed through;
     the driver's cs.build_tasks / table_tasks accept the labels
 (d) bn_lock_run accepts this config (twin quintic lock6, use_nn1 false); the lock code bytes == lock_code_sha256 and,
     when BN_TEST_SWEEP10_MANIFEST is set, == every file of sweep10's CODE_SHA256_hl.txt
 (e) resumability: an interrupted run folder is moved aside (kept), a finished one is kept; final marks only on the
     listed rcs; alive_cases drops a case at the phase where it failed
 (f) dry mode rc 0, packing checks of every phase
 (g) tables end to end on real census_3 runs (BN_TEST_CENSUS3_TREE, KH 0.0336 standing in for each new case)
    python -B test_bn_khk.py"""
import copy
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bn_khk as KK  # noqa: E402
KK._paths()
import bn_census as BN  # noqa: E402
import bn_aprime as AP  # noqa: E402
import bn_lock_run as LR  # noqa: E402

CFG = os.path.join(HERE, "bn_config_khk.json")
NFAIL = [0]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NFAIL[0] += 1


def test_config():
    cfg = KK.load_cfg(CFG)
    v2 = json.load(open(os.path.join(HERE, "bn_config_v2.json")))
    check("(a) bn_config_khk.json == build_config()", open(CFG, newline="").read() == KK.config_text(KK.build_config()))
    c2 = {k: v for k, v in json.load(open(CFG)).items() if k != "khk"}
    check("(a) = bn_config_v2.json + the khk block only", c2 == v2)
    check("(a) bn_config_v2.json at its sha", BN.sha(os.path.join(HERE, "bn_config_v2.json")) == KK.V2_SHA)
    ok, why = KK.config_ok(cfg)
    check("(a) config_ok %s" % why, ok)
    check("(a) partition mit_preemptable, pricing = later CPU step, <= 9 processes",
          cfg["khk"]["partition"] == "mit_preemptable" and cfg["khk"]["pricing"].startswith("LATER CPU STEP")
          and cfg["khk"]["nproc_max"] <= 9)
    for name, mut in (("use_nn1 true", lambda c: c.__setitem__("use_nn1", True)),
                      ("predictor rational", lambda c: c["twin"].__setitem__("predictor", "rational")),
                      ("10 processes", lambda c: c["khk"].__setitem__("nproc_max", 10))):
        c3 = copy.deepcopy(cfg)
        mut(c3)
        d = tempfile.mkdtemp(prefix="khk_c_")
        p = os.path.join(d, "c.json")
        json.dump({k: v for k, v in c3.items() if not k.startswith("_")}, open(p, "w"), indent=1)
        c3["_path"] = p
        check("(a) refused: %s" % name, not KK.config_ok(c3)[0])
        shutil.rmtree(d, ignore_errors=True)
    c4 = copy.deepcopy(cfg)
    c4["khk"]["cases"][0] = dict(case="KHk0p0101_64", kappa0=0.0101)
    check("(a) refused: a stock KH case in the plan", "a stock KH case in the plan" in KK.config_ok(c4)[1])


def test_plan():
    import cs_case as CC
    import hl_job10 as H10
    cfg = KK.load_cfg(CFG)
    labs = KK.cases_cfg(cfg)
    want = ["KHk0p006_64", "KHk0p012_64", "KHk0p015_64", "KHk0p019_64", "KHk0p024_64", "KHk0p048_64"]
    check("(b) the 6 labels as ordered", [c for c, _k in labs] == want)
    check("(b) labels == cs_case.label_of, none stock", all(CC.label_of("KH", k) == c and c not in CC.all_cases()
                                                            for c, k in labs))
    check("(b) ref ladder == hl_job10.LADDER_KH", tuple(cfg["khk"]["ref_ladder"]) == tuple(H10.LADDER_KH))
    r = KK.ladder_rungs(cfg)
    check("(b) 28 rungs = ladder U census (151..271) U eval (320, 640)", len(r) == 28 and
          set(r) == set(H10.LADDER_KH) | set(cfg["ladders"]["KH"]) | {320, 640})
    check("(b) census+eval rungs = 12", KK.census_rungs(cfg) == sorted(set(cfg["ladders"]["KH"]) | {320, 640}))
    T = KK.ladder_tasks(cfg, tempfile.gettempdir(), [c for c, _k in labs])
    check("(b) 168 ladder runs, none of KH 0.003 / 0.0101 / 0.0336",
          len(T) == 168 and not any(x in t.id for t in T for x in ("KHr_64", "KHk0p0101", "KHk0p0336")))
    check("(b) why_of: 160 = sweep10 ladder + census; 6 = ladder; 320 = ladder + eval; 151 = census",
          KK.why_of(cfg, 160) == "sweep10 ladder+census" and KK.why_of(cfg, 6) == "sweep10 ladder"
          and KK.why_of(cfg, 320) == "sweep10 ladder+eval" and KK.why_of(cfg, 151) == "census")


def run_entry(script_text, extra_env=None, args=()):
    d = tempfile.mkdtemp(prefix="khk_e_")
    p = os.path.join(d, "probe_script.py")
    open(p, "w").write(script_text)
    env = dict(os.environ, **(extra_env or {}))
    x = subprocess.run([sys.executable, "-B", KK.ME, "entry", p] + list(args), capture_output=True, text=True, env=env)
    return d, x


def test_hook():
    cs16 = KK.CS16
    txt = ("import json, os, sys\np0 = sys.path[0]\nsys.path.insert(1, %r)\nimport cs_wire\nimport cs_case as CC\nimport cs_spinguard2 as G2\n"
           "G2.install()\nprint('JSON' + json.dumps(dict(p0=p0, job=list(cs_wire.job_entry()['cases']), "
           "cases={k: v for k, v in CC.CASES.items() if k.startswith('KHk')}, argv=sys.argv[1:], "
           "power_patched=CC.ljc._power.__name__ == 'power')))\nsys.exit(7)\n" % cs16)
    d, x = run_entry(txt, args=("--a", "1"))
    out = [ln for ln in x.stdout.splitlines() if ln.startswith("JSON")]
    r = json.loads(out[0][4:]) if out else {}
    new = [c for c, _k in KK.new_cases()]
    check("(c) child rc passed through (7) %s" % x.stderr[-300:], x.returncode == 7)
    check("(c) cs_case.CASES holds the 6 new cases (KH, kappa0)", all(
        (r.get("cases") or {}).get(c) == dict(flow="KH", kappa0=k) for c, k in KK.new_cases()))
    check("(c) the stock KH cases unchanged", all((r.get("cases") or {}).get(c) == dict(flow="KH", kappa0=k) for c, k in
                                                (("KHk0p0101_64", 0.0101), ("KHk0p0336_64", 0.0336))))
    check("(c) cs_wire.job_entry (ltj 'cs' job) lists them", all(c in r.get("job", []) for c in new))
    check("(c) sys.path[0] == the script's folder, argv passed", os.path.normcase(r.get("p0", "")) ==
          os.path.normcase(d) and r.get("argv") == ["--a", "1"])
    check("(c) cs_spinguard2.install patched ljc._power in the child", r.get("power_patched") is True)
    shutil.rmtree(d, ignore_errors=True)
    import cs
    cfg = KK.load_cfg(CFG)
    out = tempfile.mkdtemp(prefix="khk_b_")
    B = KK.build_tasks(cfg, out, new)
    check("(c) build: 4 tasks per case (setup, ref, prices, samples), setup through cs_spinguard2 + final on rc 2",
          len(B) == 24 and all(t.cmd[3] == "entry" for t in B) and all(
              t.cmd[4].endswith("cs_spinguard2.py") and t.env.get("BN_FINAL_ON_RC") == "2"
              for t in B if t.id.startswith("setup:")))
    check("(c) build deps: ref <- setup, prices <- setup, samples <- ref", all(
        (t.id.startswith("setup:") and not t.deps) or (t.id.startswith(("ref:", "prices:")) and t.deps ==
                                                       ["setup:" + t.id.split(":")[1]]) or
        (t.id.startswith("samples:") and t.deps == ["ref:" + t.id.split(":")[1]]) for t in B))
    V = KK.vtable_tasks(cfg, out, new)
    check("(c) V2 tables: 6, cs_table through entry, dts = QRUNGS min / mid / max", len(V) == 6 and all(
        t.cmd[4].endswith("cs_table.py") and t.cmd[-1] == "hermes:20,160,1280" for t in V))
    check("(c) driver registry: cs.CC.CASES has them", all(c in cs.CC.CASES for c in new))
    shutil.rmtree(out, ignore_errors=True)


def test_lock():
    cfg = KK.load_cfg(CFG)
    ok, why = LR.check_config(json.load(open(CFG)))
    check("(d) bn_lock_run.check_config accepts bn_config_khk.json %s" % why, ok)
    okl, rows = AP.lock_code_ok(cfg)
    check("(d) lock code == lock_code_sha256 (%d files)" % len(rows), okl)
    m = os.environ.get("BN_TEST_SWEEP10_MANIFEST")
    if m and os.path.isfile(m):
        mr = KK.manifest_rows(m, KK.SI)
        check("(d) every file of sweep10's CODE_SHA256_hl.txt identical here (%d files)" % len(mr),
              len(mr) > 50 and all(r["ok"] for r in mr))
    else:
        print("SKIP (d) sweep10 manifest: BN_TEST_SWEEP10_MANIFEST not set")
    c = os.path.join(KK.CODE, "bn_lock_run.py")
    T = KK.ladder_tasks(cfg, tempfile.gettempdir(), ["KHk0p006_64"])
    check("(d) ladder task = entry -> bn_lock_run.py run --config <this config>, final mark + fresh-dir env",
          all(t.cmd[3] == "entry" and t.cmd[4] == c and t.cmd[6:8] == ["--config", cfg["_path"]] and
              "BN_FINAL_MARK" in t.env and "BN_KHK_FRESH_DIR" in t.env and "HL_PRICE_TABLE" not in t.env for t in T))


def test_resume():
    d = tempfile.mkdtemp(prefix="khk_r_")
    try:
        r1 = os.path.join(d, "a", "plain")
        os.makedirs(r1)
        open(os.path.join(r1, "summary.json"), "w").write("{}")
        _d, x = run_entry("import sys\nsys.exit(0)\n", dict(BN_KHK_FRESH_DIR=r1))
        moved = [f for f in os.listdir(os.path.join(d, "a")) if f.startswith("plain.partial_")]
        check("(e) interrupted folder (summary, no bn_lock.json) moved aside and kept", not os.path.exists(r1) and
              len(moved) == 1 and os.path.isfile(os.path.join(d, "a", moved[0], "summary.json")))
        r2 = os.path.join(d, "b", "plain")
        os.makedirs(r2)
        for f in ("summary.json", "bn_lock.json"):
            open(os.path.join(r2, f), "w").write("{}")
        run_entry("import sys\nsys.exit(0)\n", dict(BN_KHK_FRESH_DIR=r2))
        check("(e) finished folder kept in place", os.path.isfile(os.path.join(r2, "bn_lock.json")))
        mk = os.path.join(d, "done", "t.final")
        run_entry("import sys\nsys.exit(3)\n", dict(BN_FINAL_MARK=mk, BN_FINAL_ON_RC="2"))
        check("(e) rc 3 not in BN_FINAL_ON_RC -> no final mark (cs9 may retry)", not os.path.exists(mk))
        _d, x = run_entry("import sys\nsys.exit(2)\n", dict(BN_FINAL_MARK=mk, BN_FINAL_ON_RC="2"))
        check("(e) rc 2 (spin-up refused) -> final mark: reported, never retried", x.returncode == 2 and
              os.path.exists(mk) and "not retried" in open(mk).read())
        cfg = KK.load_cfg(CFG)
        out = os.path.join(d, "run")
        new = [c for c, _k in KK.new_cases()]
        KK.wjson(os.path.join(out, "done", "spinsmoke.json"), dict(cases={c: dict(ok=c != new[0]) for c in new}))
        KK.wjson(os.path.join(out, "done", "build.json"), dict(cases={c: dict(built=c not in new[:2]) for c in new}))
        KK.wjson(os.path.join(out, "done", "smoke.json"), dict(cases={c: dict(ok=c != new[2]) for c in new}))
        check("(e) alive_cases: spin-smoke failure drops the case from build on; build failure from smoke on; smoke "
              "failure from the ladder only",
              KK.alive_cases(out, cfg, "build") == new[1:] and KK.alive_cases(out, cfg, "smoke") == new[2:]
              and KK.alive_cases(out, cfg, "vtable") == new[2:] and KK.alive_cases(out, cfg, "ladders") == new[3:])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_dry():
    d = tempfile.mkdtemp(prefix="khk_d_")
    try:
        x = subprocess.run([sys.executable, "-B", KK.ME, "dry", "--config", CFG, "--out", d], capture_output=True,
                           text=True, env=dict(os.environ, CS_CARD_MIB="46068"))
        p = json.load(open(os.path.join(d, "dry_plan.json")))
        check("(f) dry rc 0, every phase's packing OK, nothing launched %s" % x.stderr[-300:],
              x.returncode == 0 and p["ok"] and all(r["ok"] for r in p["packing"])
              and not os.path.exists(os.path.join(d, "log")))
        check("(f) phases in dry: spinsmoke, build, smoke, vtable, ladders",
              [r["phase"] for r in p["packing"] if r["kind"] in ("setup", "solver", "table")][:1] == ["spinsmoke"]
              and {r["phase"] for r in p["packing"]} == {"spinsmoke", "build", "smoke", "vtable", "ladders"})
        x = subprocess.run([sys.executable, "-B", KK.ME, "dry", "--config", CFG, "--out", d], capture_output=True,
                           text=True, env=dict(os.environ, CS_CARD_MIB="46068", BN_DRY_MF="0.095"))
        check("(f) ladders refused when 9 x cap does not fit (cap 0.095)", x.returncode == 2)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_tables():
    tree = os.environ.get("BN_TEST_CENSUS3_TREE")
    if not tree or not os.path.isdir(os.path.join(tree, "KHk0p0336_64")):
        print("SKIP (g): BN_TEST_CENSUS3_TREE not set")
        return
    cfg = KK.load_cfg(CFG)
    d = tempfile.mkdtemp(prefix="khk_t_")
    try:
        for c, _k in KK.new_cases():                        # census_3's KH 0.0336 runs stand in for each new case
            for n in os.listdir(os.path.join(tree, "KHk0p0336_64")):
                dst = KK.run_dir(os.path.join(d, "runs"), c, int(n[1:]))
                shutil.copytree(os.path.join(tree, "KHk0p0336_64", n, "plain"), dst)
                json.dump(dict(rc=6, n_steps=int(n[1:]) - 3), open(os.path.join(dst, "summary.json"), "w"))
                json.dump(dict(ok=True), open(os.path.join(dst, "bn_lock.json"), "w"))
                rw = json.load(open(os.path.join(dst, "row.json")))       # census_3 ran without the error at T
                rw.update(err_T_rel_l2=1.0e-7 / int(n[1:]), err_T_scheme_norm=2.0e-7 / int(n[1:]))
                json.dump(rw, open(os.path.join(dst, "row.json"), "w"))

        class A:
            out = d
        rc = KK.tables(A, cfg)
        r = json.load(open(os.path.join(d, "census", "khk_checks.json")))
        cen = list(csv.DictReader(open(os.path.join(d, "census", "census.csv"))))
        check("(g) 72 census rows (6 x 12), 60 ok, 12 eval rows 'missing run', class sums ok, 0 refused",
              r["n_census_rows"] == 72 and r["n_census_ok"] == 60 and r["class_sums_ok"] and not r["refused"]
              and sum(1 for x in cen if x["status"] == "missing run") == 12)
        check("(g) split column = NEW, classes alt17 columns filled", all(x["split"] == "NEW" for x in cen) and all(
            x["alt17_F"] != "" for x in cen if x["status"] == "ok"))
        check("(g) tables rc 0: every census row present (eval rows listed as missing run), checks ok", rc == 0 and r["ok"])
        lad = list(csv.DictReader(open(os.path.join(d, "census", "ladder.csv"))))
        st = r["ladder"]["by_status"]
        check("(g) ladder.csv: 168 rows, 60 ok (stand-ins), 108 not run, errors at T (both norms) read from row.json",
              len(lad) == 168 and st.get("ok") == 60 and st.get("not run") == 108 and all(
                  abs(float(x["err_T_rel_l2"]) * int(x["N"]) - 1e-7) < 1e-20 and
                  abs(float(x["err_T_scheme_norm"]) * int(x["N"]) - 2e-7) < 1e-20 for x in lad if x["status"] == "ok"))
        check("(g) lock_budget.csv written", os.path.isfile(os.path.join(d, "census", "lock_budget.csv")))
        hdr = open(os.path.join(d, "census", "census.csv")).readline().strip().split(",")
        check("(g) census.csv keeps the v1 schema", tuple(hdr) == BN.CENSUS_COLS)
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    test_config()
    test_plan()
    test_hook()
    test_lock()
    test_resume()
    test_dry()
    test_tables()
    print("== %d failed" % NFAIL[0])
    sys.exit(1 if NFAIL[0] else 0)
