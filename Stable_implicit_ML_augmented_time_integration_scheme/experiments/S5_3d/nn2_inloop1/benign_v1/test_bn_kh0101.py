"""test_bn_kh0101.py -- laptop tests of the KH kappa0 0.0101 job on the REAL modules (bn_census, bn_census_join, bn_herm,
cs, cs9; no jax, no GPU):
 (a) config: bn_config_kh0101 == the census config except build_optional's flag + the kh0101 block; a changed gate
     value, a second build_optional change or a wrong base sha are refused
 (b) guard: bn_herm_guard on bn_herm's real BOX / make_hook wrapping: clean passes kept (last clean state), a NaN scalar
     or a NaN iterate aborts (BnNonFinite, a BaseException), the abort writes bn_scalars.csv / bn_guard.json /
     bn_last_clean_u.npy / the pool's .final marker, main() returns 9; a clean main() returns bn_herm's rc
 (c) packing: cs9.packing_ok on the config's plan (runs 10 x 0.075, build 2 x 0.1, smoke 2 x 0.075) passes, 10 x 0.085
     is refused; the dry mode lists every phase's tasks and writes dry_plan.json (rc 0)
 (d) tables, when BN_TEST_CENSUS3_TREE points at the fetched raw census_3 runs (<case>/N<NNNN>/plain/{solves,steps,
     bn_scalars}.csv): census_3 + a stand-in case (KH 0.0336's runs copied under the 0.0101 label) -> the reproduction
     check gives the delivered census_v2_scalars_joined sha256 (config), the other 9 cases' rows are identical, the
     case's 10 rows are 'ok'; a guard-aborted rung is excluded and listed in guard_aborts.csv
    python -B test_bn_kh0101.py"""
import copy
import csv
import json
import math
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import bn_census as BN  # noqa: E402
import bn_herm as BH  # noqa: E402
import bn_herm_guard as G  # noqa: E402
import bn_kh0101 as KH  # noqa: E402

CFG = os.path.join(HERE, "bn_config_kh0101.json")
BASE = os.path.join(HERE, "bn_config.json")
NFAIL = [0]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NFAIL[0] += 1


def test_config():
    cfg, base = BN.load_cfg(CFG), BN.load_cfg(BASE)
    ok, rec = KH.check_config(cfg, base)
    check("(a) config == census config except the flag + kh0101 block: diff %s" % rec["diff"], ok)
    check("(a) census config sha is 5276c3c8", base["_sha256"].startswith("5276c3c8"))
    c2 = copy.deepcopy(cfg)
    c2["gate"]["G3_q_lower"] = 0.3
    check("(a) a changed gate value is refused", not KH.check_config(c2, base)[0])
    c3 = copy.deepcopy(cfg)
    c3["build_optional"]["other"] = True
    check("(a) a second build_optional change is refused", not KH.check_config(c3, base)[0])
    c4 = copy.deepcopy(cfg)
    c4["ladders"]["KH"] = c4["ladders"]["KH"][:-1]
    check("(a) a changed ladder is refused", not KH.check_config(c4, base)[0])
    b2 = dict(base, _sha256="0" * 64)
    check("(a) a wrong base sha is refused", not KH.check_config(cfg, b2)[0])
    check("(a) KH ladder = the census KH ladder (10 rungs)", BN.rungs_of(cfg, "KH") == BN.rungs_of(base, "KH")
          and len(BN.rungs_of(cfg, "KH")) == 10)


def _reset():
    BH.BOX.update(rows=[], err=[], n_events=0, sch=None, h=None, dt=None)
    G.GUARD.update(clean_u=None, clean_at=None, n_checked=0, tripped=None, xp=None)


def _fake_hook0(vals):
    """a stand-in for bn_herm's own hook: appends one bn_herm row per full pass k >= 1 (values from vals[k])"""
    def make_hook0(sch, rec, r0):
        def hook(ev):
            if ev.get("ev") == "pass" and ev.get("kind") == "full" and int(ev.get("k", 0)) >= 1:
                BH.BOX["n_events"] += 1
                v = vals[int(ev["k"])]
                BH.BOX["rows"].append(dict(step=None, solve=None, k=int(ev["k"]), h=0.1, dt=0.1,
                                           **{c: float(v) for c in G.SC}))
        return hook
    return make_hook0


class _Sch:
    class p:
        xp = np


def test_guard():
    _reset()
    hk = G.guarded(_fake_hook0({1: 0.5, 2: 0.25, 3: float("nan")}))(_Sch, None, None)
    u1, u2 = np.ones((5, 2, 2, 2)), 2 * np.ones((5, 2, 2, 2))
    hk(dict(ev="begin", kind="full", h=0.1))
    hk(dict(ev="pass", kind="full", k=1, u=u1))
    hk(dict(ev="pass", kind="full", k=2, u=u2))
    check("(b) clean passes: last clean state = pass 2's iterate", G.GUARD["clean_u"] is u2
          and G.GUARD["clean_at"]["k"] == 2 and G.GUARD["n_checked"] == 2)
    hk(dict(ev="pass", kind="piece", k=3, u=u2))
    check("(b) piece passes are not guarded (bn_herm records full steps only)", G.GUARD["n_checked"] == 2)
    try:
        hk(dict(ev="pass", kind="full", k=3, u=u2))
        tripped = False
    except G.BnNonFinite:
        tripped = True
    check("(b) a NaN scalar aborts (BnNonFinite, a BaseException)", tripped and issubclass(G.BnNonFinite, BaseException)
          and not issubclass(G.BnNonFinite, Exception))
    check("(b) the trip record names the 7 channels and keeps pass 2 as last clean",
          G.GUARD["tripped"]["nonfinite_scalars"] == list(G.SC) and G.GUARD["clean_at"]["k"] == 2)
    _reset()
    hk = G.guarded(_fake_hook0({1: 0.5}))(_Sch, None, None)
    ub = np.ones((5, 2, 2, 2))
    ub[0, 0, 0, 0] = np.nan
    try:
        hk(dict(ev="pass", kind="full", k=1, u=ub))
        tripped = False
    except G.BnNonFinite:
        tripped = True
    check("(b) a NaN iterate with finite scalars aborts", tripped and G.GUARD["tripped"]["u_finite"] is False)


def test_guard_main():
    d = tempfile.mkdtemp(prefix="bnkh_g_")
    try:
        argv = ["run", "--case", "KHk0p0101_64", "--N", "151", "--arm", "plain", "--out", d, "--no-save", "--no-eps"]
        mk = os.path.join(d, "done", "census_X.final")
        os.environ["BN_FINAL_MARK"] = mk
        m0, mh0 = BH.main, BH.make_hook

        def fake_main(av):                      # bn_herm.main's role: the solver calls the (patched) hook
            assert av == argv, av
            hk = BH.make_hook(_Sch, None, None)
            hk(dict(ev="pass", kind="full", k=1, u=np.ones((5, 2, 2, 2))))
            hk(dict(ev="pass", kind="full", k=2, u=np.ones((5, 2, 2, 2))))
            return 0
        BH.main, BH.make_hook = fake_main, _fake_hook0({1: 0.5, 2: 0.25})
        _reset()
        rc = G.main(list(argv))
        check("(b) clean main(): bn_herm's rc passed through, no guard files", rc == 0 and not os.path.exists(mk))
        BH.make_hook = _fake_hook0({1: 0.5, 2: float("inf")})
        _reset()
        rc = G.main(list(argv))
        rd = os.path.join(d, "KHk0p0101_64", "N0151", "plain")
        g = json.load(open(os.path.join(rd, "bn_guard.json")))
        rows = list(csv.DictReader(open(os.path.join(rd, "bn_scalars.csv"))))
        arr = np.load(os.path.join(rd, "bn_last_clean_u.npy"))
        check("(b) aborting main(): rc 9, .final marker, bn_guard.json, 2 rows written, last clean state saved",
              rc == 9 and os.path.exists(mk) and g["aborted"] and len(rows) == 2 and g["last_clean"]["k"] == 1
              and g["last_clean_state"]["saved"] and arr.shape == (5, 2, 2, 2)
              and json.load(open(os.path.join(rd, "bn_herm.json")))["rc"] == 9)
    finally:
        BH.main, BH.make_hook = m0, mh0
        os.environ.pop("BN_FINAL_MARK", None)
        shutil.rmtree(d, ignore_errors=True)


def test_packing_and_dry():
    import cs9
    cfg = BN.load_cfg(CFG)
    k = cfg["kh0101"]
    card = 46068.0
    check("(c) runs 10 x 0.075 passes the cs9 check", cs9.packing_ok(k["runs_nproc"], k["mf"]["solver"], card)[0])
    check("(c) 10 x 0.085 (census cap) would be refused", not cs9.packing_ok(10, 0.085, card)[0])
    check("(c) build 2 x 0.1 and smoke 2 x 0.075 pass", cs9.packing_ok(k["build_nproc"], k["mf"]["prices"], card)[0]
          and cs9.packing_ok(k["smoke"]["nproc"], k["mf"]["solver"], card)[0])
    check("(c) every cap <= 0.9", all(float(v) <= 0.9 for v in k["mf"].values()))
    d = tempfile.mkdtemp(prefix="bnkh_dry_")
    try:
        os.environ["CS_CARD_MIB"] = "46068"
        rc = KH.main(["dry", "--config", CFG, "--base-config", BASE, "--out", d])
        p = json.load(open(os.path.join(d, "dry_plan.json")))
        T = KH.runs_tasks(d, cfg)
        S = KH.smoke_tasks(d, cfg)
        Bt = KH.build_tasks(d, cfg)
        check("(c) dry rc 0, plan ok", rc == 0 and p["ok"])
        check("(c) runs: 10 tasks, guarded entry, census_3 argv (run --case --N --arm plain --no-save --no-eps)",
              len(T) == 10 and all(os.path.basename(t.cmd[2]) == "bn_herm_guard.py" and t.cmd[3:5] == ["run", "--case"]
                                   and t.cmd[5] == "KHk0p0101_64" and "--no-eps" in t.cmd for t in T))
        check("(c) runs env: the case roots of THIS run + NOF_OUT + the .final marker + IL_REC_OFF",
              all(t.env["LTJ_CASE_ROOT"] == os.path.join(d, "cases") and t.env["G10P_SRC_OUT"] == os.path.join(d, "ref_out")
                  and t.env["G10P_PRICE_ROOT"] == os.path.join(d, "prices") and t.env["IL_REC_OFF"] == "1"
                  and t.env["BN_FINAL_MARK"].endswith(t.id + ".final") for t in T))
        check("(c) smoke: guarded vs census_3 entry, rung 151, --max-steps 5",
              [os.path.basename(t.cmd[2]) for t in S] == ["bn_herm_guard.py", "bn_herm.py"]
              and all(t.cmd[t.cmd.index("--N") + 1] == "151" and t.cmd[-2:] == ["--max-steps", "5"] for t in S))
        ids = [t.id for t in Bt]
        check("(c) build: setup -> ref, prices; setup through cs_spinguard2 with no --wait-rc / override",
              ids == ["setup:KHk0p0101_64", "ref:KHk0p0101_64", "prices:KHk0p0101_64"]
              and os.path.basename(Bt[0].cmd[2]) == "cs_spinguard2.py" and "--wait-rc" not in Bt[0].cmd
              and Bt[1].deps == ["setup:KHk0p0101_64"] and Bt[2].deps == ["setup:KHk0p0101_64"])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_tables():
    tree = os.environ.get("BN_TEST_CENSUS3_TREE")
    if not tree or not os.path.isdir(tree):
        print("SKIP (d) tables: BN_TEST_CENSUS3_TREE not set")
        return
    cfg = BN.load_cfg(CFG)
    d = tempfile.mkdtemp(prefix="bnkh_tab_")
    try:
        c3 = os.path.join(d, "census_3")
        shutil.copytree(tree, os.path.join(c3, "solver", "HERM"))
        run = os.path.join(d, "run")
        for n in BN.rungs_of(cfg, "KH"):         # stand-in case: KH 0.0336's raw runs under the 0.0101 label
            src = os.path.join(tree, "KHk0p0336_64", "N%04d" % n, "plain")
            dst = KH.run_dir(run, "KHk0p0101_64", n)
            shutil.copytree(src, dst)
            open(os.path.join(dst, "summary.json"), "w").write("{}")

        class A:
            out, census3 = run, c3
        base = BN.load_cfg(BASE)
        rc = KH.stage(A, cfg, base)
        st = json.load(open(os.path.join(run, "checks", "stage.json")))
        check("(d) stage on the census_3 copy: rc 0, 90 runs", rc == 0 and st["census3_runs"] == 90)
        rc = KH.tables(A, cfg, base)
        r = json.load(open(os.path.join(run, "census", "kh0101_checks.json")))
        check("(d) census_3 join rc 0 and the case's 10 rungs joined", r["census3_join_rc"] == 0
              and len(r["case_rungs_joined"]) == 10)
        check("(d) reproduction == delivered census_v2_scalars_joined (steps, census, c4, c5 sha256)", r["v2_repro"]["ok"])
        check("(d) other 9 cases' rows identical in all four tables", all(v["identical_other"]
                                                                          for v in r["cross_check"].values()))
        check("(d) the case's 10 census rows 'ok', steps > 0, rc 0", rc == 0 and len(r["case_rows"]) == 10 and all(
            x["status"] == "ok" and int(x["steps"]) > 0 for x in r["case_rows"]))
        cc = [x for x in csv.DictReader(open(os.path.join(run, "census", "census.csv"))) if x["case"] == "KHk0p0101_64"]
        c36 = [x for x in csv.DictReader(open(os.path.join(run, "census", "census.csv"))) if x["case"] == "KHk0p0336_64"]
        same = all({k: v for k, v in a.items() if k not in ("case", "kappa0", "split")} ==
                   {k: v for k, v in b.items() if k not in ("case", "kappa0", "split")} for a, b in zip(cc, c36))
        check("(d) stand-in rows equal KH 0.0336's in every count column (same runs, other label)", same and len(cc) == 10)
        c5 = [x for x in csv.DictReader(open(os.path.join(run, "census", "c5.csv"))) if x["case"] == "KHk0p0101_64"]
        check("(d) C5 has the TEST case's rows (7 channels)", len(c5) == 7)
        hdr = {f: open(os.path.join(run, "census", f)).readline() for f in KH.CMP_FILES}
        dl = os.environ.get("BN_TEST_V2_DIR")
        if dl and os.path.isdir(dl):
            check("(d) headers == the delivered census_v2 headers (schema)", all(
                hdr[f] == open(os.path.join(dl, f)).readline() for f in KH.CMP_FILES))
        # a guard-aborted rung
        g = KH.run_dir(run, "KHk0p0101_64", 192)
        json.dump(dict(aborted=True, tripped=dict(k=3, step=7, solve=9, nonfinite_scalars=["ch20"], u_finite=True),
                       last_clean_state=dict(path="x.npy")), open(os.path.join(g, "bn_guard.json"), "w"))
        shutil.rmtree(os.path.join(run, "joined"))
        rc = KH.tables(A, cfg, base)
        r = json.load(open(os.path.join(run, "census", "kh0101_checks.json")))
        rows = {x["rung"]: x["status"] for x in r["case_rows"]}
        check("(d) aborted rung excluded, listed in guard_aborts.csv, row 'missing run', other checks still hold",
              rows["192"] == "missing run" and len(r["case_guard_aborts"]) == 1 and r["v2_repro"]["ok"]
              and os.path.isfile(os.path.join(run, "census", "guard_aborts.csv")) and not r["all_rungs_ok"])
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    test_config()
    test_guard()
    test_guard_main()
    test_packing_and_dry()
    test_tables()
    print("== %d failed" % NFAIL[0])
    sys.exit(1 if NFAIL[0] else 0)
