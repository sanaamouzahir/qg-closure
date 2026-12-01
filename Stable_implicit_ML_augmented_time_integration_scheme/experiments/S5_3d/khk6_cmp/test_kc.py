"""test_kc.py -- the six-KH comparator job on REAL modules (no jax, laptop or CPU job).
  plan            cmp20_plan's KH rule on the six cases: tasks, ids, N_first, ARK rungs == cmp20_plan.ark_ladder
  flags           kc_job.flags_lock6 (from hermlocked.py's source) == the lock6 flag set
  commands        every child goes through bn_khk.py entry with khk6_1's case roots; bn_khk entry registers the six
                  labels before cmp20_cmp / cs_wire import cs_case (a real subprocess, imports only)
  reprice         KC_FIXTURE (cmp20 run_2 KH kappa0 0.0336 records: ARK3 N 359, ARK4 N 172, RK3 N 9020 + broken N 5984,
                  its main + cmp20 tables) priced by kc_tables.cmp_rows == the TGV sweep delivery's costs
  herm            KC_HERM_CSV (the six-KH priced runs_by_rung.csv) -> 168 HERM rows, 159 completed, costs as priced
  deliver         kc_tables.main end to end on a synthetic RUN (fixture + HERM rows): files written, checks evaluated
    python -B test_kc.py   (env KC_FIXTURE = dir of the fetched fixture, KC_HERM_CSV; tests needing them skip without)"""
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import kc_job as KJ  # noqa: E402
import kc_tables as KT  # noqa: E402
import cmp20_plan as CPL  # noqa: E402

FIX = os.environ.get("KC_FIXTURE")
HERM_CSV = os.environ.get("KC_HERM_CSV")
# the TGV sweep delivery (tgv_highk_order_and_comparators_20261120/runs_all_methods.csv), KH kappa0 0.0336
WANT_0336 = {("ARK3", 359): 12967.221816, ("ARK4", 172): 11537.243878, ("RK3", 9020): 28888.971615}
FLOORS = {c: (1e-10, 1.2e-10) for c in KJ.CASES}


def dry_plan():
    return KJ.make_plan({c: (KJ.W_PIN[c], KJ.H_PIN[c]) + FLOORS[c] for c in KJ.CASES})


def test_plan():
    P = dry_plan()
    ids = [t["id"] for t in P["tasks"]]
    assert len(ids) == len(set(ids)) == 96, len(ids)
    for c in KJ.CASES:
        ts = [t for t in P["tasks"] if t["case"] == c]
        assert sum(1 for t in ts if t["kind"] == "explicit") == 2
        assert sum(1 for t in ts if t["kind"] == "extend") == 2
        for s in ("rk3", "rk4"):
            t = [x for x in ts if x["scheme"] == s][0]
            assert t["N_first"] == int(math.ceil(KJ.W_PIN[c] / CPL.DT_LIM_GUESS[s]))
        for s in ("ark3", "ark4"):
            Ns = sorted(t["N"] for t in ts if t["scheme"] == s and t["kind"] == "rung")
            assert Ns == CPL.ark_ladder("KH", s, KJ.KAPPA[c])[0], (c, s, Ns)
            assert max(Ns) <= CPL.NCAP[s] + 1          # cmp20_plan's own ceil (its KH 0.0336 plan has ARK3 N 6001)
            ext = [t for t in ts if t["scheme"] == s and t["kind"] == "extend"][0]
            assert sorted(ext["deps"]) == sorted(t["id"] for t in ts if t["scheme"] == s and t["kind"] == "rung")
        assert P["cases"][c]["group"] == "cs16" and P["cases"][c]["W"] == KJ.W_PIN[c]
    assert P["targets"] == [1e-6, 1e-7, 1e-8, 1e-9] and P["floor_stop"] == 5e-10
    e = P["estimate"]
    assert e["n_rungs"] == 72 and e["n_explicit"] == 12 and e["n_extend"] == 12
    assert 0 < e["pool_wall_hours"] < 24


def test_flags():
    assert KJ.flags_lock6() == dict(exit_rule=True, start_tol=True, exact_est_record=True, predictor_rational=False,
                                    no_quintic=False)


def test_commands():
    out = "/tmp/kc_run"
    P = dry_plan()
    d = tempfile.mkdtemp()
    try:
        with open(os.path.join(d, "plan.json"), "w") as fh:
            json.dump(P, fh)
        T = KJ.run_tasks(d) if _has_cs() else []
        for t in T:
            assert t.cmd[2] == KJ.BNK and t.cmd[3] == "entry" and t.cmd[4].endswith("cmp20_cmp.py"), t.cmd
            assert t.env["LTJ_CASE_ROOT"] == os.path.join(KJ.KHK, "cases") and                 t.env["G10P_SRC_OUT"] == os.path.join(KJ.KHK, "ref_out") and t.kind == "solver"
    finally:
        shutil.rmtree(d)
    assert KJ.entry("x.py", "a", 1)[2:5] == [KJ.BNK, "entry", "x.py"]
    del out


def _has_cs():
    try:
        import cs  # noqa: F401
        return True
    except Exception:                                                   # noqa: BLE001
        return False


def test_entry_registers_labels():
    """bn_khk.py entry -> a probe script that imports cmp20_cmp (wp_cmp, no jax) then cs_case; the six labels must be in
    cs_case.CASES with their kappa0"""
    d = tempfile.mkdtemp()
    try:
        probe = os.path.join(d, "probe.py")
        with open(probe, "w") as fh:
            fh.write("import sys, json\nsys.path.insert(1, %r)\nimport cmp20_cmp\nimport cs_case as CC\n"
                     "print(json.dumps({k: CC.CASES[k]['kappa0'] for k in CC.CASES if k.startswith('KHk0p0')}))\n"
                     % KJ.CMP20)
        r = subprocess.run([sys.executable, "-B", KJ.BNK, "entry", probe], capture_output=True, text=True, timeout=300,
                           cwd=KJ.SI)
        if r.returncode != 0 and ("No module named" in r.stderr and ("jax" in r.stderr or "numpy" in r.stderr)):
            print("  (skipped: %s)" % r.stderr.strip().splitlines()[-1])
            return
        assert r.returncode == 0, r.stderr[-2000:]
        got = json.loads(r.stdout.strip().splitlines()[-1])
        for c in KJ.CASES:
            assert got.get(c) == KJ.KAPPA[c], (c, got)
    finally:
        shutil.rmtree(d)


def fixture_run(d):
    """a synthetic RUN: the fixture's KH 0.0336 records as one case of a one-case plan"""
    shutil.copytree(os.path.join(FIX, "cmp"), os.path.join(d, "cmp"))
    os.makedirs(os.path.join(d, "inputs", "tables"))
    shutil.copy(os.path.join(FIX, "inputs", "tables", "KHk0p0336_64__main.json"), os.path.join(d, "inputs", "tables"))
    os.makedirs(os.path.join(d, "tables"))
    shutil.copy(os.path.join(FIX, "tables", "KHk0p0336_64__cmp20.json"), os.path.join(d, "tables"))
    c = "KHk0p0336_64"
    P = dict(targets=[1e-6, 1e-7, 1e-8, 1e-9], cases={c: dict(group="cs16", flow="KH", kappa0=0.0336, W=6732,
                                                               h=0.00011391856016490714, floor=1.51e-10,
                                                               floor_rel_l2=1.4e-10, floor_scheme=1.51e-10)},
             tasks=[dict(id="rk3__%s" % c, case=c, scheme="rk3", variant="cold", kind="explicit"),
                    dict(id="a3", case=c, scheme="ark3", variant="warm", kind="rung", N=359),
                    dict(id="a4", case=c, scheme="ark4", variant="warm", kind="rung", N=172)])
    with open(os.path.join(d, "plan.json"), "w") as fh:
        json.dump(P, fh)
    return P


def test_reprice():
    if not FIX:
        print("  (skipped: no KC_FIXTURE)")
        return
    d = tempfile.mkdtemp()
    try:
        P = fixture_run(d)
        rows = KT.cmp_rows(d, P)
        got = {(r["method"], r["N"]): r for r in rows}
        for k, want in WANT_0336.items():
            assert abs(got[k]["cost"] - want) <= 1e-6 * want, (k, got[k]["cost"], want)
            assert got[k]["completed"]
        assert got[("RK3", 5984)]["completed"] is False and got[("RK3", 5984)]["cost"] is None
        assert got[("ARK3", 359)]["solves_check"] is True
        r = got[("RK3", 9020)]
        assert 3.0 <= r["cost"] / float(r["steps"]) <= 4.0
    finally:
        shutil.rmtree(d)


def test_herm():
    if not HERM_CSV:
        print("  (skipped: no KC_HERM_CSV)")
        return
    d = tempfile.mkdtemp()
    try:
        os.makedirs(os.path.join(d, "inputs", "herm"))
        shutil.copy(HERM_CSV, os.path.join(d, "inputs", "herm", "runs_by_rung.csv"))
        P = dry_plan()
        rows = KT.herm_rows(d, P)
        assert len(rows) == 168 and sum(1 for r in rows if r["completed"]) == 159, len(rows)
        src = {(r["case_code"], int(r["N"])): r for r in csv.DictReader(open(HERM_CSV, newline=""))}
        for r in rows:
            s = src[(r["case_code"], r["N"])]
            if r["completed"]:
                assert r["cost"] == float(s["cost_feq"]) and r["eps_rel_l2"] == float(s["err_rel_l2"])
        lb = [r for r in rows if "lower bound" in r["run_flag"]]
        assert len(lb) == 21 + 9 or len([r for r in lb if r["completed"]]) == 21, len(lb)
        # cheapest HERM at 1e-9 rel l2 on KH 0.006 = the envelope's N 320 (15533 f, rel l2 1.37e-10)
        b = KT.cheapest([r for r in rows if r["case_code"] == "KHk0p006_64"], "eps_rel_l2", 1e-9)
        assert b["N"] == 320 and abs(b["cost"] - 15533.161412596406) < 1e-6, b
    finally:
        shutil.rmtree(d)


def test_deliver():
    if not (FIX and HERM_CSV):
        print("  (skipped: needs KC_FIXTURE and KC_HERM_CSV)")
        return
    d = tempfile.mkdtemp()
    try:
        P = fixture_run(d)
        os.makedirs(os.path.join(d, "inputs", "herm"))
        # the HERM table restricted to a fake 0.0336 case is not available: relabel KH 0.048's HERM rows as the case
        with open(HERM_CSV, newline="") as fh:
            rs = [r for r in csv.DictReader(fh) if r["case_code"] == "KHk0p048_64"]
        for r in rs:
            r["case_code"] = "KHk0p0336_64"
        with open(os.path.join(d, "inputs", "herm", "runs_by_rung.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0].keys()))
            w.writeheader()
            w.writerows(rs)
        os.makedirs(os.path.join(d, "checks"))
        with open(os.path.join(d, "checks", "khk6_listing_stage.json"), "w") as fh:
            json.dump({}, fh)
        with open(os.path.join(d, "checks", "herm_lock_audit.json"), "w") as fh:
            json.dump(dict(ok=True, n=168, n_ok=168, bad=[]), fh)
        os.makedirs(os.path.join(d, "done"))
        rc = KT.main(["--out", d, "--date", "20991231"])
        dst = os.path.join(d, "deliver", "kh_six_comparators_20991231")
        for f in ("runs_all_methods.csv", "targets.csv", "cost_at_targets.csv", "checks.json", "provenance.json",
                  "README.md"):
            assert os.path.isfile(os.path.join(dst, f)), f
        ck = json.load(open(os.path.join(dst, "checks.json")))
        assert ck["comparators_priced"]["ok"] and ck["rk_cost_per_step"]["ok"] and ck["ark_solves_check"]["ok"], ck
        tg = list(csv.DictReader(open(os.path.join(dst, "targets.csv"), newline="")))
        assert len(tg) == 8 and all(t["status"] == "usable" for t in tg)
        t6 = [t for t in tg if t["norm"] == "relative l2" and float(t["target"]) == 1e-6][0]
        # ARK3 N 359 is 2.09e-6 and ARK4 N 172 5.2e-6 (> 1e-6): not reached; RK3 N 9020 (9.2e-10) is
        assert t6["cheapest_ARK3"] == "" and t6["cheapest_RK3"] == "N 9020 cost 28889", t6
        assert rc in (0, 6)
        txt = open(os.path.join(dst, "README.md"), encoding="utf-8").read()
        assert "How cost is counted" in txt and "Cheapest method per target" in txt
    finally:
        shutil.rmtree(d)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)):
        try:
            fn()
            print("ok   %s" % name)
        except Exception as ex:                                        # noqa: BLE001
            import traceback
            fails += 1
            print("FAIL %s: %s: %s\n%s" % (name, type(ex).__name__, ex, traceback.format_exc()))
    print("%d failed" % fails)
    sys.exit(1 if fails else 0)
