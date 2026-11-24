"""test_pf10.py -- the sweep10 variant job ("HERM lock6 (exit rule on) + piece floor 1e-7", NOT the lock) on REAL modules, no
jax, one small process.  Inputs (fetched read-only copies of the ORCD files the job pins): PF10_LD13 (sweep10
price10_ld13c/runs10_ld13.csv), PF10_KBAR (price10_fallback_kbar/runs10_fallback_kbar.csv), PF10_CMP (cmp20 run_2
report/cost_at_targets.csv); PF10_DELIVERY (laptop only, TEST ONLY: the TGV delivery's cost_at_targets.csv with its
HERM (locked) cells).  Tests needing them skip without.
  pins       the fetched copies have the pinned shas
  locked     ld13_to_rbr: 129 herm_lock6 rows, 128 completed; costs / errors / fallbacks carried
  plan       112 runs, 12 identity controls (TGV: 184, 260; KH 0.0336: 320, 640), every fallback / incomplete rung in
  envelope   the locked envelope (cmp20_price.cost_at on the converted rows) == the TGV delivery's HERM (locked) costs,
             every case x norm x target; stand-in variant (= locked rows) -> new == locked in every cell; competitor
             costs read from cmp20's table for every cell
  child      pf10_job.child = hl_job10.child10 with pf10_run.py in place of hl_job10.py (same args, same env: cs16 case
             roots, HL_PRICE_TABLE = the RUN's staged copy)
  run        pf10_run.main with hl_job10.main stubbed to run_cs's wiring + a toy build: piece floor 1e-7 live, bn_lock.json
             live settings ok, bn_pf.json written; no jax -> rc 7 (x64 guard)
  price      wire10 restricts hl_job10's registries to herm_lock6 and this job's rungs
    python -B test_pf10.py"""
import csv
import json
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
sys.path.insert(0, os.path.join(SI, "integrators", "tests"))
sys.path.insert(1, CODE)
LD13, KBAR, CMP, DELIV = (os.environ.get(k) for k in ("PF10_LD13", "PF10_KBAR", "PF10_CMP", "PF10_DELIVERY"))
RES = []


def check(name, cond):
    RES.append((name, bool(cond)))
    print("%s  %s" % ("PASS" if cond else "FAIL", name), flush=True)


def have(*xs):
    return all(x and os.path.isfile(x) for x in xs)


def pins():
    import pf10_job as PJ10
    if not have(LD13, KBAR, CMP):
        print("SKIP pins")
        return
    check("pins: fetched ld13c / kbar / cmp20 copies == the pinned ORCD shas",
          PJ10.sha(LD13) == PJ10.LD13C_SHA and PJ10.sha(KBAR) == PJ10.KBAR_SHA and PJ10.sha(CMP) == PJ10.CMP20_SHA)


def locked_and_plan(d):
    import pf10_job as PJ10
    import pf10_price as PP
    import pf_job as PJ
    if not have(LD13, KBAR):
        print("SKIP locked / plan")
        return None, None
    rows = PP.ld13_to_rbr(LD13, KBAR)
    lc = os.path.join(d, "locked.csv")
    PP.write_rbr(rows, lc)
    raw = [r for r in csv.DictReader(open(LD13, newline="")) if r["arm"] == "herm_lock6"]
    x = [r for r in rows if r["case_code"] == "TGVk0p8_64" and r["N"] == 147][0]
    y = [r for r in raw if r["case"] == "TGVk0p8_64" and r["N"] == "147"][0]
    check("locked: %d rows (%d completed); TGV 0.8 N 147 cost / errors / fallbacks carried" % (
        len(rows), sum(1 for r in rows if r["completed"] == "yes")),
          len(rows) == 129 and sum(1 for r in rows if r["completed"] == "yes") == 128 and x["cost_feq"] == y["C"] and
          x["err_rel_l2"] == y["err_rel_l2"] and x["steps_fell_back"] == y["steps_fell_back"])
    plan = PJ10.make_plan(lc)
    ctl = sorted((r["case"], r["N"]) for r in plan["runs"] if r["control"])
    want = sorted([(c, n) for c in PJ10.CASES if c.startswith("TGV") for n in (184, 260)] +
                  [("KHk0p0336_64", 320), ("KHk0p0336_64", 640)])
    L = PJ.read_locked(lc)
    fbk = [k for k, r in L.items() if int(float(r["steps_fell_back"] or 0)) > 0 or not r["completed"].startswith("yes")]
    sel = set((r["case"], r["N"]) for r in plan["runs"])
    e = plan["estimate"]
    check("plan: %d runs, %d controls %s; every fallback / incomplete rung in; estimate controls %.2f h + rest %.2f h "
          "(longest %.2f h), total upper %.2f h" % (plan["n_runs"], plan["n_controls"], ctl, e["controls_wall_h"],
                                                    e["rest_wall_h"], e["longest_run_h"], e["total_wall_upper_h"]),
          plan["n_runs"] == 112 and ctl == want and all(k in sel for k in fbk))
    return lc, plan


def envelope(d, lc, plan):
    import pf10_job as PJ10
    import pf_tables as PT
    if lc is None or not have(CMP):
        print("SKIP envelope")
        return
    keys = set((r["case"], r["N"]) for r in plan["runs"])
    v = os.path.join(d, "variant.csv")
    with open(lc, newline="") as fh:
        rows = list(csv.DictReader(fh))
    with open(v, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows([r for r in rows if (r["case_code"], int(r["N"])) in keys])
    runs, env, rat, ck = PT.build(lc, v, CMP, plan, PJ10.cases_info(), PJ10.LABEL)
    check("envelope: stand-in variant (= locked rows) -> new == locked in all %d cells; repro check 'not here' (%s)" % (
        len(env), ck["locked_envelope_reproduces_delivery"]["ok"]),
          len(env) == 48 and all(e["cost_new"] == e["cost_locked"] for e in env) and
          ck["locked_envelope_reproduces_delivery"]["ok"] is None)
    miss = [(r["case_code"], r["norm"], r["target"], m) for r in rat for m in PT.COMPS if r["%s_cost" % m] is None]
    check("envelope: competitor cost read from cmp20's table in %d of %d cells (unreached: %s)" % (
        4 * len(rat) - len(miss), 4 * len(rat), miss[:4]), len(miss) < len(rat))
    if have(DELIV):
        dl = {}
        for r in csv.DictReader(open(DELIV, newline="", encoding="utf-8")):
            if r["method"] == "HERM (locked)":
                dl[(r["case_code"], r["norm"], float(r["target"]))] = float(r["cost"]) if r["cost"] else None
        bad = []
        for e in env:
            w_ = dl.get((e["case_code"], e["norm"], e["target"]))
            if not ((w_ is None and e["cost_locked"] is None) or (w_ is not None and e["cost_locked"] is not None and
                                                                   abs(w_ - e["cost_locked"]) <= 1e-9 * w_)):
                bad.append((e["case_code"], e["norm"], e["target"], e["cost_locked"], w_))
        check("envelope: locked HERM envelope from ld13c == the TGV delivery's HERM (locked) costs (%d cells, bad %s)" % (
            len(env), bad[:3]), not bad)
        dc = {}
        for r in csv.DictReader(open(DELIV, newline="", encoding="utf-8")):
            if r["method"] in PT.COMPS:
                dc[(r["case_code"], r["method"], r["norm"], float(r["target"]))] = float(r["cost"]) if r["cost"] else None
        def same(x, y):
            return (x is None and y is None) or (x is not None and y is not None and abs(x - y) <= 1e-12 * abs(y))
        badc = [(r["case_code"], m, r["norm"], r["target"]) for r in rat for m in PT.COMPS
                if not same(r["%s_cost" % m], dc.get((r["case_code"], m, r["norm"], r["target"])))]
        check("envelope: competitor costs from cmp20's ORCD table == the TGV delivery's to rel 1e-12 (float print; bad "
              "%s)" % badc[:3], not badc)
    else:
        print("SKIP delivery cross-check (PF10_DELIVERY unset)")
    rc = PJ10.analyse(lc, v, CMP, plan, os.path.join(d, "deliver"), None, None, "20991231")
    files = os.listdir(os.path.join(d, "deliver"))
    txt = open(os.path.join(d, "deliver", "README.md"), encoding="utf-8").read()
    check("envelope: analyse writes the 6 files, labels the variant (rc %d)" % rc,
          rc == 0 and len(files) == 6 and "Conduction sweep" in txt and "exit rule on" in txt)


def child():
    import pf10_job as PJ10
    import hl_job8 as J8
    cmd, env = PJ10.child("/RUN", "TGVk0p8_64", 130, "/RUN/runs10", 6)
    check("child: pf10_run.py in place of hl_job10.py, same args; env = child10's (cs16 roots, staged table)",
          cmd[2].endswith("pf10_run.py") and cmd[3:] == ["run", "--case", "TGVk0p8_64", "--N", "130", "--arm",
                                                         "herm_lock6", "--out-root", "/RUN/runs10", "--max-steps", "6"]
          and env["LTJ_CASE_ROOT"] == os.path.join(J8.CS16, "cases") and env["IL_REC_OFF"] == "1" and
          env["HL_PRICE_TABLE"] == os.path.join("/RUN", "inputs", "cs16", "tables", "TGVk0p8_64__main.json"))


def run_stub():
    import test_rhem3_phi_pretest as TP
    import pf10_run
    import pf_lock as PF
    import hl_job10 as J10
    import hl_driver as D
    D.code_paths()
    import nof_core as K
    from integrators.scheme import hermlocked as HL
    from integrators.scheme import rhem3 as R3
    saved = (HL.install, K.build_scheme_class, K.declared_overrides, J10.main)
    d = tempfile.mkdtemp(prefix="pf10_run_")
    try:
        PF.STATE.update(n_built=0, records=[], errors=[], last=None)
        o = dict(R3.RULES_G7, warm_start="off", fallback_schedule="halves", substep_net="off", preset="g10p")

        def fake_main(argv):                                  # run_cs's wiring + one toy build
            fl = D.flags_of("herm_lock6")
            HL.patch_nof_core(K, fl)
            D.declare_lock_overrides(K, fl)
            s = K.build_scheme_class(lambda: R3.RHEM3(TP.TB.ToyProb(), **o), R3.RHEM3, R3)
            rd = D.run_folder(d, "herm_lock6", "TGVk0p8_64", 130)
            os.makedirs(rd)
            json.dump(dict(floor_knobs=dict(s.floor_knobs), x64=True), open(os.path.join(rd, "row.json"), "w"),
                      default=str)
            fake_main.s = s
            return 0
        J10.main = fake_main
        rc = pf10_run.main(["run", "--case", "TGVk0p8_64", "--N", "130", "--arm", "herm_lock6", "--out-root", d])
        rd = D.run_folder(d, "herm_lock6", "TGVk0p8_64", 130)
        pf = json.load(open(os.path.join(rd, "bn_pf.json")))
        lk = json.load(open(os.path.join(rd, "bn_lock.json")))
        s = fake_main.s
        check("run: piece floor 1e-7 live on the lock6 scheme; bn_lock.json ok %s; bn_pf build ok; no jax -> rc %d "
              "(x64 guard), audit %s" % (lk.get("ok"), rc, pf.get("audit_why")),
              s.floor_knobs["piece_floor"] == 1e-7 and lk.get("ok") is True and pf["build_records"][0]["ok"] and
              rc == 7 and pf["audit_why"] == ["bn_pf.json not ok: None"] and "exit rule on" in pf["label"])
    finally:
        HL.install, K.build_scheme_class, K.declared_overrides, J10.main = saved
        shutil.rmtree(d, ignore_errors=True)


def price():
    import pf10_price as PP
    J8, J10 = PP.wire10({"TGVk0p8_64": [130, 184], "KHk0p0336_64": [6]})
    pr = sorted((r["case"], r["rung"], r["arm"]) for r in J10.plan_rows10("x"))
    check("price: hl_job10 registries = herm_lock6 x this job's rungs (%s)" % pr,
          pr == [("KHk0p0336_64", 6, "herm_lock6"), ("TGVk0p8_64", 130, "herm_lock6"), ("TGVk0p8_64", 184, "herm_lock6")]
          and J8.inputs_dir("/H", "TGVk0p8_64") == os.path.join("/H", "inputs", "cs16"))


def main():
    check("env: JAX_ENABLE_X64 not inherited (%r)" % os.environ.get("JAX_ENABLE_X64"), os.environ.get("JAX_ENABLE_X64")
          is None)
    d = tempfile.mkdtemp(prefix="pf10_test_")
    try:
        pins()
        lc, plan = locked_and_plan(d)
        envelope(d, lc, plan)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    child()
    run_stub()
    price()
    nf = sum(1 for _n, ok in RES if not ok)
    print("test_pf10: %d checks, %d failed" % (len(RES), nf))
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
