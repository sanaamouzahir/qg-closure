"""test_pf.py -- the variant job "HERM lock6 + piece floor 1e-7" on REAL modules (no jax; laptop, one small process).
  toy        the production RHEM3 / hermlocked on the 24-point numpy toy (integrators/tests harness, march3): lock6 vs the
             variant (pf_lock.install_pf).  No fallback -> bit for bit equal (states, counters, ledger, e_log, passes,
             accepted states); with fallbacks -> every variant piece stops at |D| <= 1e-7 nu, the lock's at 3e-10 nu, and
             the variant spends fewer piece passes; floor knobs / options differ ONLY in piece_floor
  assert     the run-start assertion refuses a non-lock scheme (flags off) and a second changed knob
  wrap       pf_lock.patch_lock_install: hermlocked.make (-> install by its global name) yields the variant; restored after
  override   pf_lock.declare_pf_override adds exactly 'piece_floor' to nof's skip set
  plan       pf_job.plan_from_locked on the delivered locked table (PF_LOCKED_CSV): 148 runs, 14 controls, every fallback /
             incomplete rung in, every control a completed no-fallback run, next-2-finer rule
  controls   pf_job.compare_controls: identical rows pass, one changed cost fails (bit check off: no run folders here)
  tables     pf_tables on a stand-in variant = the locked rows at the planned rungs: the new envelope == the locked one in
             every cell, the locked envelope == the comparator delivery (PF_CMP_DIR) cell for cell, the ratios == its
             ratios_all_targets.csv; and a synthetic cheap variant rung is picked up and labelled 'variant'
  price      pf_price.filter_runs_csv keeps only the rungs run
    python -B test_pf.py   (env PF_LOCKED_CSV, PF_CMP_DIR; tests needing them skip without; run with JAX_ENABLE_X64 unset)"""
import csv
import os
import shutil
import sys
import tempfile
import types

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
sys.path.insert(0, os.path.join(SI, "integrators", "tests"))
sys.path.insert(1, CODE)
LOCKED_CSV = os.environ.get("PF_LOCKED_CSV")
CMP_DIR = os.environ.get("PF_CMP_DIR")
RES = []


def check(name, cond):
    RES.append((name, bool(cond)))
    print("%s  %s" % ("PASS" if cond else "FAIL", name), flush=True)


# ------------------------------------------------------------------------------------------------ toy (numpy)
def toy():
    import test_rhem3_phi_pretest as TP
    from integrators.scheme import rhem3 as R3
    from integrators.scheme import hermlocked as HL
    import pf_lock as PF
    check("toy: jax not imported by rhem3 / hermlocked / pf_lock", "jax" not in sys.modules)

    def factory(variant):
        class F(object):
            def __new__(cls, prob, **o):
                s = HL.make(prob, HL.FLAGS_LOCK6, **o)
                if variant:
                    PF.install_pf(s)
                F.last = s
                return s
        return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)

    G10P = dict(preset="g10p")
    n_id = n_pc = 0
    pp_lock = pp_var = 0
    early = 0
    for rej, dt in TP.RUNS + (((0, 3, 6, 9), 0.9), ((1, 4, 7), 0.25)):
        a = TP.march(factory(False), G10P, dt, reject=rej)
        b = TP.march(factory(True), G10P, dt, reject=rej)
        sa, sb = a[0], b[0]
        dk = sorted(k for k in set(sa.floor_knobs) | set(sb.floor_knobs) if sa.floor_knobs.get(k) != sb.floor_knobs.get(k))
        do = sorted(k for k in set(sa.o) | set(sb.o) if sa.o.get(k) != sb.o.get(k))
        check("toy (reject %s, dt %s): floor knobs differ only in %s, options only in %s" % (list(rej), dt, dk, do),
              dk == ["piece_floor"] and do == ["piece_floor"] and sb.floor_knobs["piece_floor"] == 1e-7 and
              sa.floor_knobs["piece_floor"] == 3e-10)
        if not sa.piece_log:
            ok, why = TP.same(a, b, knobs="skip")
            check("toy (reject %s, dt %s): no fallback piece -> variant == lock bit for bit (%s)" % (list(rej), dt, why or
                                                                                                   "identical"), ok)
            n_id += 1
            continue
        n_pc += 1
        okL = all((not x.get("v3_passes")) or not x.get("ok", True) or
                  x["v3_passes"][-1]["D_over_nu"] <= 3e-10 * (1 + 1e-12) for x in sa.piece_log)
        stopsV = [x["v3_passes"][-1]["D_over_nu"] for x in sb.piece_log if x.get("v3_passes")]
        okV = all(v <= 1e-7 * (1 + 1e-12) or not x.get("ok", True)
                  for v, x in zip(stopsV, [x for x in sb.piece_log if x.get("v3_passes")]))
        e = sum(1 for v in stopsV if v > 3e-10)
        early += e
        la = sum(len(x.get("v3_passes", [])) for x in sa.piece_log)
        lb = sum(len(x.get("v3_passes", [])) for x in sb.piece_log)
        pp_lock += la
        pp_var += lb
        check("toy (reject %s, dt %s): %d / %d pieces; lock pieces stop at <= 3e-10 nu (%s), variant at <= 1e-7 nu (%s), "
              "%d variant pieces stopped above 3e-10 nu; piece passes lock %d, variant %d" % (
                  list(rej), dt, len(sa.piece_log), len(sb.piece_log), okL, okV, e, la, lb), okL and okV)
    check("toy: %d no-fallback runs identical, %d fallback runs; variant piece passes %d < lock %d; %d early stops" % (
        n_id, n_pc, pp_var, pp_lock, early), n_id >= 1 and n_pc >= 1 and pp_var < pp_lock and early > 0)


def assert_rule():
    import test_rhem3_phi_pretest as TP
    from integrators.scheme import hermlocked as HL
    from integrators.scheme import rhem3 as R3
    import pf_lock as PF
    prob = TP.TB.ToyProb()
    o = dict(R3.RULES_G7, warm_start="off", fallback_schedule="halves", substep_net="off", preset="g10p")
    s = HL.make(prob, HL.FLAGS_LOCK6, **o)
    rec = PF.install_pf(s)
    check("assert: lock6 scheme accepted, record ok, piece floor 1e-7 live (option and knob), lock's own 3e-10 recorded",
          rec["ok"] and s.floor_knobs["piece_floor"] == 1e-7 and s.o["piece_floor"] == 1e-7 and
          rec["piece_floor_lock"] == 3e-10 and s.hl_tags.get("not_the_lock") is True and PF.install_pf(s) is rec)
    s2 = HL.make(prob, HL.FLAGS_TODAY, **o)
    try:
        PF.install_pf(s2)
        bad = False
    except AssertionError as ex:
        bad = "FLAGS_LOCK6" in str(ex)
    check("assert: a scheme without the lock6 flags is refused", bad)
    s3 = HL.make(prob, HL.FLAGS_LOCK6, **o)
    fk0, o0 = dict(s3.floor_knobs), dict(s3.o)
    s3.floor_knobs["piece_floor"] = s3.o["piece_floor"] = 1e-7
    s3.floor_knobs["inexact_eta"] = 0.2
    try:
        PF.assert_pf(s3, fk0, o0)
        bad = False
    except AssertionError as ex:
        bad = "inexact_eta" in str(ex)
    check("assert: a second changed floor knob is refused", bad)


def wrap():
    import test_rhem3_phi_pretest as TP
    from integrators.scheme import hermlocked as HL
    from integrators.scheme import rhem3 as R3
    import pf_lock as PF
    inst0 = HL.install
    try:
        PF.patch_lock_install()
        prob = TP.TB.ToyProb()
        o = dict(R3.RULES_G7, warm_start="off", fallback_schedule="halves", substep_net="off", preset="g10p")
        n0 = PF.STATE["n_built"]
        s = HL.make(prob, HL.FLAGS_LOCK6, **o)
        check("wrap: hermlocked.make through the wrapped install -> piece floor 1e-7, recorded (%d built)" % (
            PF.STATE["n_built"] - n0), s.floor_knobs["piece_floor"] == 1e-7 and PF.STATE["n_built"] == n0 + 1 and
              getattr(HL.install, "_pf_wrapped", False) and PF.patch_lock_install() is HL)
    finally:
        HL.install = inst0
    check("wrap: hermlocked.install restored", not getattr(HL.install, "_pf_wrapped", False))


def child_wiring():
    """pf_run's hooks on the REAL run modules (bn_lock_run, hl_driver, nof_core, hermlocked), wired in run_cs's own order
    (hermlocked.patch_nof_core, hl_driver.declare_lock_overrides, then nof_core.build_scheme_class); the solver itself
    (jax) is replaced by the numpy toy problem.  Then pf_run.main end to end with bn_lock_run.run stubbed to that build:
    without jax the x64 guard must refuse (rc 7) and bn_pf.json must still record the (ok) build assertion."""
    import test_rhem3_phi_pretest as TP
    import pf_run
    import pf_lock as PF
    import bn_lock_run as BL
    import hl_driver as D
    D.code_paths()
    import nof_core as K
    from integrators.scheme import hermlocked as HL
    from integrators.scheme import rhem3 as R3
    saved = (HL.install, K.build_scheme_class, K.declared_overrides, BL.run)
    d = tempfile.mkdtemp(prefix="pf_child_")
    try:
        PF.STATE.update(n_built=0, records=[], errors=[])          # a fresh child process starts from zero
        PF.patch_lock_install()
        PF.declare_pf_override(K)
        fl = D.flags_of("herm_lock6")
        o = dict(R3.RULES_G7, warm_start="off", fallback_schedule="halves", substep_net="off", preset="g10p")

        def fake_run(a, cfg):                         # = run_cs's wiring lines, then one scheme build
            HL.patch_nof_core(K, fl)
            D.declare_lock_overrides(K, fl)
            s = K.build_scheme_class(lambda: R3.RHEM3(TP.TB.ToyProb(), **o), R3.RHEM3, R3)
            rd = BL.run_dir(a.out_root, a.case, a.N, a.max_steps)
            os.makedirs(rd)
            import json
            live = BL.live_settings(s)
            live.update(config_sha256=cfg.get("_sha256"), use_nn1=cfg["use_nn1"], twin_predictor=cfg["twin"]["predictor"])
            json.dump(live, open(os.path.join(rd, "bn_lock.json"), "w"), default=str)   # = bn_lock_run.run's record
            json.dump(dict(floor_knobs=dict(s.floor_knobs), x64=True), open(os.path.join(rd, "row.json"), "w"),
                      default=str)
            fake_run.s = s
            return 0
        BL.run = fake_run
        cfgp = os.path.join(SI, "experiments", "S5_3d", "nn2_inloop1", "benign_v1", "bn_config_khk.json")
        rc = pf_run.main(["run", "--config", cfgp, "--case", "KHk0p048_64", "--N", "160", "--out-root", d])
        s = fake_run.s
        skip = K.declared_overrides("plain", False)
        check("child: real nof_core / hermlocked / hl_driver wiring -> lock6 + piece floor 1e-7 on the built scheme; nof "
              "skip set %s" % sorted(skip), s.floor_knobs["piece_floor"] == 1e-7 and dict(s.hl_flags) == dict(HL.FLAGS_LOCK6)
              and s.r4_exit_budget == 19 and s.floor_knobs["start_tol"] == 3e-10 and skip == {"piece_floor", "start_tol"})
        import json
        pf = json.load(open(os.path.join(BL.run_dir(d, "KHk0p048_64", 160, None), "bn_pf.json")))
        lk = json.load(open(os.path.join(BL.run_dir(d, "KHk0p048_64", 160, None), "bn_lock.json")))
        check("child: bn_lock.json live settings ok (lock6, quintic, exit rule) = %s" % lk.get("ok"), lk.get("ok") is True)
        check("child: no jax here -> x64 guard refuses (rc %d, x64 %r); build record ok %s, 1 scheme" % (
            rc, pf["jax_enable_x64"], pf["build_records"][0]["ok"]),
              rc == 7 and pf["ok"] is False and pf["build_records"][0]["ok"] and pf["n_schemes_built"] == 1 and
              pf["audit_why"] == ["bn_pf.json not ok: None"])
    finally:
        HL.install, K.build_scheme_class, K.declared_overrides, BL.run = saved
        shutil.rmtree(d, ignore_errors=True)


def override():
    import pf_lock as PF
    K = types.SimpleNamespace(declared_overrides=lambda arm, net: {"start_tol"})
    PF.declare_pf_override(K)
    PF.declare_pf_override(K)
    check("override: nof skip set gains exactly piece_floor", K.declared_overrides("plain", False) ==
          {"start_tol", "piece_floor"})


# ------------------------------------------------------------------------------------------------ plan / controls
def plan():
    if not LOCKED_CSV:
        print("SKIP plan (PF_LOCKED_CSV unset)")
        return None
    import pf_job as PJ
    L = PJ.read_locked(LOCKED_CSV)
    P = PJ.plan_from_locked(L)
    runs = P["runs"]
    ctl = sorted((r["case"], r["N"]) for r in runs if r["control"])
    want_ctl = sorted([("KHk0p006_64", 246), ("KHk0p006_64", 271), ("KHk0p012_64", 271), ("KHk0p012_64", 320),
                       ("KHk0p015_64", 226), ("KHk0p015_64", 271), ("KHk0p015_64", 320), ("KHk0p019_64", 246),
                       ("KHk0p019_64", 271), ("KHk0p024_64", 246), ("KHk0p024_64", 271), ("KHk0p048_64", 226),
                       ("KHk0p048_64", 320), ("KHk0p048_64", 640)])
    sel = set((r["case"], r["N"]) for r in runs)
    fbk = [k for k, r in L.items() if int(float(r["steps_fell_back"] or 0)) > 0 or not r["completed"].startswith("yes")]
    check("plan: %d runs, %d controls; per case %s" % (len(runs), len(ctl), {c: v["n_runs"] for c, v in P["cases"].items()}),
          len(runs) == 148 and ctl == want_ctl)
    check("plan: every locked rung with a fallback or not completed is in (%d)" % len(fbk), all(k in sel for k in fbk))
    check("plan: every control is a completed locked run with 0 fallback steps",
          all(L[k]["completed"].startswith("yes") and int(float(L[k]["steps_fell_back"])) == 0 for k in ctl))
    check("plan: the 2 finer rungs per case are controls", all(r["control"] for r in runs if r["finer_control"]) and
          sum(1 for r in runs if r["finer_control"]) == 12)
    e = PJ.estimate(P)
    check("plan: wall estimate (upper) controls %.2f h + rest %.2f h; longest run %.2f h; total <= %.2f h" % (
        e["controls_wall_h"], e["rest_wall_h"], e["longest_run_h"], e["total_wall_upper_h"]), 0 < e["total_wall_upper_h"] < 12)
    return P


def controls(P):
    if P is None:
        print("SKIP controls")
        return
    import pf_job as PJ
    L = PJ.read_locked(LOCKED_CSV)
    pf_rows = {k: dict(v) for k, v in L.items() if any(r["control"] and (r["case"], r["N"]) == k for r in P["runs"])}
    ok, rows = PJ.compare_controls(P, L, pf_rows, None, None, bit=False)
    check("controls: identical priced rows -> ok (%d controls)" % len(rows), ok and len(rows) == 14)
    k = sorted(pf_rows)[0]
    pf_rows[k]["cost_feq"] = repr(float(pf_rows[k]["cost_feq"]) * (1 + 1e-15) + 1e-9)
    ok2, rows2 = PJ.compare_controls(P, L, pf_rows, None, None, bit=False)
    check("controls: one changed cost -> STOP (%s)" % [(r["case"], r["N"]) for r in rows2 if not r["ok"]],
          not ok2 and sum(1 for r in rows2 if not r["ok"]) == 1)
    del pf_rows[k]
    ok3, _ = PJ.compare_controls(P, L, pf_rows, None, None, bit=False)
    check("controls: a missing priced control -> STOP", not ok3)


# ------------------------------------------------------------------------------------------------ tables
def write_subset(src, dst, keys, edit=None):
    rows = list(csv.DictReader(open(src, newline="")))
    out = []
    for r in rows:
        k = (r["case_code"], int(float(r["N"])))
        if k in keys:
            r = dict(r)
            if edit and k in edit:
                r.update(edit[k])
            out.append(r)
    with open(dst, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(out)


def tables(P):
    if P is None or not CMP_DIR:
        print("SKIP tables (PF_LOCKED_CSV / PF_CMP_DIR unset)")
        return
    import pf_tables as PT
    keys = set((r["case"], r["N"]) for r in P["runs"])
    d = tempfile.mkdtemp(prefix="pf_test_")
    try:
        v = os.path.join(d, "variant.csv")
        write_subset(LOCKED_CSV, v, keys)
        runs, env, rat, ck = PT.build(LOCKED_CSV, v, os.path.join(CMP_DIR, "cost_at_targets.csv"), P)
        same = all((e["cost_new"] == e["cost_locked"]) for e in env)
        check("tables: stand-in variant (= locked rows) -> new envelope == locked in all %d cells" % len(env),
              same and len(env) == 48)
        check("tables: locked envelope == the comparator delivery's HERM cells (%s)" % ck[
            "locked_envelope_reproduces_delivery"]["bad"][:2], ck["locked_envelope_reproduces_delivery"]["ok"])
        want = {(r["case_code"], r["norm"], float(r["target"])): r
                for r in csv.DictReader(open(os.path.join(CMP_DIR, "ratios_all_targets.csv"), newline="", encoding="utf-8"))}
        bad = []
        for r in rat:
            w = want[(r["case_code"], r["norm"], r["target"])]
            for m in PT.COMPS:
                a_, b_ = r["%s_over_HERM_locked" % m], PT.fnum(w["%s_over_HERM" % m])
                if not ((a_ is None and b_ is None) or (a_ is not None and b_ is not None and abs(a_ - b_) <= 1e-12 * b_)):
                    bad.append((r["case_code"], r["norm"], r["target"], m, a_, b_))
        check("tables: locked ratios == the delivery's ratios_all_targets.csv (%d bad %s)" % (len(bad), bad[:2]), not bad)
        out = os.path.join(d, "out")
        rc = PT.main(["--locked", LOCKED_CSV, "--variant", v, "--cmp", os.path.join(CMP_DIR, "cost_at_targets.csv"),
                      "--out", out, "--date", "20991231"])
        dst = os.path.join(out, "kh_six_pf1e-7_20991231")
        check("tables: main writes the 6 files, rc %d" % rc, rc == 0 and all(os.path.isfile(os.path.join(dst, f)) for f in (
            "runs_variant_vs_locked.csv", "herm_envelope_locked_vs_variant.csv", "ratios_locked_vs_variant.csv",
            "checks.json", "provenance.json", "README.md")))
        # synthetic: KH 0.048 N 113 made cheap and accurate -> it must set the new 1e-8 cell, labelled variant
        cheap = {("KHk0p048_64", 113): dict(cost_feq="10000.0", cost_other_convention_feq="10000.0", err_rel_l2="5e-10",
                                            err_scheme_norm="5e-10", steps_fell_back="3", completed="yes",
                                            cost_is_lower_bound="0")}
        v2 = os.path.join(d, "variant2.csv")
        write_subset(LOCKED_CSV, v2, keys, cheap)
        runs2, env2, rat2, _ck2 = PT.build(LOCKED_CSV, v2, os.path.join(CMP_DIR, "cost_at_targets.csv"), P)
        e = [x for x in env2 if x["case_code"] == "KHk0p048_64" and x["norm"] == "relative l2" and x["target"] == 1e-8][0]
        r = [x for x in rat2 if x["case_code"] == "KHk0p048_64" and x["norm"] == "relative l2" and x["target"] == 1e-8][0]
        check("tables: a cheap variant rung sets the new cell (%s, %s; RK3/HERM %.2f -> %.2f)" % (
            e["cost_new"], e["set_by_new"], r["RK3_over_HERM_locked"], r["RK3_over_HERM_new"]),
              abs(e["cost_new"] - 10000.0) < 1e-9 and "variant N 113" in e["set_by_new"] and
              r["RK3_over_HERM_new"] > r["RK3_over_HERM_locked"])
        # a locked rung WITH fallback never enters the new set (it is replaced by its variant row)
        L = PT.rows_of(LOCKED_CSV, PT.LOCKED, "locked")
        V = PT.rows_of(v, "x", "variant")
        ns = PT.new_set([r for r in L if r["case_code"] == "KHk0p006_64"], [r for r in V if r["case_code"] == "KHk0p006_64"])
        srcN = {}
        for r in ns:
            srcN.setdefault(int(r["N"]), []).append(r["source"])
        check("tables: new set of KH 0.006 = locked no-fallback rungs not rerun + variant rungs, each rung once",
              all(len(v_) == 1 for v_ in srcN.values()) and all(s == ["locked"] for n, s in srcN.items() if n >= 320) and
              all(s == ["variant"] for n, s in srcN.items() if n <= 271))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def price():
    import pf_price as PP
    d = tempfile.mkdtemp(prefix="pf_price_")
    try:
        os.makedirs(os.path.join(d, "khk_priced"))
        p = os.path.join(d, "khk_priced", "runs_by_rung.csv")
        with open(p, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["case_code", "N", "scheme", "cost_feq"])
            for c, n in (("A", 6), ("A", 8), ("B", 6), ("B", 320)):
                w.writerow([c, n, "x", 1.0])
        kept, dropped = PP.filter_runs_csv(d, {"A": [8], "B": [6, 320]})
        rows = list(csv.DictReader(open(p, newline="")))
        check("price: filter keeps only the rungs run (%d kept, %d dropped), labelled NOT the lock" % (kept, dropped),
              kept == 3 and dropped == 1 and all("NOT the lock" in r["scheme"] for r in rows))
        J8, J10 = PP.wire_subset({"KHk0p006_64": [246, 271], "KHk0p048_64": [6, 640]})
        pr = sorted((r["case"], r["rung"], r["arm"]) for r in J10.plan_rows10("x"))
        check("price: the pricers' registries hold exactly this job's rungs per case (%s)" % pr,
              pr == [("KHk0p006_64", 246, "herm_lock6"), ("KHk0p006_64", 271, "herm_lock6"),
                     ("KHk0p048_64", 6, "herm_lock6"), ("KHk0p048_64", 640, "herm_lock6")] and
              J8.CASES8["KHk0p048_64"]["tables"] == ("KHk0p048_64__main.json",))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    check("env: JAX_ENABLE_X64 not inherited from the shell (%r)" % os.environ.get("JAX_ENABLE_X64"),
          os.environ.get("JAX_ENABLE_X64") is None)
    toy()
    assert_rule()
    wrap()
    child_wiring()
    override()
    P = plan()
    controls(P)
    tables(P)
    price()
    nf = sum(1 for _n, ok in RES if not ok)
    print("test_pf: %d checks, %d failed" % (len(RES), nf))
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
