"""test_hermlocked_g1.py -- hermLOCKED 3-D, campaigns spec v2 Sections 3.1-3.3 (gate G1).  CPU, numpy toy, no jax.
    python -B integrators/tests/test_hermlocked_g1.py
3.1 R1 (clipped exit target), the four tests of the spec:
  (a) all flags off still reproduce rhem3 g10p bit for bit           (test_hermlocked.flags_off, rerun here)
  (b) verbatim copy of r4_rules.py kept except the target           (test_hermlocked.copy_check, rerun here)
  (c) 3-D and 1-D target and j agree on a grid of rates in (0, 1], with and without e_ref, three |d_k| sizes; the 1-D
      functions are those of branch hermlocked-1d-20261118 at 60e071a3 (git show, exec of the pure functions only)
  (d) as amended by Sanaa (18 Nov evening): for rates <= 0.98 the new target is within 2 ulp of the 4-arm target, with
      identical j and verdict at every grid point
3.2 R2: records on == records off bit for bit (states, counters, ledger, e_log, v3 counters, pass sequences, pieces,
    accepted states, floor knobs, exact-estimate log, start log, pass_hook stream), flags all on / all off / exit acting,
    with and without forced rejections; the records agree with the scheme's own counters; GMRES statistics.
3.3 the driver: refusals, the plan table, the Section 9 files (exact columns, README, record-internal checks) on the toy."""
import ast
import csv
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import test_rhem3_phi_pretest as TP  # noqa: E402
import test_hermlocked as TH  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402
from integrators.scheme import hermlocked_rec as HR  # noqa: E402

HLDIR = os.path.join(SI, "experiments", "S5_3d", "hermlocked")
sys.path.insert(1, HLDIR)
import section9 as S9  # noqa: E402
import hl_tables as T  # noqa: E402
import hl_driver as D  # noqa: E402

check = TP.check
ONE_D_COMMIT = "60e071a3"
ONE_D_ROOT = "HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/integrators/sanaa/"
G10P = dict(preset="g10p")


# ------------------------------------------------------------------------------------------------ 3.1
def one_d_functions(commit=ONE_D_COMMIT):
    """the 1-D pure exit functions at `commit` (hermlocked.py: exit_F, exit_target, exit_passes_needed, exit_rejects and
    the constants they read; rhem3.py: stop_factor, G6_RATE, STOP_QCAP), exec'd from git blobs into one namespace"""
    top = subprocess.run(["git", "-C", SI, "rev-parse", "--show-toplevel"], capture_output=True, check=True,
                         timeout=60).stdout.decode().strip()

    def blob(name):
        return subprocess.run(["git", "-C", top, "show", "%s:%s%s" % (commit, ONE_D_ROOT, name)], capture_output=True,
                              check=True, timeout=60).stdout.decode("utf-8")
    ns = {"math": math}
    for name, want in (("rhem3.py", ("G6_RATE", "STOP_QCAP", "stop_factor")),
                       ("hermlocked.py", ("BUDGET", "EXIT_FROM_K", "exit_F", "exit_target", "exit_passes_needed",
                                          "exit_rejects"))):
        src = blob(name)
        tree = ast.parse(src)
        got = []
        for node in tree.body:
            nm = (node.name if isinstance(node, ast.FunctionDef) else
                  node.targets[0].id if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)) else None)
            if nm in want:
                exec(compile(ast.Module(body=[node], type_ignores=[]), "%s@%s" % (name, commit), "exec"), ns)
                got.append(nm)
        assert sorted(got) == sorted(want), (name, got)
    return ns


def grid_rates():
    qs = [i / 400.0 for i in range(1, 401)] + [1e-6, 1e-3, 0.97, 0.975, 0.979, 0.98, 0.9800001, 0.981, 0.99, 0.995,
                                                 0.999, 0.9999, 1.0]
    return sorted(set(qs))


def cross_code():
    ns = one_d_functions()
    theta, tau_nu = HL.THETA, 3e-10 * 1.7
    bad, n = [], 0
    for e_ref in (None, 2.3e-7):
        for nd in (1e-12, 3.1e-8, 4.7e-3):               # below T, near T, far above T
            for q in grid_rates():
                T3 = HL.exit_target(tau_nu, e_ref, q, theta)
                T1 = ns["exit_target"](tau_nu, theta, e_ref, q)
                j3 = HL.passes_needed(nd, q, T3)
                j1 = ns["exit_passes_needed"](nd, q, T1)
                n += 1
                if T3 != T1 or j3 != j1:
                    bad.append((e_ref, nd, q, T3, T1, j3, j1))
                for k in range(2, 20):
                    r3 = HL.exit_decide((None, None), k, nd, tau_nu / 3e-10, q, 3e-10, e_ref, theta, 19)[0]
                    r1 = ns["exit_rejects"](k, nd, q, tau_nu, theta, e_ref, 19)[0]
                    if (r3 == ("reject", "pass_budget")) != r1:
                        bad.append(("verdict", k, e_ref, nd, q))
    check("3.1(c) 3-D vs 1-D (%s): T bit-equal, j equal, verdict equal at k = 2..19, over %d points (rates in (0, 1], "
          "e_ref none / 2.3e-7, |d| 1e-12 / 3.1e-8 / 4.7e-3) %s" % (ONE_D_COMMIT, n, bad[:2] or ""), not bad and n > 2000)
    check("3.1(c) 1-D constants read: B %s, exit from k %s, F cap %s" % (ns["BUDGET"], ns["EXIT_FROM_K"], ns["G6_RATE"]),
          ns["BUDGET"] == HL.BUDGET == 19 and ns["EXIT_FROM_K"] == 2 and ns["G6_RATE"] == R3.G7_QCAP == 0.98)


def last_bit():
    qs = [q for q in grid_rates() if q <= 0.98] + [k / 997.0 for k in range(1, 978)]
    diff, ulp_max, jd, n, vd, nv = 0, 0.0, 0, 0, 0, 0
    for e_ref in (1.0, 2.3e-7, 7.7e-11):
        for q in qs:
            a = HL.exit_target(1e-300, e_ref, q, HL.THETA)
            b = HL.exit_target_4arm(1e-300, e_ref, q, HL.THETA)
            n += 1
            if a != b:
                diff += 1
                ulp_max = max(ulp_max, abs(a - b) / math.ulp(b))
            for nd in (1e-12, 3.1e-8, 4.7e-3, 1.0):
                ja = HL.passes_needed(nd, q, max(3e-10, a))
                jb = HL.passes_needed(nd, q, max(3e-10, b))
                if ja != jb:
                    jd += 1
                for k in range(2, 20):                   # the verdict k + j > 19 at every k the rule tests
                    nv += 1
                    if (k + ja > HL.BUDGET) != (k + jb > HL.BUDGET):
                        vd += 1
    # spec 3.1 (d) AS AMENDED by Sanaa's ruling (18 Nov evening): theta e_ref / fac_g7(q) (the 1-D form) is kept; the
    # test is "within 2 ulp of the 4-arm target, with identical j and verdict at every grid point" (the strict last-bit
    # form cannot hold: theta e_ref / (q / (1 - q)) and theta e_ref (1 - q) / q round differently)
    check("3.1(d) (ruling 18 Nov) new target within 2 ulp of the 4-arm target for q <= 0.98: %d of %d targets differ in "
          "the last bits, at most %.0f ulp" % (diff, n, ulp_max), ulp_max <= 2)
    check("3.1(d) (ruling 18 Nov) identical j (%d differences over %d) and identical verdict k + j > 19 at k = 2..19 (%d "
          "differences over %d) at every grid point" % (jd, 4 * n, vd, nv), jd == 0 and vd == 0 and nv > 0)


# ------------------------------------------------------------------------------------------------ 3.2
def factory(flags, rec, budget=None):
    class F(object):
        def __new__(cls, prob, **o):
            if budget is None:
                s = HL.make(prob, flags, **o)
            else:
                s = R3.RHEM3(prob, **HL.scheme_options(HL.FLAGS_TODAY, **o))
                HL.install_exit_rule(s, budget, act=True)
            s.start_log = []
            if rec:
                HR.install(s)
            F.last = s
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


def _eq(x, y):
    """recursive equality (arrays bit for bit, nan == nan); wall-clock keys (*wall*, rec_s) are skipped"""
    import numpy as np
    skip = lambda k: "wall" in str(k) or str(k) == "rec_s"          # noqa: E731
    if isinstance(x, dict) and isinstance(y, dict):
        kx, ky = {k for k in x if not skip(k)}, {k for k in y if not skip(k)}
        return kx == ky and all(_eq(x[k], y[k]) for k in kx)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return len(x) == len(y) and all(_eq(u, v) for u, v in zip(x, y))
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and np.array_equal(x, y)
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
        return True
    return bool(x == y)


def _same_extra(a, b):
    sa, sb = a[0], b[0]
    if getattr(sa, "hl_est_log", None) != getattr(sb, "hl_est_log", None):
        return False, "exact-estimate log"
    if not _eq(sa.start_log, sb.start_log):
        return False, "start log"
    if not _eq(sa.piece_log, sb.piece_log):
        return False, "piece log"
    if dict(sa.paircnt) != dict(sb.paircnt) or sa.e_log != sb.e_log:
        return False, "pair counters / e_log"
    return True, ""


ARMS3 = (("locked", HL.FLAGS_LOCKED, None), ("off", HL.FLAGS_TODAY, None), ("exit acting B 3", None, 3))


def records_identity():
    for name, flags, bud in ARMS3:
        for rej, dt in TP.RUNS:
            a = TP.march(factory(flags, False, bud), G10P, dt, reject=rej)
            b = TP.march(factory(flags, True, bud), G10P, dt, reject=rej)
            ok, why = TP.same(a, b)
            ok2, why2 = _same_extra(a, b)
            r = b[0].hl_rec
            check("3.2 records on == off, %s, reject %s, dt %s: %s (%d steps, %d attempts, %d one-step solves, %d exit "
                  "tests)" % (name, list(rej), dt, why or why2 or "identical", len(r.steps), len(r.attempts),
                              len(r.onestep), len(r.exit_tests)), ok and ok2 and len(r.steps) > 0)
    for rej, dt in TP.RUNS[:2]:
        sa, sb = TP.Spy(), TP.Spy()
        TP.march(factory(HL.FLAGS_LOCKED, False), G10P, dt, reject=rej, hook=sa)
        TP.march(factory(HL.FLAGS_LOCKED, True), G10P, dt, reject=rej, hook=sb)
        ok, why = TP.same_events(sa.ev, sb.ev)
        check("3.2 records on == off: pass_hook stream (reject %s, dt %s; %d events) %s" % (list(rej), dt, len(sb.ev), why),
              ok and len(sb.ev) > 0)


def records_content():
    for name, flags, bud in ARMS3:
        for rej, dt in TP.RUNS:
            s, res, tr, _c = TP.march(factory(flags, True, bud), G10P, dt, reject=rej)
            r = s.hl_rec
            on = [x for x in r.exit_tests if x["exit_rule_on"]]
            acted = [x for x in r.exit_tests if x["acted"]]
            n_att = sum(len(st) for st in tr.attfull)
            pas_ok = all(len(a["passes"]) == len(p["passes"]) for a, p in zip(r.attempts, [x for st in tr.attfull for x in st]))
            tests_ok = len(on) == s.v3cnt.get("r4_exit_tests", 0) and len(acted) == s.v3cnt.get("r4_pass_budget", 0)
            wouldbe = flags == HL.FLAGS_TODAY and all(not x["acted"] and not x["exit_rule_on"] for x in r.exit_tests)
            # each exit record = the rule recomputed (T, j, k + j) from the pass's own numbers
            rec_ok = all(x["T"] == HL.exit_target(x["tau_nu"], x["e_ref"], x["q"], HL.THETA) and
                         (x["j"] if x["j"] is not None else math.inf) == HL.passes_needed(x["d"], x["q"], x["T"])
                         for x in r.exit_tests)
            # start rows: the stopping pass's |d| = the scheme's own start_log D_last; the size list of the ramp
            st = [o for o in r.onestep if o["kind"] == "start"]
            sl_ok = [round(o["gcalls"][o["passes"] - 1]["d_norm"], 300) for o in st if o["ok"]] == \
                [x["D_last"] for x in s.start_log if x.get("ok")]
            # the harness's injected rejections raise before its trace is written: they are steps with no attempt
            steps_ok = len(r.steps) == len(tr.attfull) + sum(1 for x in r.steps if not x["atts"]) and (sum(1 for x in r.steps if not x["atts"]) == len([i for i in rej if i < len(r.steps)]))
            est_ok = [x["est_bound"] for x in r.steps if x["outcome"] == "full"] == [e for _t, e in s.e_log]
            ex_ok = (flags != HL.FLAGS_LOCKED) or [x["est_exact"] for x in r.steps if x["outcome"] == "full"] == \
                [x[3] for x in s.hl_est_log]
            nsol = len(s.prob_raw.solves)
            gm = sum(g["n_solve_r"] + g["n_solve_c"] for x in r.attempts + r.onestep for g in x["gcalls"])
            check("3.2 records (%s, reject %s, dt %s): exit tests %d = scheme %d, rejects %d = scheme %d%s, values = the "
                  "rule's (%s); attempts %d/%d with their passes (%s); start stops = start_log (%s, %d sub-steps); "
                  "steps %s; bound = e_log (%s), exact = hl_est_log (%s); GMRES solves in pass rows %d <= log %d" % (
                      name, list(rej), dt, len(on), s.v3cnt.get("r4_exit_tests", 0), len(acted),
                      s.v3cnt.get("r4_pass_budget", 0), ", would-be only" if wouldbe else "", rec_ok, len(r.attempts),
                      n_att, pas_ok, sl_ok, len(st), steps_ok, est_ok, ex_ok, gm, nsol),
                  tests_ok and rec_ok and pas_ok and sl_ok and steps_ok and est_ok and ex_ok and 0 < gm <= nsol and
                  (flags != HL.FLAGS_TODAY or wouldbe) and len(r.attempts) == n_att)


def gmres_unit():
    recs = [dict(g="r", vcycles=7), dict(g="c", vcycles=80, tol=1e-8, warm=True, warm_used=False),
            dict(g="pair", vcycles=12, vcycles_each=[9, 12], tol=1e-9, warm=True, warm_used=[True, False]),
            dict(g="r", vcycles=80, fixed=True)]
    s = HR.gmres_stats(recs, maxit=80)
    want = dict(n_solve_r=3, n_solve_c=2, gmres_its_r=96, gmres_its_c=92, tol_min=1e-9, tol_max=1e-8, n_tol_default=2,
                warm_tried=3, warm_used=1, at_cap=1)
    check("3.2 gmres_stats: real / complex / pair records, tolerance, warm tried / used, at cap %s" % s, s == want)
    mx = HR.solve_maxit_from_source(os.path.join(SI, "integrators", "rhs", "jaxfluids_heat.py"))
    check("3.2 GMRES cap: rhs/jaxfluids_heat.py SOLVE_MAXIT %s == recorder default %d" % (mx, HR.SOLVE_MAXIT_DEFAULT),
          mx == HR.SOLVE_MAXIT_DEFAULT)


# ------------------------------------------------------------------------------------------------ 3.3
def driver_refusals():
    tmp = tempfile.mkdtemp(prefix="hl_drv_")
    try:
        cases = [(["run", "--case", "TGC_64", "--N", "73", "--arm", "locked", "--out-root", tmp, "--preset", "g10"], "preset g10"),
                 (["run", "--case", "TGC_64", "--N", "73", "--arm", "locked", "--out-root", tmp, "--flags",
                   '{"exit_rule": true, "start_tol": false, "exact_est_record": true}'], "mixed flags"),
                 (["run", "--case", "TGC_64", "--N", "73", "--arm", "control", "--out-root", tmp, "--flags",
                   '{"exit_rule": true, "start_tol": true, "exact_est_record": true}'], "all-on flags on the control arm"),
                 (["run", "--case", "TGC_64", "--N", "73", "--arm", "hermes", "--out-root", tmp], "unknown arm"),
                 (["run", "--case", "KHr_64", "--N", "73", "--arm", "locked", "--out-root", tmp], "another case")]
        res = [(why, D.main(argv)) for argv, why in cases]
        check("3.3 driver refuses (rc 2, nothing written): %s" % [(w, rc) for w, rc in res],
              all(rc == 2 for _w, rc in res) and not os.listdir(tmp))
        d = os.path.join(D.run_folder(tmp, "locked", "TGC_64", 73), "hl_records")
        os.makedirs(d)
        open(os.path.join(d, "runs.csv"), "w").close()
        rc = D.main(["run", "--case", "TGC_64", "--N", "73", "--arm", "locked", "--out-root", tmp])
        check("3.3 driver refuses a run folder that already holds records (nothing overwritten): rc %s" % rc, rc == 2)
        check("3.3 flags_of: locked = all on, control = all off; explicit all-on accepted on locked",
              D.flags_of("locked") == HL.FLAGS_LOCKED and D.flags_of("control") == HL.FLAGS_TODAY and
              D.flags_of("locked", '{"exit_rule": true, "start_tol": true, "exact_est_record": true}') == HL.FLAGS_LOCKED)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def driver_plan():
    tmp = tempfile.mkdtemp(prefix="hl_plan_")
    try:
        rows = D.plan_rows("R", with_pt5=False)
        rows5 = D.plan_rows("R")
        p = D.write_plan(os.path.join(tmp, "plan.csv"), rows5)
        hdr = next(csv.reader(open(p, encoding="utf-8")))
        Ns = sorted(set(r["rung"] for r in rows))
        want = sorted(set(D.STORED_TGC_RUNGS) | set(D.SPEC_RUNGS))
        want5 = sorted(set(want) | set(D.STORED_PT5_RUNGS))
        ctl = [r for r in rows5 if r["arm"] == "control"]
        pt5 = [r for r in rows5 if r["rung"] in D.STORED_PT5_RUNGS]
        check("3.3 plan (rulings 18 Nov evening): %d rows = 32 rungs x 2 arms (PT5_64 included; %d without); rungs = "
              "stored TGC + PT5 + spec list; every control row names 7.2 triggered; every PT5 row names its ruling; "
              "columns %s" % (len(rows5), len(rows), hdr),
              len(rows) == 52 and len(rows5) == 64 and Ns == want and len(want) == 26 and
              sorted(set(r["rung"] for r in rows5)) == want5 and len(want5) == 32 and
              all(r["condition"].startswith("7.2 triggered") for r in ctl) and
              all("PT5_64 rung included" in r["condition"] for r in pt5) and tuple(hdr) == S9.names(S9.PLAN) and
              all(r["condition"] == "always" for r in rows5 if r["arm"] == "locked" and r["rung"] not in D.STORED_PT5_RUNGS))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def driver_tables():
    tmp = tempfile.mkdtemp(prefix="hl_tab_")
    try:
        for name, flags, bud in ARMS3:
            for rej, dt in TP.RUNS:
                s, res, tr, _c = TP.march(factory(flags, True, bud), G10P, dt, reject=rej)
                meta = dict(run="toy_%s_%s_%s" % (name.split()[0], dt, len(rej)), counted_steps=len(s.hl_rec.steps),
                            run_fields=dict(dimension="3d", case_code="toy24", status="completed"))
                tabs = T.build(s.hl_rec, meta, lambda c: float(sum(c.values())))
                fd = T.write(os.path.join(tmp, meta["run"]), tabs)
                hdr_ok = all(tuple(next(csv.reader(open(os.path.join(fd, f), encoding="utf-8")))) == S9.names(cols)
                             for f, cols in S9.FILES.items())
                rd = open(os.path.join(fd, "README.md"), encoding="utf-8").read()
                rd_ok = all(("| %s |" % c) in rd for cols in S9.FILES.values() for c in S9.names(cols))
                ch = tabs["checks"]
                bools = {k: v for k, v in ch.items() if isinstance(v, bool)}
                run = tabs["runs"][0]
                lock_ok = (flags != HL.FLAGS_LOCKED) or (ch["start_tol"] == [3e-10] and ch["exit_budget"] in ([19], []))
                npass = sum(1 for p in tabs["passes"] if p["kind"] == "full")
                check("3.3 tables (%s, reject %s, dt %s): headers = Section 9 (%s), README covers every column (%s), "
                      "checks %s, start tol %s, %d full pass rows = %d, exit tests %s / rejects %s, C %.0f = parts" % (
                          name, list(rej), dt, hdr_ok, rd_ok, [k for k, v in bools.items() if not v] or "all true",
                          ch["start_tol"], npass, run["passes_accepted_full"] + run["passes_rejected_attempts"],
                          run["exit_tests"], run["exit_rejects"], run["C"]),
                      hdr_ok and rd_ok and all(bools.values()) and lock_ok and
                      npass == run["passes_accepted_full"] + run["passes_rejected_attempts"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    TH.copy_check()                                      # 3.1 (b)
    TH.flags_off()                                       # 3.1 (a)
    cross_code()                                         # 3.1 (c)
    last_bit()                                           # 3.1 (d)
    gmres_unit()
    records_identity()                                   # 3.2
    records_content()
    driver_refusals()                                    # 3.3
    driver_plan()
    driver_tables()
    nf = [n for n, ok in TP.OK if not ok]
    print("test_hermlocked_g1: %d/%d %s" % (len(TP.OK) - len(nf), len(TP.OK), "OK" if not nf else "FAILED: %s" % nf))
    return 0 if not nf else 1


if __name__ == "__main__":
    sys.exit(main())
