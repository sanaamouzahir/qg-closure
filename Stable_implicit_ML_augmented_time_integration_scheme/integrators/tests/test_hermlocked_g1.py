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
                   '{"exit_rule": true, "start_tol": false, "exact_est_record": true, "predictor_rational": true, "no_quintic": true}'], "mixed flags"),
                 (["run", "--case", "TGC_64", "--N", "73", "--arm", "control", "--out-root", tmp, "--flags",
                   '{"exit_rule": true, "start_tol": true, "exact_est_record": true, "predictor_rational": true, "no_quintic": true}'], "all-on flags on the control arm"),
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
              D.flags_of("locked", '{"exit_rule": true, "start_tol": true, "exact_est_record": true, "predictor_rational": true, "no_quintic": true}') == HL.FLAGS_LOCKED)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def driver_plan():
    tmp = tempfile.mkdtemp(prefix="hl_plan_")
    try:
        rows = D.plan_rows("R")
        rows5 = D.plan_rows("R", with_pt5=True)
        p = D.write_plan(os.path.join(tmp, "plan.csv"), rows)
        hdr = next(csv.reader(open(p, encoding="utf-8")))
        Ns = sorted(set(r["rung"] for r in rows))
        want = sorted(set(D.STORED_TGC_RUNGS) | set(D.SPEC_RUNGS) | set(D.ADDED_RUNGS))
        ctl = [r for r in rows if r["arm"] == "control"]
        check("3.3 plan (ruling 2 + the 2 added rungs 284 / 310, 18 Nov evening): %d rows = 28 rungs x 2 arms, PT5_64 "
              "dropped (%d only with --with-pt5); "
              "rungs = stored TGC + spec list; every control row names 7.2 triggered; locked rows always; columns %s" % (
                  len(rows), len(rows5), hdr),
              len(rows) == 56 and len(rows5) == 68 and Ns == want and len(want) == 28 and
              D.ADDED_RUNGS == tuple(int(260 * (339 / 260) ** (i / 3.0) + 0.5) for i in (1, 2)) == (284, 310) and
              not set(D.STORED_PT5_RUNGS) & set(Ns) and all(r["condition"].startswith("7.2 triggered") for r in ctl) and
              tuple(hdr) == S9.names(S9.PLAN) and all(r["condition"] == "always" for r in rows if r["arm"] == "locked"))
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


# ------------------------------------------------------------------------------------------------ ruling 5: predictor
def predictor_flag():
    one_ = dict(HL.FLAGS_TODAY, predictor_rational=True)
    for rej, dt in TP.RUNS:
        a = TP.march(factory(HL.FLAGS_TODAY, True), G10P, dt, reject=rej)
        x = TP.march(factory(one_, True), G10P, dt, reject=rej)
        sa, sx = a[0], x[0]
        pa = [st["predictor"] for st in sa.hl_rec.steps if st["outcome"] == "full"]
        px = [st["predictor"] for st in sx.hl_rec.steps if st["outcome"] == "full"]
        rat = all(str(p).startswith(("rational", "linear", "u_n")) for p in px)
        today_q = any(p == "quintic" for p in pa) or not pa
        # the first counted step: rational in both (today's first step after the start) -> identical, bit for bit
        f_a = sa.hl_rec.steps[0] if sa.hl_rec.steps else None
        f_x = sx.hl_rec.steps[0] if sx.hl_rec.steps else None
        first_same = (f_a is None and f_x is None) or (
            f_a["outcome"] == f_x["outcome"] and f_a.get("predictor") == f_x.get("predictor") and
            f_a["ledger"] == f_x["ledger"] and f_a.get("est_bound") == f_x.get("est_bound"))
        acc_first = (len(a[2].acc) and len(x[2].acc) and a[2].acc[0][1] == x[2].acc[0][1] and
                     TP.np.array_equal(a[2].acc[0][2], x[2].acc[0][2])) if (0 not in rej) else True
        odiff = sorted(k for k in set(sa.o) | set(sx.o) if sa.o.get(k) != sx.o.get(k))
        same_rest = (sa.floor_knobs == sx.floor_knobs and sa.v3cnt.get("r4_exit_tests") == sx.v3cnt.get("r4_exit_tests")
                     and getattr(sx, "hl_est_log", None) is None)
        pred_keys = sorted(set(k for at in sx.hl_rec.attempts if at.get("L_pred") for (c_, k) in at["L_pred"]))
        check("ruling 5 predictor_rational alone (reject %s, dt %s): every full step rational (%s: %s), today quintic after "
              "the first (%s); first step identical (%s, state %s); options differ only in %s; nothing else of the lock "
              "switched (%s); predictor ledger keys %s" % (list(rej), dt, rat, sorted(set(px)), today_q, first_same,
                                                          acc_first, odiff, same_rest, pred_keys),
              rat and today_q and first_same and acc_first and odiff == ["pred"] and same_rest and
              sx.hl_tags["predictor"].startswith("rational"))
    # all flags on includes it; the refusal of another pred
    s = HL.make(__import__("test_bn").ToyProb(), HL.FLAGS_LOCKED, **dict(R3.RULES_G7))
    try:
        HL.make(__import__("test_bn").ToyProb(), HL.FLAGS_LOCKED, **dict(R3.RULES_G7, pred="quintic"))
        refused = False
    except ValueError:
        refused = True
    check("ruling 5: FLAGS_LOCKED includes predictor_rational (pred %r); pred='quintic' refused with the flag on (%s); "
          "flags off keep g10p's quintic (%r)" % (s.o["pred"], refused,
                                                 HL.make(__import__("test_bn").ToyProb(), HL.FLAGS_TODAY,
                                                         **dict(R3.RULES_G7)).o["pred"]),
          HL.FLAGS_LOCKED["predictor_rational"] and s.o["pred"] == "rational" and refused and
          HL.make(__import__("test_bn").ToyProb(), HL.FLAGS_TODAY, **dict(R3.RULES_G7)).o["pred"] == "quintic")


def no_quintic_flag():
    """no_quintic (Sanaa 18 Nov evening): with predictor_rational on, the flag changes nothing but the ledger, by exactly
    5 axpy + 1 scale (component 'pred') per full-step attempt"""
    off = dict(HL.FLAGS_LOCKED, no_quintic=False)
    for rej, dt in TP.RUNS:
        for rec in (False, True):
            a = TP.march(factory(off, rec), G10P, dt, reject=rej)
            x = TP.march(factory(HL.FLAGS_LOCKED, rec), G10P, dt, reject=rej)
            sa, sx = a[0], x[0]
            st_ok = TP.np.array_equal(TP.np.asarray(a[1]["u"]), TP.np.asarray(x[1]["u"])) and \
                len(a[2].acc) == len(x[2].acc) and all(p[1] == q[1] and TP.np.array_equal(p[2], q[2])
                                                       for p, q in zip(a[2].acc, x[2].acc))
            rest = (dict(sa.cnt.d) == dict(sx.cnt.d) and sa.e_log == sx.e_log and sa.v3cnt == sx.v3cnt and
                    a[2].att == x[2].att and TP.pieces(sa) == TP.pieces(sx) and sa.hl_est_log == sx.hl_est_log)
            la, lx = sa.led.counts, sx.led.counts
            diff = {k: la.get(k, 0) - lx.get(k, 0) for k in set(la) | set(lx) if la.get(k, 0) != lx.get(k, 0)}
            A = sx.hl_noq["attempts"]
            n = 24
            want = {("pred", "axpy[n=%d]" % n): 5 * A, ("pred", "scale[n=%d]" % n): A}
            check("no_quintic (records %s, reject %s, dt %s): states bit-identical (%s); counters / e_log / passes / pieces "
                  "/ exact estimates identical (%s); ledger difference = 5 axpy + 1 scale x %d attempts (%s): %s" % (
                      rec, list(rej), dt, st_ok, rest, A, diff == want, sorted(diff.items())),
                  st_ok and rest and diff == want and A == sx.hl_noq["skipped"] and A > 0)
    try:
        HL.check_flags(dict(HL.FLAGS_TODAY, no_quintic=True))
        refused = False
    except ValueError:
        refused = True
    check("no_quintic: in FLAGS_LOCKED (%s); refused without predictor_rational (%s)" % (HL.FLAGS_LOCKED["no_quintic"],
                                                                                         refused),
          HL.FLAGS_LOCKED["no_quintic"] and refused)


# ------------------------------------------------------------------------------------------------ the job steps
def export_roundtrip():
    import json as _j
    for rej, dt in TP.RUNS:
        s, _r, _t, _c = TP.march(factory(HL.FLAGS_LOCKED, True), G10P, dt, reject=rej)
        meta = dict(run="rt", counted_steps=len(s.hl_rec.steps), run_fields={})
        pr = lambda c: float(sum(c.values()))                     # noqa: E731
        a = T.build(s.hl_rec, meta, pr)
        rd = T.RecData(_j.loads(_j.dumps(T.export(s.hl_rec), default=str)))
        b = T.build(rd, meta, pr)
        same = all(a[k] == b[k] for k in ("runs", "steps", "passes", "pieces", "start"))
        check("job: records exported to JSON and rebuilt give the same Section 9 tables (reject %s, dt %s): %s" % (
            list(rej), dt, same), same)


def job_units():
    import hl_job as J
    old = "/orcd/pool/005/x/cases/run_ltj1t"
    txt = '{"start": {"path": "%s/TGC_64/stock/h4.npy"}, "words": "TGC"}' % old
    new, n = J.rewrite_setup(txt, old, "/scr/HL/cases")
    import json as _j
    back = _j.loads(new)
    check("job stage: the setup record's pool paths rewritten to the copies, nothing else (%d replaced)" % n,
          n == 1 and "/orcd/pool" not in new and back["words"] == "TGC" and
          back["start"]["path"] == "/scr/HL/cases/TGC_64/stock/h4.npy")
    lst = {str(c): dict(path="p%d" % c, sha256="h%d" % c) for c in range(100, 29201, 100)}
    lst = dict(list(lst.items())[:292])
    tmp = tempfile.mkdtemp(prefix="hl_ref_")
    try:
        files = {}
        for k in lst:
            p = os.path.join(tmp, "h4_%s.npy" % k)
            open(p, "wb").write(k.encode())
            files[k] = dict(path=p, sha256=J.sha(p))
        base = dict(window=29130, grid=sorted(int(k) for k in lst), h_rk3=2.8e-5, t0=1.2, T=2.0, own_error_at_T={"x": 1},
                    files_read_sha256={"0": dict(path="s", sha256="S")})
        a8 = dict(base, files_written_sha256={k: dict(path="/pool/" + k, sha256=v["sha256"]) for k, v in files.items()})
        good = J.ref_compare(dict(base, files_written_sha256=files), a8)
        bad_files = dict(files)
        k0 = sorted(bad_files, key=int)[5]
        bad_files[k0] = dict(bad_files[k0], sha256="0" * 64)
        bad = J.ref_compare(dict(base, files_written_sha256=bad_files), a8)
        bad_start = J.ref_compare(dict(base, files_written_sha256=files, files_read_sha256={"0": dict(path="s", sha256="Z")}), a8)
        check("job ref: 292 / 292 equal -> ok (%s); one state differs -> STOP (%s, %s); another start -> STOP (%s)" % (
            good["ok"], bad["ok"], bad["mismatched"], bad_start["ok"]),
              good["ok"] and good["n_listed"] == 292 and not bad["ok"] and bad["mismatched"] == [k0] and not bad_start["ok"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    mf, n = J.caps(1.6e9, 46068.0)
    try:
        J.caps(None, 46068.0)
        refused = False
    except SystemExit:
        refused = True
    import cs9
    ok_pack = cs9.packing_ok(n, mf, 46068.0)[0]
    check("job campaign: caps from the smoke peak 1.6 GB on 46068 MiB -> mf %.3f x %d processes (cs9 packing check %s, "
          "sum %.0f MiB <= 0.9 card %.0f); no peak -> refused (%s)" % (mf, n, ok_pack, n * (mf * 46068 + 512),
                                                                       0.9 * 46068, refused),
          ok_pack and refused and mf >= 1.8 * 1.6e9 / 2 ** 20 / 46068 and n * (mf * 46068 + 512) <= 0.9 * 46068 and n <= 10)


def job_stage():
    """stage() on a synthetic source tree (the pool case folder, a8b44bab, the rcs2 files): copies byte-identical, the
    setup record rewritten, the price csv in cost3d's layout and found by cost3d.find_table"""
    import hl_job as J
    from integrators.tools import cost3d as CO
    tmp = tempfile.mkdtemp(prefix="hl_stage_")
    keep = (J.V2_FILES, J.A8_SHA, J.CASE_JSON_SHA, J.START_SHA)
    try:
        src = os.path.join(tmp, "pool", "run_ltj1t")
        cd = os.path.join(src, "TGC_64")
        for rel, body in (("setup/case.json", b"{}"), ("setup/numerical_setup.json", b"{}"), ("stock/h4_000000.npy", b"u0"),
                          ("spinup/k1.242/final.json", b'{"x": 1}')):
            p = os.path.join(cd, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(body)
        rec = {"complete": True, "start": {"path": os.path.join(cd, "stock/h4_000000.npy"), "sha256": J.sha(os.path.join(cd, "stock/h4_000000.npy"))},
               "setup": {"files": {n_: {"path": os.path.join(cd, "setup", n_), "sha256": J.sha(os.path.join(cd, "setup", n_))}
                                   for n_ in ("case.json", "numerical_setup.json")}}}
        open(os.path.join(cd, "setup.json"), "w").write(__import__("json").dumps(rec))
        a8 = os.path.join(tmp, "a8.json")
        open(a8, "w").write("{}")
        rcs2 = os.path.join(tmp, "rcs2")
        v2 = {}
        for k, (rel, _w) in J.V2_FILES.items():
            p = os.path.join(rcs2, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            body = (b"key,median_s,gpu\nf,1.0,gpu:NVIDIA L40S\nnorm[n=1310720],0.03,gpu:NVIDIA L40S\n" if k == "feq" else k.encode())
            open(p, "wb").write(body)
            v2[k] = (rel, J.sha(p))
        J.V2_FILES = v2
        J.A8_SHA = J.sha(a8)
        J.CASE_JSON_SHA = J.sha(os.path.join(cd, "setup", "case.json"))
        J.START_SHA = J.sha(os.path.join(cd, "stock/h4_000000.npy"))
        hl = os.path.join(tmp, "HL")
        rc = J.stage(types.SimpleNamespace(hl=hl), src_case=src, a8=a8, rcs2=rcs2)
        d = J.rjson(os.path.join(hl, "done", "stage.json"), {})
        st = J.rjson(os.path.join(hl, "cases", "TGC_64", "setup.json"), {})
        found = CO.find_table(os.path.join(hl, "prices"), "TGC_64", 64, "NVIDIA L40S")
        # re-stage under a newer tree: every file verified in place, nothing copied; a changed staged file -> not ok
        rc2 = J.stage(types.SimpleNamespace(hl=hl), src_case=src, a8=a8, rcs2=rcs2)
        d2 = J.rjson(os.path.join(hl, "done", "stage.json"), {})
        restage_ok = rc2 == 0 and d2.get("ok") and all(x.get("existed") for x in d2["files"])
        open(os.path.join(hl, "cases", "TGC_64", "stock", "h4_000000.npy"), "wb").write(b"changed")
        rc3 = J.stage(types.SimpleNamespace(hl=hl), src_case=src, a8=a8, rcs2=rcs2)
        try:
            J.refcheck(types.SimpleNamespace(hl=hl))
            rcheck_refused = False
        except SystemExit:
            rcheck_refused = True
        check("job re-stage: identical staged files verified in place, none copied (%s); a changed staged file -> not ok "
              "(rc %s); refcheck without a rebuilt reference refuses (never rebuilds) (%s)" % (restage_ok, rc3,
                                                                                            rcheck_refused),
              restage_ok and rc3 != 0 and rcheck_refused)
        check("job stage (synthetic tree): rc %s, ok %s, %d files byte-identical, setup paths -> copies (%s), price csv "
              "found by cost3d.find_table in hfa_report's layout (%s), STAGED_SHA256.txt written" % (
                  rc, d.get("ok"), len(d.get("files") or []), d.get("setup_record", {}).get("ok"), os.path.basename(found)),
              rc == 0 and d.get("ok") and all(x["ok"] for x in d["files"]) and
              st["start"]["path"].startswith(os.path.join(hl, "cases")) and
              os.path.exists(os.path.join(hl, "STAGED_SHA256.txt")) and found.endswith(J.PRICE_CSV))
    finally:
        J.V2_FILES, J.A8_SHA, J.CASE_JSON_SHA, J.START_SHA = keep
        shutil.rmtree(tmp, ignore_errors=True)


def job_section10():
    import hl_job as J
    s, _r, _t, _c = TP.march(factory(HL.FLAGS_LOCKED, True), G10P, 0.25, reject=(2, 5))
    meta = dict(run="s10", counted_steps=len(s.hl_rec.steps), run_fields=dict(flags=__import__("json").dumps(HL.FLAGS_LOCKED)))
    tabs = T.build(s.hl_rec, meta, lambda c: float(sum(c.values())))
    s10 = J.section10(tabs["checks"], tabs["runs"][0], tabs["steps"], HL.FLAGS_LOCKED)
    failed = sorted(k for k, v in s10.items() if not v)
    check("job smoke: the Section 10 record checks on a locked toy run all pass (%d checks; failed %s)" % (len(s10), failed),
          not failed and s10["predictor_rational_every_full_step"] and s10["start_tol_3e-10"])


def job_v2_fetch():
    """the V2 protocol reproduced (rcs.eq_table_q vs the published md) -- on laptop copies when HL_V2_FETCH names their
    folder (TGC_64.json, ledgers_TGC_64.json, COMPONENT_TABLE_V2_TGC_64.md); the dry run repeats it on ORCD"""
    import hl_v2price as V
    f = os.environ.get("HL_V2_FETCH")
    if not f:
        print("SKIP job V2 reproduction: HL_V2_FETCH unset (the dry run does it on ORCD)")
        return
    r = V.reproduce(os.path.join(f, "TGC_64.json"), os.path.join(f, "ledgers_TGC_64.json"),
                    os.path.join(f, "COMPONENT_TABLE_V2_TGC_64.md"))
    check("job V2: the published V2 HERM equal-error costs reproduced by rcs's own calls: %d cells, all equal %s" % (
        r["n_cells"], r["ok"]), r["ok"] and r["n_cells"] == 6)


def job_scripts():
    """static: the job scripts carry the job rules"""
    ex = ("--exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,"
          "node3205,node3505,node3512")
    g = open(os.path.join(HLDIR, "hl_gpu.slurm"), encoding="utf-8").read()
    c = open(os.path.join(HLDIR, "hl_cpu.slurm"), encoding="utf-8").read()
    lst = [x for x in open(os.path.join(HLDIR, "hl_code_files.txt")).read().split("\n") if x and not x.startswith("#")]
    miss = [x for x in lst if not os.path.exists(os.path.join(SI, x))]
    rules = dict(exclude=ex in g and ex in c, gres="--gres=gpu:l40s:1" in g, requeue="--requeue" in g and "USR1@600" in g,
                 watchdog_off="unset IL_FAULT_LOG IL_FAULT_EVERY" in g and "PYTHONFAULTHANDLER=1" in g,
                 pool_trace="trace_pool.py --fail" in g, code_sha="sha256sum -c --quiet $HL/CODE_SHA256_hl.txt" in g,
                 inputs_sha="STAGED_SHA256.txt" in g, no_hvmem="h_vmem" not in g + c, no_afterok="afterok" not in g + c,
                 bounded_stop="kill -0 $p" in g and "wait $CH" in g, code_list_exists=not miss,
                 crlf=b"\r" not in open(os.path.join(HLDIR, "hl_gpu.slurm"), "rb").read() + open(
                     os.path.join(HLDIR, "hl_cpu.slurm"), "rb").read())
    check("job scripts: the job rules are in hl_gpu.slurm / hl_cpu.slurm %s (missing code files %s)" % (
        [k for k, v in rules.items() if not v] or "all", miss), all(rules.values()))


def go_items():
    """Sanaa's GO (18 Nov evening): (b) nof's declared overrides + {pred, start_tol} on the locked arm only; (a) in-run
    pricing off (G10P_PRICE_ROOT out of the run env), check (c) = V2 key coverage; done = nof rc in {0, 6}"""
    import hl_job as J
    sys.path.insert(1, os.path.join(SI, "experiments", "S5_3d", "nn2_netonoff", "code"))
    import nof_core as K
    d0 = K.declared_overrides
    try:
        base = set(d0("plain", False))
        D.declare_lock_overrides(K, HL.FLAGS_TODAY)
        ctl_same = K.declared_overrides is d0
        D.declare_lock_overrides(K, HL.FLAGS_LOCKED)
        D.declare_lock_overrides(K, HL.FLAGS_LOCKED)               # idempotent
        lck = set(K.declared_overrides("plain", False))
        check("GO (b): nof's declared overrides: control arm untouched (%s, %s); locked arm adds exactly %s (%s)" % (
            ctl_same, sorted(base), sorted(lck - base), sorted(lck)),
              ctl_same and lck - base == {"pred", "start_tol"} and base <= lck)
    finally:
        K.declared_overrides = d0
    tmp = tempfile.mkdtemp(prefix="hl_nof_")
    try:
        def sm(name, **kw):
            d = os.path.join(tmp, name)
            os.makedirs(d)
            open(os.path.join(d, "summary.json"), "w").write(__import__("json").dumps(kw))
            return d
        cases = [(sm("r0", rc=0), True), (sm("r6", rc=6), True), (sm("r2", rc=2), False), (sm("r1", rc=1), False),
                 (sm("r5c", rc=5, smoke_checks=[dict(check="cost priced: x", ok=False), dict(check="row.json written", ok=True)]), True),
                 (sm("r5s", rc=5, smoke_checks=[dict(check="cost priced: x", ok=False), dict(check="scheme check {}", ok=False)]), False)]
        got = [(os.path.basename(d), J.nof_accept(d, None)[0]) for d, _w in cases]
        check("GO done marker: nof rc 0 / 6 accepted, rc 2 / 1 failed; step-limited rc 5 accepted only when 'cost priced' "
              "is the only failure: %s" % got, all(J.nof_accept(d, None)[0] == w for d, w in cases))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    e = J.child_env("/HL", base=dict(G10P_PRICE_ROOT="/x", PATH="p"))
    g = open(os.path.join(HLDIR, "hl_gpu.slurm"), encoding="utf-8").read()
    check("GO (a): the run env has no G10P_PRICE_ROOT (%s), carries the V2 table (%s); hl_gpu.slurm unsets it (%s)" % (
        "G10P_PRICE_ROOT" not in e, e.get("HL_PRICE_TABLE"), "unset G10P_PRICE_ROOT" in g),
          "G10P_PRICE_ROOT" not in e and e["HL_PRICE_TABLE"].endswith("TGC_64.json") and "unset G10P_PRICE_ROOT" in g
          and "G10P_PRICE_ROOT=$HL/prices" not in g)
    f = os.environ.get("HL_V2_FETCH")
    if f:
        kc = J.key_check(dict(ledger={"f": 3, "fdnorm[n=1310720]": 2, "vcycle_r": 5, "gmres_it_r": 9, "solve_r": 1}),
                         None, os.path.join(f, "TGC_64.json"))
        kb = J.key_check(dict(ledger={"f": 3, "nonexistent_key": 1}), None, os.path.join(f, "TGC_64.json"))
        check("GO (c): V2 key coverage: priced keys ok (%s), an unpriced key -> not ok (%s: %s)" % (
            kc["ok"], kb["ok"], kb["v2_missing"]), kc["ok"] and not kb["ok"] and kb["v2_missing"] == ["nonexistent_key"])


def nettable_job():
    """ruling 7: the Part I case's own V2 table with the net timing -- hl_table.py (wp_table.py unchanged, the case wired
    first) refuses any other case; hl_gpu.slurm mode 'nettable' runs it alone with the champion net sha-checked"""
    import hl_table
    rc = hl_table.main(["table", "--case", "TGVk0p1_64", "--out", "x", "--work", "y"])
    g = open(os.path.join(HLDIR, "hl_gpu.slurm"), encoding="utf-8").read()
    lst = open(os.path.join(HLDIR, "hl_code_files.txt")).read()
    check("ruling 7 price job: hl_table refuses another case (rc %s); hl_gpu.slurm mode nettable: champion sha 6ae0b75c "
          "checked, alone (0.95), wp_table via hl_table at hermes:57,260,1821; both files in the code list" % rc,
          rc == 2 and "nettable)" in g and "6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364" in g and
          "MEM_FRACTION=0.95" in g and "hl_table.py table --case TGC_64" in g and "hl_table.py" in lst and
          "wp16/wp_table.py" in lst)


# ------------------------------------------------------------------------------------------------ ruling 7
H5 = dict(il_gate="on", il_gate_full_max=1e300, il_gate_piece_max=1e300, piece_floor_reads="d", v3_net_stop_reads="D",
          v3_phi_pretest="on", v3_phi_pretest_piece="floor", substep_net="on", preset="g10p")
HERMES_ONLY_COUNTERS = ("n_gate_off",)                   # rhem5's own record of gate decisions


def fac7(base, flags, net, rec=False):
    class F(object):
        def __new__(cls, prob, **o):
            s = base(prob, **o)
            HL.install(s, flags, allow_net=net)
            s.start_log = []
            if rec:
                HR.install(s)
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


def gate_i():
    """gate (i): HERMES (the production rhem5 class, stub net, gate caps removed, floor reads d, stop reads D, pre-tests on)
    with the gate never opening (pass_gate 1.0) == HERM with the same lock flags: states, accepted states, ledger, e_log,
    counters (rhem5's own gate counter n_gate_off aside), pass sequences (k, |d|, |D|, test) and piece passes -- for the
    three flag sets"""
    import test_rhem5_gate as T5
    from integrators.scheme import rhem5 as R5
    for name in ("lock6", "rational", "off"):
        for rej, dt in TP.RUNS:
            a = TP.march(fac7(R3.RHEM3, HL.FLAGSETS[name], False), dict(preset="g10p"), dt, reject=rej)
            x = TP.march(fac7(R5.RHEM5, HL.FLAGSETS[name], True), dict(H5, pass_gate=1.0), dt, reject=rej,
                         net=TP.StubNet(), corr=T5.NETS[1][1])
            sa, sx = a[0], x[0]
            ca = {k: v for k, v in dict(sa.cnt.d).items() if k not in HERMES_ONLY_COUNTERS}
            cx = {k: v for k, v in dict(sx.cnt.d).items() if k not in HERMES_ONLY_COUNTERS}
            seq = lambda tr: [[[tuple(e[:4]) for e in at] for at in st] for st in tr.att]   # noqa: E731  (net_on aside)
            pcs = lambda s: [[(e["k"], e["D"], e["test"]) for e in p.get("v3_passes", [])] for p in s.piece_log]  # noqa: E731
            ok = (TP.np.array_equal(TP.np.asarray(a[1]["u"]), TP.np.asarray(x[1]["u"])) and
                  len(a[2].acc) == len(x[2].acc) and all(p[1] == q[1] and TP.np.array_equal(p[2], q[2])
                                                         for p, q in zip(a[2].acc, x[2].acc)) and
                  sa.led.totals_by_key() == sx.led.totals_by_key() and sa.e_log == sx.e_log and ca == cx and
                  seq(a[2]) == seq(x[2]) and len(x[3]) == 0)
            check("ruling 7 gate (i), flags %s (reject %s, dt %s): HERMES with the gate never open == HERM (state, accepted "
                  "states, ledger, e_log, counters but %s, pass and piece sequences); net calls %d" % (
                      name, list(rej), dt, HERMES_ONLY_COUNTERS, len(x[3])), ok)


def hermes_on_lock():
    """HERMES with the net firing, flags lock6 / rational: records on == records off bit for bit; the exit tests recorded
    = the scheme's counter; the new run columns (pass-0 stops, net calls, net cost)"""
    import test_rhem5_gate as T5
    from integrators.scheme import rhem5 as R5
    for name in ("lock6", "rational"):
        for opts, rej, dt in T5.NET_CASES[:3]:
            o = dict(H5, **opts)
            a = TP.march(fac7(R5.RHEM5, HL.FLAGSETS[name], True), o, dt, reject=rej, net=TP.StubNet(), corr=T5.NETS[1][1])
            x = TP.march(fac7(R5.RHEM5, HL.FLAGSETS[name], True, rec=True), o, dt, reject=rej, net=TP.StubNet(),
                         corr=T5.NETS[1][1])
            ok, why = TP.same(a, x)
            s = x[0]
            on = [e for e in s.hl_rec.exit_tests if e["exit_rule_on"]]
            meta = dict(run="t7", counted_steps=len(s.hl_rec.steps), run_fields={})

            class Pr(object):
                linear = True

                def __call__(self, c):
                    return float(sum(c.values()))

                def net_cost(self, c):
                    return 0.25 * sum(v for k, v in c.items() if str(k[1]).startswith("nn["))
            tabs = T.build(s.hl_rec, meta, Pr())
            run = tabs["runs"][0]
            p0 = sum(1 for st in tabs["steps"] if st["outcome"] == "full" and st["stop_pass"] == 0)
            check("ruling 7 HERMES on the lock (flags %s, %s, reject %s, dt %s): records on == off %s; exit tests %d = "
                  "scheme %d; net calls in the ledger %d (stub calls %d); pass-0 stops %d = step rows %d; C_net %s" % (
                      name, opts, list(rej), dt, why or "(identical)", len(on), s.v3cnt.get("r4_exit_tests", 0),
                      run["net_calls"], len(x[3]), run["steps_stopped_pass0"], p0, run["C_net"]),
                  ok and len(on) == s.v3cnt.get("r4_exit_tests", 0) and run["steps_stopped_pass0"] == p0 and
                  run["net_calls"] >= 0 and run["C_net"] == 0.25 * run["net_calls"])


def ruling7_units():
    import hl_job7 as J7
    import hl_v2price as V
    from integrators.scheme import hermlocked as HLm
    fl6 = HLm.FLAGSETS["lock6"]
    check("ruling 6 flag set lock6: exit, start_tol, exact estimate ON; rational predictor and no_quintic OFF (%s)" % fl6,
          fl6 == dict(exit_rule=True, start_tol=True, exact_est_record=True, predictor_rational=False, no_quintic=False)
          and HLm.check_flags(fl6) == fl6)
    ov = (D.lock_overrides(HLm.FLAGSETS["lock6"]), D.lock_overrides(HLm.FLAGSETS["rational"]),
          D.lock_overrides(HLm.FLAGSETS["off"]))
    check("ruling 7 declared overrides: lock6 %s, rational %s, off %s" % ov,
          ov == ({"start_tol"}, {"start_tol", "pred"}, set()))
    arms = {a: (D.who_of(a), D.flags_of(a)) for a in ("herm_lock6", "hermes_lock6", "hermes_rational", "herm_rational")}
    refused = []
    for a, fj in (("hermes_lock6", '{"exit_rule": true, "start_tol": true, "exact_est_record": true, '
                                   '"predictor_rational": true, "no_quintic": true}'),
                  ("herm_lock6", '{"exit_rule": true, "start_tol": false, "exact_est_record": true, '
                                 '"predictor_rational": false, "no_quintic": false}'), ("hermes", None)):
        try:
            D.flags_of(a, fj)
            refused.append(False)
        except D.Refused:
            refused.append(True)
    check("ruling 7 arms: %s; a set that does not match its arm, an unnamed set, an unknown arm refused %s" % (
        {a: (w, [k for k, v in f.items() if v]) for a, (w, f) in arms.items()}, refused),
          arms["hermes_lock6"] == ("HERMES", fl6) and arms["herm_lock6"] == ("HERM", fl6) and
          arms["hermes_rational"] == ("HERMES", HLm.FLAGS_LOCKED) and all(refused))
    rows = D.plan_rows7("R")
    import collections
    cnt = collections.Counter((r["case"], r["arm"]) for r in rows)
    check("ruling 7 plan: %d runs %s; IL2 folders for HERMES arms" % (len(rows), dict(cnt)),
          len(rows) == 132 and cnt[("TGC_64", "hermes_lock6")] == 28 and cnt[("TGVL_64", "herm_rational")] == 12 and
          all(r["output_folder"].endswith("/IL2") == r["arm"].startswith("hermes") for r in rows) and
          sorted(set(r["rung"] for r in rows if r["case"] == "TGVL_64")) == list(D.TGVL_RUNGS))
    tmp = tempfile.mkdtemp(prefix="hl_r7_")
    try:
        t = dict(summary=dict(nn=dict(feq_measured=dict(mean=0.23)), keys={"norm[n=1310720]": dict(feq=dict(mean=0.034)),
                                                                          "axpy[n=1310720]": dict(feq=dict(mean=0.03))}),
                 per_state=[dict(keys=dict(f=dict(mean=0.004))), dict(keys=dict(f=dict(mean=0.0042)))])
        p = os.path.join(tmp, "t.json")
        open(p, "w").write(__import__("json").dumps(t))
        pr, parts = V.net_price_of(p)
        check("ruling 7 net price = feq_measured + norm + axpy of the own table (%s = %.3f); f of a table = mean over states "
              "(%.4g)" % (parts, pr, J7.f_seconds(t)), abs(pr - 0.294) < 1e-12 and abs(J7.f_seconds(t) - 0.0041) < 1e-15)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    f = os.environ.get("HL_V2_FETCH")
    if f:
        P0 = V.V2Price(os.path.join(f, "TGC_64.json"))
        P1 = V.V2Price(os.path.join(f, "TGC_64.json"), net_price=0.29)
        base = {("pass", "f"): 10}
        with_net = dict(base)
        with_net.update({("pass", "nn[b8x64]"): 4, ("pass", "axpy[n=1310720]"): 4})
        d_ = P1(with_net) - P0(base)
        miss = P0.missing(with_net)
        check("ruling 7 V2 + net: 4 net calls (with their projection axpy) add exactly 4 x the net price (%.12g); without "
              "a net price the net calls are a missing price (%s)" % (d_, miss),
              abs(d_ - 4 * 0.29) < 1e-12 and miss == ["net price"])
    g = open(os.path.join(HLDIR, "hl_gpu.slurm"), encoding="utf-8").read()
    c = open(os.path.join(HLDIR, "hl_cpu.slurm"), encoding="utf-8").read()
    lst = [x for x in open(os.path.join(HLDIR, "hl_code_files.txt")).read().split("\n") if x and not x.startswith("#")]
    miss = [x for x in lst if not os.path.exists(os.path.join(SI, x))]
    check("ruling 7 job scripts: GPU modes dry7 / smoke7 / campaign7 with the champion sha check; CPU stage7 hook; every "
          "listed code file exists (missing %s)" % miss,
          "dry7|smoke7|campaign7)" in g and "hl_job7.py campaign7" in g and "HL_STAGE7" in c and "hl_job7.py stage7" in c
          and not miss and "hl_job7.py" in "".join(lst))
    s, _r, _t, _c = TP.march(fac7(R3.RHEM3, fl6, False, rec=True), G10P, 0.25, reject=(2, 5))
    meta = dict(run="s10", counted_steps=len(s.hl_rec.steps), run_fields=dict(flags=__import__("json").dumps(fl6)))
    tabs = T.build(s.hl_rec, meta, lambda c: float(sum(c.values())))
    s10 = J7.section10_7(tabs["checks"], tabs["runs"][0], tabs["steps"], fl6)
    failed = sorted(k for k, v in s10.items() if not v)
    check("ruling 7 Section 10 checks on a lock6 toy run (quintic predictor, no rational check): failed %s" % failed,
          not failed and "predictor_rational_every_full_step" not in s10)


def dry7_regressions():
    """dry7 job 29681441: (1) nzm rebinds rhem3.RHEM3 to its installing subclass (nzm.py:239) while rhem5.RHEM5 keeps the
    ORIGINAL RHEM3 in its MRO -> isinstance(sch, R3.RHEM3) was False and hermlocked.install refused every HERMES scheme;
    (2) the trained case skipped wire_case, so the production module folders were never on sys.path"""
    import inspect
    import test_rhem5_gate as T5
    from integrators.scheme import rhem5 as R5
    orig = R3.RHEM3
    NZ = type("RHEM3", (orig,), {"__module__": "nzm_simulated"})     # what nzm installs (nzm.py:231-239)
    try:
        R3.RHEM3 = NZ
        old_refuses = not isinstance(R5.RHEM5.__new__(R5.RHEM5), R3.RHEM3)
        s, _r, _t, calls = TP.march(fac7(R5.RHEM5, HL.FLAGSETS["lock6"], True, rec=True), dict(H5), 0.25,
                                    net=TP.StubNet(), corr=T5.NETS[1][1])
        ok = bool(s.hl_installed and s.hl_rec.steps and s.hl_tags["pass_net"] == "RHEM5")
        n_exit = len([e for e in s.hl_rec.exit_tests if e["exit_rule_on"]])
    finally:
        R3.RHEM3 = orig
    check("dry7 regression (1): with rhem3.RHEM3 rebound as nzm does, the old isinstance check refuses a RHEM5 (%s); "
          "hermlocked + records now install and run on HERMES (%s; %d steps, %d exit tests = scheme %d)" % (
              old_refuses, ok, len(s.hl_rec.steps), n_exit, s.v3cnt.get("r4_exit_tests", 0)),
          old_refuses and ok and n_exit == s.v3cnt.get("r4_exit_tests", 0))
    keep = list(sys.path)
    try:
        for parts in D.CODE_DIRS:
            d_ = os.path.join(D.S5, *parts)
            while d_ in sys.path:
                sys.path.remove(d_)
        D.code_paths()
        have = all(os.path.join(D.S5, *parts) in sys.path for parts in D.CODE_DIRS)
    finally:
        sys.path[:] = keep
    src = inspect.getsource(D.run)
    i_cp, i_who = src.find("code_paths()"), src.find('if who == "HERMES":')
    check("dry7 regression (2): code_paths() puts nof / il_gen / wp16 / cs16 / ltj on sys.path (%s) and run() calls it for "
          "every case before the HERMES / wiring branches (%s)" % (have, 0 <= i_cp < i_who),
          have and 0 <= i_cp < i_who and ("wp16",) == tuple(p[1] for p in D.CODE_DIRS if p[1] == "wp16"))


def dry7_regression_feat():
    """dry7 job 29691850: a HERMES ledger carries the net's feature builds (feat[pass_channels_g7]) and kappa; the
    production convention excludes them (wp_report.price_other); the rcs-based V2 price reported them missing"""
    import hl_v2price as V
    sys.path.insert(0, os.path.join(SI, "experiments", "S5_3d", "nn2_inloop1", "wp16"))
    import wp_report as WR
    led = {"f": 10, "axpy[n=1310720]": 4, "nn[b8x64_ep20]": 3, "feat[pass_channels_g7]": 3, "kappa": 3, "vcycle_r": 2}
    _tot, _miss, _nn, excl = WR.price_other(led, {"f": 1.0, "axpy[n=1310720]": 0.03})
    ours = {k for k in led if V.excluded_key(k)}
    check("dry7 regression (3): the keys excluded as feature builds = wp_report.price_other's (%s = %s)" % (
        sorted(ours), sorted(excl)), ours == set(excl))
    f = os.environ.get("HL_V2_FETCH")
    if f:
        P = V.V2Price(os.path.join(f, "TGC_64.json"), net_price=0.2964)
        a = {("pass", k): v for k, v in led.items()}
        b = {("pass", k): v for k, v in led.items() if not V.excluded_key(k)}
        check("dry7 regression (3): V2 + net price of a HERMES ledger with feature builds: no missing key (%s), the same "
              "cost as without them (%.12g = %.12g)" % (P.missing(a), P(a), P(b)), P.missing(a) == [] and P(a) == P(b))


def real_ledger_keys():
    """the REAL ledgers of dry7 job 29691850 (fixture fixtures/dry7_29691850_ledgers.json, fetched read-only from ORCD,
    sha256 4e82aa1c...): every key the real HERM / HERMES paths charged is either priced or excluded by the WP rule, by
    BOTH pricers (V2 + net for the Part I case, the WP pricer for the trained case; each needs its table: HL_V2_FETCH /
    HL_WP_FETCH folders, else that half is skipped and said so)"""
    import json as _j
    import hl_v2price as V
    fx = os.path.join(HERE, "fixtures", "dry7_29691850_ledgers.json")
    d = _j.load(open(fx))
    check("real ledgers fixture: 4 runs, both HERMES ledgers carry nn / feat / kappa (%s)" % sorted(d),
          len(d) == 4 and all({"nn[b8x64_ep20]", "feat[pass_channels_g7]", "kappa"} <= set(v["ledger"])
                              for k, v in d.items() if k.startswith("hermes")))
    sys.path.insert(0, os.path.join(SI, "experiments", "S5_3d", "nn2_inloop1", "wp16"))
    import wp_report as WR
    pricers = []
    if os.environ.get("HL_V2_FETCH"):
        pricers.append(("V2 + net (Part I)", V.V2Price(os.path.join(os.environ["HL_V2_FETCH"], "TGC_64.json"),
                                                       net_price=0.2964)))
    if os.environ.get("HL_WP_FETCH"):
        pricers.append(("WP (trained)", V.WPPrice(os.environ["HL_WP_FETCH"], "TGVL_64").bind(130)))
    if not pricers:
        print("SKIP real-ledger pricing: neither HL_V2_FETCH nor HL_WP_FETCH set")
    for name, P in pricers:
        for k, v in sorted(d.items()):
            led = v["ledger"]
            miss = P.missing(led)
            cost = P(led) if not miss else None
            st = (v["ledger_by_comp"] or {}).get("start") or {}
            rc = P.run_cost(led, st) if not miss else None
            # every key is priced, a net call, an info key, or excluded by the WP rule -- none silently dropped
            _t, wmiss, _nn, wexcl = WR.price_other(V.flat(led), dict(WR.price_keys(P.T)[0]) if hasattr(P, "T") and
                                                    "main" in getattr(P, "T", {}) else {"f": 1.0})
            check("real ledger %s priced by %s: missing %s, price %s, headline (start excluded) %s" % (
                k, name, miss, None if cost is None else round(cost, 3), None if rc is None else round(rc, 3)),
                not miss and cost is not None and rc is not None and math.isfinite(rc) and rc > 0)


def smoke7_phi_pre_floor():
    """the REAL records of smoke7 job 29704565, HERMES lock6 trained case N 130 (fixture
    fixtures/smoke7_29704565_hermes_TGVL_64_N130_hl_rec.json, fetched read-only, sha256 9a25a894...): its first counted
    step has no e_ref and ended on rhem3's plain-d pre-test floor ('phi_pre_floor', |d_5| 4.18e-10 <= tau nu 4.93e-10),
    which the no-e_ref check must count as the floor; a theta-type stop there must still fail it"""
    import copy
    import json as _j
    d = _j.load(open(os.path.join(HERE, "fixtures", "smoke7_29704565_hermes_TGVL_64_N130_hl_rec.json")))
    rd = T.RecData(d["rec"])
    tabs = T.build(rd, dict(d["meta"], counted_steps=len(rd.steps)), None)
    kinds = [r["stop_kind"] for r in tabs["steps"]]
    r0 = tabs["runs"][0]
    check("smoke7 real records: stop kinds %s; no-e_ref steps stop on the floor (%s); threshold/theta counts %s/%s" % (
        kinds, tabs["checks"]["no_eref_stops_on_threshold"], r0["steps_ended_threshold"], r0["steps_ended_theta"]),
        kinds == ["phi_pre_floor", "phi_pre_floor", "theta"] and tabs["checks"]["no_eref_stops_on_threshold"] is True
        and r0["steps_ended_threshold"] == 2 and r0["steps_ended_theta"] == 1)
    dec = [p["decision"] for p in tabs["passes"] if p["kind"] == "full" and p["step"] == 0]
    check("smoke7 real records: step 0's last pass reads 'stop:phi_pre_floor' in passes.csv (%s)" % dec[-1],
          dec[-1] == "stop:phi_pre_floor" and all(x == "continue" for x in dec[:-1]))
    bad = copy.deepcopy(d)
    a0 = bad["rec"]["steps"][0]["atts"][-1]
    bad["rec"]["attempts"][a0]["passes"][-1]["test"] = "phi_pre_theta"
    rb = T.RecData(bad["rec"])
    tb = T.build(rb, dict(bad["meta"], counted_steps=len(rb.steps)), None)
    check("smoke7 real records, step 0 relabelled phi_pre_theta: the no-e_ref check fails (%s)" %
          tb["checks"]["no_eref_stops_on_threshold"], tb["checks"]["no_eref_stops_on_threshold"] is False)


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
    predictor_flag()                                     # ruling 5
    no_quintic_flag()                                    # no_quintic (18 Nov evening)
    export_roundtrip()                                   # the job steps
    job_units()
    job_stage()
    job_section10()
    job_v2_fetch()
    job_scripts()
    go_items()                                           # Sanaa GO 18 Nov evening
    nettable_job()                                       # ruling 7 price job
    gate_i()                                             # ruling 7 gate (i)
    hermes_on_lock()
    ruling7_units()
    dry7_regressions()
    dry7_regression_feat()
    real_ledger_keys()
    smoke7_phi_pre_floor()
    nf = [n for n, ok in TP.OK if not ok]
    print("test_hermlocked_g1: %d/%d %s" % (len(TP.OK) - len(nf), len(TP.OK), "OK" if not nf else "FAILED: %s" % nf))
    return 0 if not nf else 1


if __name__ == "__main__":
    sys.exit(main())
