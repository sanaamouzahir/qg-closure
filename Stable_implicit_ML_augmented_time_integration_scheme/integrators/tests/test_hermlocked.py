"""test_hermlocked.py -- hermLOCKED (3-D, integrators/scheme/hermlocked.py) against TODAY's g10p HERM, on the 24-point numpy
toy of experiments/S5_3d/beat_ark3_night/code/test_bn.py marched by the production integrators.scheme.march3 (harness of
integrators/tests/test_rhem3_phi_pretest.py, as test_r4.py).  CPU, numpy only, no jax, seconds.
    python -B integrators/tests/test_hermlocked.py
(0) the exit-rule code is r4_rules.py (the 4-arm job, 631b422c) verbatim, except the target (R1, 18 Nov: clipped).
(1) pure formulas: F(q) with the 0.98 clip; T; j and its q = 1 edge; k + j > 19; the clipped T against the 4-arm T.
(2) flags OFF == rhem3.RHEM3 g10p bit for bit (states, counters, ledger, e_log, v3 counters, pass sequences, pieces,
    accepted states, floor knobs), with and without injected rejections (fallbacks).
(3) one flag at a time: only the differences that flag must cause.
(4) the table's rules on hermLOCKED: tests and their order per pass (threshold any k; rate reject and theta from k = 2;
    exit from k = 2, full steps only), e_ref from accepted full steps only (a fallback does not change it), piece depth
    dt/32 then StepFail (run stops), start tolerance 3e-10 at every ramp solve."""
import copy
import math
import os
import subprocess
import sys
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import test_rhem3_phi_pretest as TP  # noqa: E402  (sets sys.path: SI first; the toy)
import numpy as np  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402

check = TP.check
R4_DIR = os.path.join(SI, "experiments", "S5_3d", "nn2_inloop1", "cs16")


def factory(flags, inert_budget=None):
    """a march3-compatible namespace whose RHEM3(prob, **o) is hermlocked.make(prob, flags, **o)"""
    class F(object):
        def __new__(cls, prob, **o):
            s = HL.make(prob, flags, **o)
            if inert_budget is not None:
                HL.install_exit_rule(s, inert_budget, act=False)
            F.last = s
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


G10P = dict(preset="g10p")


# ------------------------------------------------------------------------------------------------ (0) the copy
def copy_check():
    import inspect
    sys.path.insert(0, R4_DIR)
    import r4_rules as RR
    # R1 (campaigns spec v2 3.1): the verbatim check is dropped for the target function only; it stays for passes_needed
    # and exit_decide (and _log, install_exit_rule, also unchanged).  The 4-arm target's BODY is kept as exit_target_4arm.
    same = [n for n in ("passes_needed", "exit_decide", "_log", "install_exit_rule")
            if inspect.getsource(getattr(RR, n)) == inspect.getsource(getattr(HL, n))]
    check("(0) exit-rule code == r4_rules.py verbatim (target excluded, R1): %s" % same,
          len(same) == 4 and RR.EV_COLS == HL.EV_COLS)
    body = lambda f: inspect.getsource(f).split(chr(34) * 3)[-1]          # noqa: E731  (the code after the docstring)
    check("(0) R1: exit_target is no longer the 4-arm text; exit_target_4arm keeps its body verbatim",
          inspect.getsource(RR.exit_target) != inspect.getsource(HL.exit_target) and
          body(RR.exit_target) == body(HL.exit_target_4arm))
    rel = "Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_inloop1/cs16/r4_rules.py"
    try:
        blob = subprocess.run(["git", "-C", SI, "show", "%s:%s" % (HL.R4_RULES_COMMIT, rel)], capture_output=True,
                              check=True, timeout=60).stdout
        disk = open(os.path.join(R4_DIR, "r4_rules.py"), "rb").read()
        check("(0) r4_rules.py on disk == the 4-arm job's commit %s" % HL.R4_RULES_COMMIT, blob.replace(b"\r\n", b"\n") ==
              disk.replace(b"\r\n", b"\n"))
    except (OSError, subprocess.SubprocessError) as e:
        check("(0) git show %s:r4_rules.py (%s)" % (HL.R4_RULES_COMMIT, e), False)


# ------------------------------------------------------------------------------------------------ (1) pure
def pure():
    F = R3.fac_g7
    check("(1) F(q) = q/(1-q): F(0.5) = 1, F(0.9) = 9", abs(F(0.5) - 1) < 1e-15 and abs(F(0.9) - 9) < 1e-12)
    check("(1) F clip 0.98: F(0.99) = F(2) = F(nan) = 49", all(abs(F(q) - 49) < 1e-9 for q in (0.98, 0.99, 2.0, float("nan"))))
    pn = HL.passes_needed
    check("(1) j: (1e-6, 0.5, 1e-9) -> 10; q = 1 -> inf; |d| <= T -> 0; q <= 0 -> 1",
          pn(1e-6, 0.5, 1e-9) == 10 and pn(1.0, 1.0, 0.1) == math.inf and pn(0.05, 0.5, 0.1) == 0 and pn(1.0, 0.0, 0.1) == 1)
    r, i = HL.exit_decide((None, None), 2, 1.0, 1.0, 0.9, 3e-10, None, 0.1, 19)
    check("(1) exit: q 0.9, |d| = 1 >> T = 3e-10 at k 2 -> reject (j %s)" % i["passes_needed"], r == ("reject", "pass_budget"))
    r, i = HL.exit_decide((None, None), 2, 1e-3, 1.0, 1.0, 3e-10, 1e-6, 0.1, 19)
    check("(1) exit: q = 1 -> j infinite -> reject", r == ("reject", "pass_budget") and i["passes_needed"] is None)
    T = 3e-10
    a = HL.exit_decide((None, None), 2, T * 2 ** 16.5, 1.0, 0.5, T, None, 0.1, 19)
    b = HL.exit_decide((None, None), 2, T * 2 ** 17.5, 1.0, 0.5, T, None, 0.1, 19)
    check("(1) boundary: k 2 + j 17 = 19 -> no decision; k 2 + j 18 = 20 > 19 -> reject",
          a[0] == (None, None) and a[1]["passes_needed"] == 17 and b[0] == ("reject", "pass_budget") and b[1]["passes_needed"] == 18)
    check("(1) exit: k < 2, a decision, or no rate -> untouched",
          HL.exit_decide((None, None), 1, 1.0, 1.0, 0.9, 3e-10, None, 0.1, 19)[0] == (None, None) and
          HL.exit_decide(("stop", "floor"), 5, 1.0, 1.0, 0.9, 3e-10, None, 0.1, 19)[0] == ("stop", "floor") and
          HL.exit_decide((None, None), 3, 1.0, 1.0, None, 3e-10, None, 0.1, 19)[0] == (None, None))
    check("(1) no e_ref -> T = tau nu", HL.exit_target(3e-10, None, 0.5, 0.1) == 3e-10)
    # R1: the rule's T is the clipped one; the 4-arm T (unclipped (1-q)/q) kept as exit_target_4arm
    agree = all(abs(HL.exit_target_4arm(1e-12, 1.0, q, 0.1) - HL.exit_target(1e-12, 1.0, q, 0.1)) <= 1e-15
                for q in (0.1, 0.5, 0.9, 0.97, 0.98))
    q = 0.99
    t4, tt = HL.exit_target_4arm(1e-12, 1.0, q, 0.1), HL.exit_target(1e-12, 1.0, q, 0.1)
    check("(1) R1: exit_target == exit_target_table (clipped); 4-arm T ~ clipped T for q <= 0.98 (%s); at q = 0.99: "
          "4-arm %.4g < clipped %.4g (= 0.1/49)" % (agree, t4, tt),
          agree and t4 < tt and abs(tt - 0.1 / 49) < 1e-15 and
          all(HL.exit_target(3e-10, e, q, 0.1) == HL.exit_target_table(3e-10, e, q, 0.1)
              for e in (None, 1e-6) for q in (0.3, 0.99, 1.0)))
    check("(1) constants: tau 3e-10 (= g10p newton_tol and piece_floor), B 19, start 3e-10, depth 4",
          HL.TAU == R3.PRESETS["g10p"]["newton_tol"] == R3.PRESETS["g10p"]["piece_floor"] == 3e-10 and HL.BUDGET == 19 and
          HL.START_TOL_LOCKED == 3e-10 and HL.MAX_DEPTH == 4 and R3.START_TOL_1D == 1e-7)


# ------------------------------------------------------------------------------------------------ (2) flags off
def flags_off():
    for rej, dt in TP.RUNS:
        a = TP.march(R3, G10P, dt, reject=rej)
        x = TP.march(factory(HL.FLAGS_TODAY), G10P, dt, reject=rej)
        ok, why = TP.same(a, x)
        check("(2) flags OFF == rhem3 g10p (reject %s, dt %s; %d steps, %d pieces) %s" % (
            list(rej), dt, len(x[2].att), len(x[0].piece_log), why), ok)
    for rej, dt in TP.RUNS[:2]:
        sa, sb = TP.Spy(), TP.Spy()
        TP.march(R3, G10P, dt, reject=rej, hook=sa)
        TP.march(factory(HL.FLAGS_TODAY), G10P, dt, reject=rej, hook=sb)
        ok, why = TP.same_events(sa.ev, sb.ev)
        check("(2) flags OFF: the pass_hook event stream == rhem3's (reject %s, dt %s; %d events) %s" % (
            list(rej), dt, len(sb.ev), why), ok and len(sb.ev) > 0)


# ------------------------------------------------------------------------------------------------ (3) one flag at a time
def one(flag):
    return dict(HL.FLAGS_TODAY, **{flag: True})


def exit_flag():
    n_tests = 0
    for rej, dt in TP.RUNS:
        a = TP.march(R3, G10P, dt, reject=rej)
        x = TP.march(factory(one("exit_rule")), G10P, dt, reject=rej)
        s = x[0]
        n_tests += s.v3cnt["r4_exit_tests"]
        a[0].v3cnt.update({k: v for k, v in s.v3cnt.items() if k.startswith("r4_")})
        ok, why = TP.same(a, x)
        check("(3) exit_rule (B 19), reject %s, dt %s: %d tests, %d rejects -> %s" % (
            list(rej), dt, s.v3cnt["r4_exit_tests"], s.v3cnt["r4_pass_budget"], why or "identical to today"),
              (s.v3cnt["r4_pass_budget"] == 0) == ok and s.r4_exit_budget == 19)
    check("(3) exit_rule: the rule was tested on the toy (%d tests)" % n_tests, n_tests > 0)
    # acting: small budgets (the toy's steps take few passes) -- every reject = the recomputed rule; pieces never see it
    acted = 0
    for rej, dt in TP.RUNS:
        for b in (2, 3):
            class F(object):
                def __new__(cls, prob, **o):
                    s = R3.RHEM3(prob, **HL.scheme_options(HL.FLAGS_TODAY, **o))
                    HL.install_exit_rule(s, b, act=True)
                    return s
            M = types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)
            s, res, tr, calls = TP.march(M, G10P, dt, reject=rej)
            fk = float(s.o["newton_tol"])
            bad, n, first = [], 0, None
            for si, step in enumerate(tr.attfull):
                for att in step:
                    for e in att["passes"]:
                        k, nd, q = e["k"], e["D"], e.get("raw_rate")
                        if k < 2 or q is None or (e.get("test") not in (None, "pass_budget")):
                            continue
                        nu = e["D"] / e["D_over_nu"]
                        pn = HL.passes_needed(nd, q, HL.exit_target(fk * nu, att.get("e_ref"), q, s.theta))
                        if (e.get("test") == "pass_budget") != (k + pn > b):
                            bad.append((k, nd, q, pn, e.get("test")))
                        if e.get("test") == "pass_budget":
                            n += 1
                            first = si if first is None else first
            pp = [x for x in s.piece_log for e in x.get("v3_passes", []) if e.get("test") == "pass_budget"]
            acted += n
            check("(3) exit rule acting at budget %d (reject %s, dt %s): %d rejects, each = k + j > B recomputed %s, none in "
                  "pieces" % (b, list(rej), dt, n, bad[:1] or ""), not bad and not pp)
    check("(3) the exit rule acted on the toy at small budgets (%d rejects)" % acted, acted > 0)


def start_flag():
    for rej, dt in TP.RUNS[:3]:
        a = TP.march(R3, G10P, dt, reject=rej)
        logs = []

        class F(object):
            def __new__(cls, prob, **o):
                s = HL.make(prob, one("start_tol"), **o)
                s.start_log = logs
                return s
        M = types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)
        x = TP.march(M, G10P, dt, reject=rej)
        s = x[0]
        ok_stop = all(r["stop_value"][0] <= 3e-10 * r["nu"] * (1 + 1e-12) and r["stop_value"][1] == 3e-10 * r["nu"] for r in logs)
        later = 0
        for r in logs:                                   # a pass before the stop that met today's 1e-7 rule
            rates, D = r["rates"], r["D_last"]
            Dk = [D]
            for q in reversed(rates):
                Dk.insert(0, Dk[0] / q)
            vals = [(min(1.0, rates[k - 1]) if k > 0 else 1.0) * Dk[k] for k in range(len(Dk))]
            later += any(v <= 1e-7 * r["nu"] for v in vals[:-1])
        fk_a, fk_x = dict(a[0].floor_knobs), dict(s.floor_knobs)
        kd = sorted(k for k in set(fk_a) | set(fk_x) if fk_a.get(k) != fk_x.get(k))
        check("(3) start_tol (reject %s, dt %s): %d ramp solves all stop at min(1,q)|d| <= 3e-10 nu (%s); %d went past a pass "
              "that met 1e-7; floor knobs differ only in %s; pieces untouched (piece floor %g)" % (
                  list(rej), dt, len(logs), ok_stop, later, kd, s.floor_knobs["piece_floor"]),
              logs and ok_stop and later > 0 and kd == ["start_tol"] and s.floor_knobs["piece_floor"] == 3e-10)


def est_flag():
    nrec = 0
    for rej, dt in TP.RUNS:
        a = TP.march(R3, G10P, dt, reject=rej)
        x = TP.march(factory(one("exact_est_record")), G10P, dt, reject=rej)
        s = x[0]
        ok, why = TP.same(a, x)
        lg = s.hl_est_log
        eb_ok = [e for _t, e in s.e_log] == [r[2] for r in lg]
        fin = all(math.isfinite(r[3]) and r[3] > 0 for r in lg)
        nrec += len(lg)
        check("(3) exact_est_record (reject %s, dt %s): run == today bit for bit %s; %d records = accepted full steps, e_bound "
              "= e_log (%s), e_exact finite > 0 (%s); ratio e_exact / e_bound %s" % (
                  list(rej), dt, why or "(yes)", len(lg), eb_ok, fin,
                  "%.3g..%.3g" % (min(r[3] / r[2] for r in lg), max(r[3] / r[2] for r in lg)) if lg else "-"),
              ok and eb_ok and fin and len(lg) == len(s.e_log))
    check("(3) exact_est_record: %d records over the toy runs" % nrec, nrec > 0)
    # the recorded value IS the 1-D estimate: the first full step of a run with est_mode 'sharp' (override) computes
    # e = |h E^-1 EWom alpha| as its e_prev; everything up to that estimate is identical (no e_ref yet in both)
    dt = 0.25
    x = TP.march(factory(one("exact_est_record")), G10P, dt, nsteps=5)
    sh = TP.march(R3, dict(G10P, preset_override={"est_mode": "sharp"}), dt, nsteps=5)
    e1_rec, e1_sharp = x[0].hl_est_log[0][3], sh[0].e_log[0][1]
    check("(3) exact_est_record: step 1 recorded e_exact %.17g == est_mode 'sharp' e of step 1 %.17g (rel %.2g)" % (
        e1_rec, e1_sharp, abs(e1_rec - e1_sharp) / e1_sharp), abs(e1_rec - e1_sharp) <= 1e-12 * e1_sharp)


# ------------------------------------------------------------------------------------------------ (4) table rules
def table_rules():
    for rej, dt in TP.RUNS:
        s, res, tr, calls = TP.march(factory(HL.FLAGS_LOCKED), G10P, dt, reject=rej)
        fk = float(s.o["newton_tol"])
        bad = []
        for step in tr.attfull:
            for att in step:
                for e in att["passes"]:
                    t, k = e.get("test"), e["k"]
                    if t in ("rate_gt1", "theta", "pass_budget") and k < 2:
                        bad.append(("k<2", t, k))
                    if t == "floor" and not e["D"] <= fk * e["D"] / e["D_over_nu"] * (1 + 1e-12):
                        bad.append(("floor", k))
                    if t is None and k >= 2 and e.get("raw_rate") is not None and e["raw_rate"] > 1.0:
                        bad.append(("rate>1 passed", k))
        pp = [e.get("test") for x in s.piece_log for e in x.get("v3_passes", []) if e.get("test") in ("theta", "pass_budget")]
        check("(4) hermLOCKED (reject %s, dt %s): floor any k, rate reject / theta / exit only from k = 2, no q > 1 pass "
              "goes on; pieces: no theta, no exit %s" % (list(rej), dt, bad[:2] or ""), not bad and not pp)
    # e_ref: only accepted full steps write it; a fallback leaves it
    seen = []

    class F(object):
        def __new__(cls, prob, **o):
            s = HL.make(prob, HL.FLAGS_LOCKED, **o)
            f0 = s._step_1d

            def _step_1d(S, dt, *a):
                e0 = dict(s._v3_eref)
                out = f0(S, dt, *a)
                seen.append((e0, dict(s._v3_eref), bool(out[1].get("substep_fallback"))))
                return out
            s._step_1d = _step_1d
            return s
    M = types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)
    TP.march(M, G10P, 0.25, reject=(2, 5))
    fb = [x for x in seen if x[2]]
    check("(4) e_ref: %d fallback steps leave e_ref unchanged; accepted full steps set it (%d)" % (
        len(fb), sum(1 for x in seen if not x[2] and x[1] != x[0])), fb and all(x[0] == x[1] for x in fb))
    # piece depth: a piece that always fails is halved down to dt/32, then StepFail (the run stops as failed)
    import test_bn as TB
    s = HL.make(TB.ToyProb(), HL.FLAGS_LOCKED, **dict(R3.RULES_G7, warm_start="off", fallback_schedule="halves",
                                                         substep_net="off"))
    hs = []

    def fail(u0, t0, h):
        hs.append(h)
        raise R3._OneStepFail("test: piece fails")
    s._onestep_1d_solve = fail
    s._subnet_live = True
    try:
        s._onestep_1d(TB.u0_of(s.p.n if hasattr(s.p, "n") else 24), 0.0, 0.5)
        raised = None
    except R3.StepFail as e:
        raised = str(e)[:60]
    check("(4) piece depth: a dt/2 piece (dt 1) is halved to dt/32 = %g (smallest h %g), then StepFail '%s'" % (
        1 / 32, min(hs), raised), raised is not None and min(hs) == 1.0 / 32 and max(hs) == 0.5)
    check("(4) hermLOCKED: flags recorded; refuses another preset / start_tol",
          s.hl_tags["flags"] == HL.FLAGS_LOCKED and s.hl_tags["start_tol"] == 3e-10 and _refuses())


def _refuses():
    import test_bn as TB
    for kw in (dict(preset="g10"), dict(start_tol=1e-7)):
        try:
            HL.make(TB.ToyProb(), HL.FLAGS_LOCKED, **dict(R3.RULES_G7, **kw))
            return False
        except ValueError:
            pass
    return True


def main():
    copy_check()
    pure()
    flags_off()
    exit_flag()
    start_flag()
    est_flag()
    table_rules()
    nf = sum(1 for _n, ok in TP.OK if not ok)
    print("test_hermlocked: %d/%d %s" % (len(TP.OK) - nf, len(TP.OK), "OK" if nf == 0 else "FAILED"))
    return 0 if nf == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
