"""test_s8_herm.py -- the NEW HERM(3,1) piece rule (s8_herm31new.install_piece_exit) against the LOCKED 3-D HERM(3,1)
(hermlocked FLAGS_LOCK6), and the multistep start-up levels (s8_herm31new.ramp_levels), on the 24-point numpy toy of
integrators/tests/test_hermlocked.py (TP = integrators/tests/test_rhem3_phi_pretest.py: the production march3, injected
full-step rejections -> fallback pieces).  CPU, numpy only.  The laptop-scale identity check Sanaa asked for (28 Dec).
    python -B test_s8_herm.py
(1) pure: T_k, j_k, q >= 1 -> reject, the k + j > 19 boundary, k < 2 / a decision / no rate untouched.
(2) switch OFF == lock 6 bit for bit (states, counters, ledger, e_log, v3 counters, pass sequences, pieces, accepted
    states, floor knobs) on every toy run (with and without fallbacks).
(3) switch ON, B = 19: every run identical to lock 6 up to the first piece the new test rejects; when no piece is
    rejected (the toy's pieces converge fast) the WHOLE run is bit-identical, and the number of piece exit tests is > 0
    (the test really runs).
(4) switch ON with a test-only small budget (B = 3, forces rejections): the pass_hook event stream is identical up to the
    first rejected piece pass, the rejected piece is halved (n_starthalve grows), exit_rejects > 0 counted, the log rows.
(5) ramp_levels: nlev = 4 levels bit-identical to rhem3.start_ramp1d's three levels (same start counters); nlev = 5
    continues the two-half-step rule; SBDF5 / Adams-Pade 5 / Enright march a few steps from those levels on the toy."""
import copy
import math
import os
import sys
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(SI, "integrators", "tests"))
import test_rhem3_phi_pretest as TP  # noqa: E402  (puts SI first on sys.path; the toy)
import numpy as np  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402
sys.path.insert(0, HERE)
import s8_herm31new as NH  # noqa: E402

FAILS = []
G10P = dict(preset="g10p")


def check(name, cond, info=""):
    print("%-4s %s %s" % ("OK" if cond else "FAIL", name, info), flush=True)
    if not cond:
        FAILS.append(name)


def factory(on, budget=NH.BUDGET, rule="v3exit", target="floor"):
    """rule 'v3exit' (default here: the earlier checks (3), (4), (6) of the v3 + exit mechanism) | 'sec74' (checks (7))"""
    class F(object):
        def __new__(cls, prob, **o):
            s = HL.make(prob, HL.FLAGS_LOCK6, **o)
            NH.install_piece_exit(s, budget=budget, on=on, rule=rule, target=target)
            F.last = s
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


LOCK6 = factory(False)


def pure():
    check("(1) defaults (latest ruling): rule sec74, T_k min(1, q) form", NH.PIECE_RULE == "sec74" and
          NH.PIECE_TARGET == "min1q")
    T = NH.piece_target(3e-10, 2.0, 0.5, "floor")
    check("(1) T_k = tol_p nu (plain floor): 3e-10 * 2 = 6e-10", abs(T - 6e-10) < 1e-24)
    r, i = NH.piece_exit_decide((None, None), 2, 1e-3, 2.0, 0.5, 3e-10, 19, "floor")
    jj = math.ceil(math.log(1e-3 / 6e-10) / math.log(2.0))
    check("(1) floor: j_k = ceil(ln(|d|/T)/ln(1/q)) = %d; k 2 + j %d > 19 -> reject; alt (min1q) j %s = j - 1" % (
        jj, i["j"], i["j_alt"]), i["j"] == jj and r == ("reject", "piece_pass_budget") and i["target"] == "floor"
        and i["j_alt"] == jj - 1)
    a = NH.piece_exit_decide((None, None), 2, 6e-10 * 2 ** 16.5, 2.0, 0.5, 3e-10, 19, "floor")
    b = NH.piece_exit_decide((None, None), 2, 6e-10 * 2 ** 17.5, 2.0, 0.5, 3e-10, 19, "floor")
    check("(1) floor boundary: k 2 + j 17 = 19 kept, k 2 + j 18 = 20 rejected", a[0] == (None, None) and
          a[1]["j"] == 17 and b[0] == ("reject", "piece_pass_budget") and b[1]["j"] == 18)
    try:
        NH.piece_target(3e-10, 2.0, 0.5, "bogus")
        check("(1) unknown T_k form refused", False)
    except ValueError:
        check("(1) unknown T_k form refused", True)
    # -- the pilot's (job 35030090) pasted form 'min1q', kept for the record
    T = NH.piece_target(3e-10, 2.0, 0.5, "min1q")
    check("(1) min1q: T_k = tol_p nu / min(1, q): 3e-10 * 2 / 0.5 = 1.2e-9", abs(T - 1.2e-9) < 1e-24)
    r, i = NH.piece_exit_decide((None, None), 2, 1e-3, 2.0, 0.5, 3e-10, 19, "min1q")
    jj = math.ceil(math.log(1e-3 / 1.2e-9) / math.log(2.0))
    check("(1) j_k = ceil(ln(|d|/T)/ln(1/q)) = %d; k 2 + j %d > 19 -> reject" % (jj, i["j"]),
          i["j"] == jj and r == ("reject", "piece_pass_budget"))
    r, i = NH.piece_exit_decide((None, None), 2, 1e-6, 2.0, 0.1, 3e-10, 19, "min1q")
    check("(1) fast rate: no decision (k + j = %d)" % (2 + i["j"]), r == (None, None) and not i["acted"])
    r, i = NH.piece_exit_decide((None, None), 3, 1e-9, 2.0, 1.0, 3e-10, 19, "min1q")
    check("(1) q >= 1 -> j = inf -> reject", r == ("reject", "piece_pass_budget") and i["j"] is None)
    # boundary k + j = 19 vs 20 at q = 1/2, T = tol nu / q = 1.2e-9
    a = NH.piece_exit_decide((None, None), 2, 1.2e-9 * 2 ** 16.5, 2.0, 0.5, 3e-10, 19, "min1q")
    b = NH.piece_exit_decide((None, None), 2, 1.2e-9 * 2 ** 17.5, 2.0, 0.5, 3e-10, 19, "min1q")
    check("(1) min1q boundary: k 2 + j 17 = 19 kept, k 2 + j 18 = 20 rejected", a[0] == (None, None) and a[1]["j"] == 17 and
          b[0] == ("reject", "piece_pass_budget") and b[1]["j"] == 18)
    check("(1) k < 2, a decision, no rate: untouched",
          NH.piece_exit_decide((None, None), 1, 1.0, 2.0, 0.9, 3e-10, 19)[0] == (None, None) and
          NH.piece_exit_decide(("stop", "floor"), 4, 1.0, 2.0, 0.9, 3e-10, 19)[0] == ("stop", "floor") and
          NH.piece_exit_decide(("reject", "rate_gt1"), 4, 1.0, 2.0, 1.5, 3e-10, 19)[0] == ("reject", "rate_gt1") and
          NH.piece_exit_decide((None, None), 3, 1.0, 2.0, None, 3e-10, 19)[0] == (None, None))
    check("(1) switch default OFF; B = 19 = hermlocked.BUDGET", NH.PIECE_EXIT is False and NH.BUDGET == 19 == HL.BUDGET)


def runs_off_on():
    tot_tests = 0
    for rej, dt in TP.RUNS + (((0, 1, 2, 3, 4, 5, 6, 7), 0.9),):
        a = TP.march(LOCK6, G10P, dt, reject=rej)
        x = TP.march(factory(False), G10P, dt, reject=rej)
        ok, why = TP.same(a, x)
        check("(2) switch OFF == lock 6 (reject %s, dt %s; %d pieces) %s" % (list(rej), dt, len(x[0].piece_log), why), ok)
        y = TP.march(factory(True), G10P, dt, reject=rej)
        s = y[0]
        tot_tests += s.s8_piece["exit_tests"]
        if s.s8_piece["exit_rejects"] == 0:
            ok, why = TP.same(a, y)
            check("(3) switch ON, B 19: no piece rejected -> bit-identical to lock 6 (reject %s, dt %s; %d pieces, %d "
                  "piece exit tests) %s" % (list(rej), dt, len(s.piece_log), s.s8_piece["exit_tests"], why), ok)
        else:
            check("(3) switch ON, B 19 rejected %d pieces (reject %s, dt %s): prefix check in (4) style" % (
                s.s8_piece["exit_rejects"], list(rej), dt), prefix_ok(rej, dt, NH.BUDGET))
    check("(3) the piece exit test ran on the toy (%d tests over the runs)" % tot_tests, tot_tests > 0)


def first_reject_index(ev):
    for i, e in enumerate(ev):
        if e.get("ev") == "pass" and e.get("kind") == "piece" and "piece_pass_budget" in str(e.get("reason", "")) + \
                str(e.get("act", "")) + str(e.get("test", "")):
            return i
    return None


def prefix_ok(rej, dt, budget):
    sa, sb = TP.Spy(), TP.Spy()
    TP.march(LOCK6, G10P, dt, reject=rej, hook=sa)
    y = TP.march(factory(True, budget), G10P, dt, reject=rej, hook=sb)
    i0 = first_reject_index(sb.ev)
    if i0 is None:                                       # find it by the log instead (hook keys differ)
        return False
    same, why = TP.same_events(sa.ev[:i0], sb.ev[:i0])
    differs = not TP.same_events(sa.ev, sb.ev)[0]
    print("     first rejected piece pass at event %d of %d (lock-6 run %d events); prefix %s %s; runs differ after: %s" % (
        i0, len(sb.ev), len(sa.ev), same, why, differs))
    return same and differs


def small_budget():
    rej, dt = (0, 1, 2, 3, 4, 5, 6, 7), 0.9
    sb = TP.Spy()
    y = TP.march(factory(True, 3), G10P, dt, reject=rej, hook=sb)
    s = y[0]
    keys = sorted({k for e in sb.ev if e.get("ev") == "pass" for k in e})
    print("     pass-event keys: %s" % keys)
    a = TP.march(LOCK6, G10P, dt, reject=rej)
    check("(4) test-only B = 3: %d piece exit tests, %d rejects; n_starthalve %d (lock 6: %d); log rows %d" % (
        s.s8_piece["exit_tests"], s.s8_piece["exit_rejects"], s.cnt.d["n_starthalve"], a[0].cnt.d["n_starthalve"],
        len(s.s8_piece_log)),
        s.s8_piece["exit_rejects"] > 0 and s.cnt.d["n_starthalve"] > a[0].cnt.d["n_starthalve"] and
        len(s.s8_piece_log) == s.s8_piece["exit_tests"])
    check("(4) test-only B = 3: events identical to lock 6 up to the first rejected piece pass", prefix_ok(rej, dt, 3))


def dt32_count():
    """(6) the new count (ruling 28 Dec evening): a run that ends at dt/32 because of piece exit rejections alone.
    Test-only B = 2 (every piece not stopped by pass 2 is exit-rejected) -> the halving reaches dt/32 and the run fails;
    end_dt32 and end_dt32_exit_only must be set, with piece_failures == exit_failures == 5 (dt/2 .. dt/32)."""
    rej, dt = (0, 1, 2, 3, 4, 5, 6, 7), 0.9
    F = factory(True, 2)
    err = None
    try:
        TP.march(F, G10P, dt, reject=rej)
    except Exception as ex:                              # the toy march may raise on a failed run
        err = type(ex).__name__
    s = F.RHEM3.last
    sp = s.s8_piece
    check("(6) test-only B = 2: run ends at dt/32 by exit rejections alone: end_dt32 %s, exit_only %s, chain %s (%s)" % (
        sp["end_dt32"], sp["end_dt32_exit_only"], sp["end_chain"], err),
        sp["end_dt32"] and sp["end_dt32_exit_only"] and sp["end_chain"]["piece_failures"] ==
        sp["end_chain"]["exit_failures"] == 5)
    clean = True
    for rej, dt in TP.RUNS:
        y = TP.march(factory(True), G10P, dt, reject=rej)
        clean = clean and not y[0].s8_piece["end_dt32"] and not y[0].s8_piece["end_dt32_exit_only"]
    check("(6) B = 19 toy runs: no dt/32 end recorded", clean)


def sec74_pure():
    D = NH.sec74_decide
    r, i = D(0, 5e-10, 2.0, None, 3e-10, 19)
    check("(7) pure: k 0 stop with q_0 = 1: |d| 5e-10 <= 6e-10", r == ("stop", "floor") and i["tag"] == "stop")
    r, i = D(1, 1e-9, 2.0, 0.5, 3e-10, 19)
    check("(7) pure: k 1 stop by min(1, q) |d| = 5e-10 <= 6e-10 (the plain floor would not stop)",
          r == ("stop", "floor") and 1e-9 > 6e-10)
    r, i = D(1, 1.0, 2.0, 1.5, 3e-10, 19)
    check("(7) pure: k 1, q 1.5: no decision (the v3 q > 1 test is dropped; no exit test before k 2)",
          r == (None, None) and i["tag"] is None)
    r, i = D(2, 1.0, 2.0, 1.5, 3e-10, 19)
    check("(7) pure: k 2, q 1.5: exit test, j = inf -> exit reject (not a q > 0.98 failure: 2 re-formations)",
          r == ("reject", "piece_pass_budget") and i["tag"] == "exit_reject" and i["j"] is None)
    r, i = D(2, 1e-9 * 0.99, 2.0, 0.99, 3e-10, 19)
    check("(7) pure: k 2, q 0.99: no failure yet (needs k >= 3); exit test acts: tag %s" % i["tag"],
          i["tag"] in ("exit_reject", "exit_pass") and r[1] != "q098_after_3_reforms")
    r, i = D(3, 1e-3, 2.0, 0.99, 3e-10, 19)
    check("(7) pure: k 3, q 0.99 > 0.98 after three re-formations -> failure",
          r == ("reject", "q098_after_3_reforms") and i["tag"] == "fail_q098")
    r, i = D(3, 1e-3, 2.0, 0.98, 3e-10, 19)
    check("(7) pure: k 3, q = 0.98 (not > 0.98): exit test instead", i["tag"] in ("exit_reject", "exit_pass"))
    T = 3e-10 * 2.0 / 0.5
    a = D(2, T * 2 ** 16.5, 2.0, 0.5, 3e-10, 19)
    b = D(2, T * 2 ** 17.5, 2.0, 0.5, 3e-10, 19)
    check("(7) pure: exit boundary with T_k = tol_p nu / min(1, q): k 2 + j 17 kept, + j 18 rejected",
          a[0] == (None, None) and a[1]["j"] == 17 and b[0] == ("reject", "piece_pass_budget") and b[1]["j"] == 18)


def sec74_runs():
    F = lambda b=NH.BUDGET: factory(True, b, rule="sec74", target="min1q")  # noqa: E731
    nofb = [(rej, dt) for rej, dt in TP.RUNS if not rej and dt <= 0.25]
    for rej, dt in nofb:
        a = TP.march(LOCK6, G10P, dt, reject=rej)
        y = TP.march(F(), G10P, dt, reject=rej)
        ok, why = TP.same(a, y)
        check("(7) sec74 ON, run with no fallback piece (%d pieces): bit-identical to lock 6 %s" % (
            len(y[0].piece_log), why), ok and len(y[0].piece_log) == 0)
    for rej, dt in TP.RUNS:
        if (rej, dt) in nofb:
            continue
        sa, sb = TP.Spy(), TP.Spy()
        TP.march(LOCK6, G10P, dt, reject=rej, hook=sa)
        y = TP.march(F(), G10P, dt, reject=rej, hook=sb)
        i0 = next((i for i, e in enumerate(sb.ev) if e.get("ev") == "begin" and e.get("kind") == "piece"), None)
        same = i0 is not None and TP.same_events(sa.ev[:i0 + 1], sb.ev[:i0 + 1])[0]
        sp = y[0].s8_piece
        check("(7) sec74 ON (reject %s, dt %s): identical to lock 6 up to the first fallback piece (event %s); counts "
              "stops %d exit tests %d rejects %d fail_q098 %d" % (list(rej), dt, i0, sp["stops"], sp["exit_tests"],
                                                                  sp["exit_rejects"], sp["fail_q098"]),
              same and sp["stops"] > 0 and len(y[0].s8_piece_log) == sp["exit_tests"])
    class GG(object):                                    # test-only: B = 2 and tol_p 1e-30 (no stop before pass 2)
        def __new__(cls, prob, **o):
            s = HL.make(prob, HL.FLAGS_LOCK6, **dict(o, preset_override=dict(piece_floor=1e-30)))
            NH.install_piece_exit(s, budget=2, on=True, rule="sec74", target="min1q")
            GG.last = s
            return s
    G = types.SimpleNamespace(RHEM3=GG, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)
    try:
        TP.march(G, G10P, 0.9, reject=(0, 1, 2, 3, 4, 5, 6, 7))
    except Exception:
        pass
    sp = G.RHEM3.last.s8_piece
    check("(7) sec74, test-only B = 2: dt/32 end by exit rejections alone recorded: %s %s" % (
        sp["end_dt32_exit_only"], sp["end_chain"]), sp["end_dt32"] and sp["end_dt32_exit_only"])


def ramp():
    import test_bn as TB
    import s8_methods as SM
    prob = TB.ToyProb()
    o = dict(R3.RULES_G7)
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off", preset="g10p")
    u0, dt = TB.u0_of(prob.n), 0.25
    s1 = NH.make_herm31(prob, **o)
    S, recs = s1.start_ramp1d(u0, 0.0, dt)
    c1 = dict(s1.cnt.d)
    s2 = NH.make_herm31(prob, **o)
    lv, rec = NH.ramp_levels(s2, u0, 0.0, dt, 4)
    same = all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip([S["uq"], S["um"], S["u"]],
                                                                              [lv[1][1], lv[2][1], lv[3][1]]))
    c2 = dict(s2.cnt.d)
    check("(5) ramp_levels(4) == start_ramp1d levels bit for bit; start counters equal (n_rampsteps %d)" %
          c2.get("n_rampsteps", -1), same and c1.get("n_rampsteps") == c2.get("n_rampsteps") and
          c1.get("n_corr") == c2.get("n_corr"))
    s3 = NH.make_herm31(prob, **o)
    lv5, rec5 = NH.ramp_levels(s3, u0, 0.0, dt, 5)
    check("(5) ramp_levels(5): first four levels = ramp_levels(4)'s, t = %s, start_tol %g, n_rampsteps %s" % (
        rec5["t_levels"], rec5["start_tol"], rec5["counts"].get("n_rampsteps")),
        all(np.array_equal(np.asarray(a[1]), np.asarray(b[1])) for a, b in zip(lv, lv5[:4])) and len(lv5) == 5 and
        rec5["start_tol"] == 3e-10 and rec5["counts"].get("n_rampsteps", 0) == 11)   # 5 ramp sub-steps + 2 per further level
    for name in ("SBDF4", "SBDF5", "AdamsPade5_i", "Enright3"):
        sch = SM.make(name, prob)
        r = SM.march_multistep(sch, lv5, dt, 12)
        check("(5) %s marches from the shared ramp levels on the toy: %s, %d steps, counts %s, start %s" % (
            name, r["status"], r["steps"], {k: v for k, v in sch.c.items() if v}, sch.c_start), r["status"] == "ok")


if __name__ == "__main__":
    pure()
    runs_off_on()
    small_budget()
    dt32_count()
    sec74_pure()
    sec74_runs()
    ramp()
    print("FAILS: %s" % FAILS if FAILS else "all OK")
    sys.exit(1 if FAILS else 0)
