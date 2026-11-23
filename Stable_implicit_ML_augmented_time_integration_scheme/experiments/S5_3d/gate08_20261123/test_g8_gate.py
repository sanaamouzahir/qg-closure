"""test_g8_gate.py -- laptop tests of g8_gate on the REAL rhem3 / rhem4 / rhem5 / hermlocked modules (the numpy toy of the
rhem3 tests, CPU, no jax; the net's evaluation is stubbed on the instance as in test_rhem5_gate.py; every loop is the
production one).  The scheme under test is built as the delivered HERMES arm is: rhem5.RHEM5 with the per-member gate
on and its caps removed (il_gen_nocap), piece floor reads d, the net in full steps and pieces, lock6 on top.
    python -B test_g8_gate.py
 (1) CONTROL: gate:0.2 (the delivered gate through the wrapper) == the same scheme without the wrapper, bit for bit
     (states, counters, ledger, e_log, v3 counters, pass sequences, pieces, accepted states, net calls) and the same
     pass_hook event stream; the live option pass_gate is 0.2 after the run
 (2) gate:G (0.5, 0.8): every net call sits on a pass with min(1, q_gate) > G; every clean pass with the delivered gate
     open, no pre-test and min(1, q_gate) <= G has no net call; the counters agree with the event stream
 (3) harmful passes: g8_cnt['harmful'] / ['judged'] equal an independent recount from the event stream with the
     t1_records formula rho_hat = |d_(k+1)| / (q_gate,k |d_k|) > 1
 (4) gateoff:G: after the first harmful net pass of a step there is no net call in the rest of that step (the rest of
     the full-step attempt and every fallback piece); before it the calls are gate:G's; steps_latched = the steps
     with a harmful pass; the latch re-arms (a later step calls the net again); at least one latch fired in a piece
     step and one in a full-step attempt over the runs
 (5) the lock's exit rule wraps the variant (install order); refusals: HERM (no net), unknown kind, limit outside
     [0, 1), a second install, a scheme whose delivered gate is not 0.2
 (6) rho_hat() = the t1b estimator on numbers; parse / tag"""
import math
import os
import sys
import types

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
TESTS = os.path.join(SI, "integrators", "tests")
sys.path.insert(0, TESTS)
import test_rhem3_phi_pretest as TP  # noqa: E402  (sets sys.path: SI first; the toy)
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import rhem5 as R5  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402

sys.path.insert(0, HERE)
import g8_gate as G  # noqa: E402

NF = [0]
NOCAP = 1e300
ARM = dict(preset="g10p", substep_net="on", il_gate="on", il_gate_full_max=NOCAP, il_gate_piece_max=NOCAP,
           piece_floor_reads="d")                        # the delivered HERMES arm (il_gen IL2 + il_gen_nocap)
RUNS = (((), 0.9), ((0, 3, 6), 0.9), ((), 0.25), ((1,), 0.5), ((2, 5), 0.25), ((), 0.5))
NETS = (("+0.8 d", lambda d: 0.8 * d), ("-0.9 d", lambda d: -0.9 * d), ("-0.5 d", lambda d: -0.5 * d),
        ("+0.3 d", lambda d: 0.3 * d))


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def factory(variant, lock=True):
    class F(object):
        def __new__(cls, prob, **o):
            s = R5.RHEM5(prob, **HL.scheme_options(HL.FLAGS_LOCK6, **o))
            G.install(s, variant)
            step0 = s.step

            def step(S, dt, tight=False):                # test only: a step marker in the event stream
                if s.pass_hook is not None:
                    s.pass_hook(dict(ev="step"))
                return step0(S, dt, tight=tight)
            s.step = step
            if lock:
                HL.install(s, HL.FLAGS_LOCK6, allow_net=True)
            F.last = s
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


def run(variant, corr, rej, dt, opts=ARM):
    spy = TP.Spy()
    out = TP.march(factory(variant), dict(opts), dt, reject=rej, net=TP.StubNet(), corr=corr, hook=spy)
    return out, spy.ev


def steps_of(ev):
    """the event stream cut into macro steps (the factory's 'step' marker); each step = a list of solves, each solve =
    (kind, [pass events]).  Solves before the first marker (the start) carry no net and are dropped"""
    steps, cur = [], None
    for e in ev:
        if e.get("ev") == "step":
            steps.append([])
            cur = None
        elif e.get("ev") == "begin":
            cur = (e.get("kind"), [])
            if steps:
                steps[-1].append(cur)
        elif e.get("ev") == "pass" and cur is not None:
            cur[1].append(e)
    return steps


def recount(ev):
    """independent of g8_gate: per step, the net passes, their rho_hat and the first harmful one (solve index, pass)"""
    out = []
    for solves in steps_of(ev):
        calls, harm, judged = [], [], 0
        for si, (kind, ps) in enumerate(solves):
            for i, e in enumerate(ps):
                if not e.get("net_on"):
                    continue
                calls.append((si, i, kind, e.get("q_gate")))
                if i + 1 < len(ps):
                    nxt = ps[i + 1]
                    den = float(e["q_gate"]) * float(e["nd_d"])
                    if den > 0 and math.isfinite(den) and math.isfinite(float(nxt["nd_d"])):
                        judged += 1
                        if float(nxt["nd_d"]) / den > 1.0:
                            harm.append((si, i, kind))
        out.append(dict(calls=calls, harm=harm, judged=judged, solves=solves))
    return out


def t_control():
    n = 0
    for nm, corr in NETS:
        for rej, dt in RUNS:
            a, ea = run("herm", corr, rej, dt)
            b, eb = run("gate:0.2", corr, rej, dt)
            ok, why = TP.same(a, b)
            ok2, why2 = TP.same_events(ea, eb)
            n += len(b[3])
            check("(1) control gate:0.2 == no wrapper, net %s reject %s dt %s (%d net calls, %d events) %s %s" % (
                nm, list(rej), dt, len(b[3]), len(eb), why, why2), ok and ok2 and len(eb) > 0)
            check("(1) live pass_gate restored to 0.2 (net %s dt %s)" % (nm, dt), b[0].o["pass_gate"] == 0.2)
            c = b[0].g8_cnt
            check("(1) control counters: calls %d = stub calls %d; nothing closed by the limit or a latch" % (
                c["calls_full"] + c["calls_piece"], len(b[3])),
                c["calls_full"] + c["calls_piece"] == len(b[3]) and c["closed_by_limit"] == 0 and
                c["closed_by_latch"] == 0 and c["steps_latched"] == 0)
    check("(1) the control runs called the net (%d calls)" % n, n > 0)


def t_gate():
    tot = {0.5: [0, 0], 0.8: [0, 0]}
    for g in (0.5, 0.8):
        for nm, corr in NETS:
            for rej, dt in RUNS:
                b, ev = run("gate:%g" % g, corr, rej, dt)
                bad, n_on, closed = [], 0, 0
                for e in ev:
                    if e.get("ev") != "pass" or "net_on" not in e:
                        continue
                    qg, k = e.get("q_gate"), int(e["k"])
                    if e["net_on"]:
                        n_on += 1
                        if not (k >= 2 and qg is not None and min(1.0, qg) > g and e.get("phi_pre") is None):
                            bad.append(("call below the limit", k, qg))
                    elif (k >= 2 and not e.get("cross_l") and qg is not None and math.isfinite(qg) and
                          min(1.0, qg) > 0.2 and e.get("phi_pre") is None):
                        if min(1.0, qg) > g:
                            bad.append(("open gate, no call", k, qg))
                        closed += 1
                c = b[0].g8_cnt
                tot[g][0] += n_on
                tot[g][1] += closed
                check("(2) gate:%g net %s reject %s dt %s: %d calls all above the limit, %d passes closed by the limit "
                      "(counter %d), stub calls %d %s" % (g, nm, list(rej), dt, n_on, closed, c["closed_by_limit"],
                                                         len(b[3]), bad[:2]),
                      not bad and n_on == len(b[3]) == c["calls_full"] + c["calls_piece"] and
                      closed == c["closed_by_limit"] and b[0].o["pass_gate"] == 0.2)
                r = recount(ev)
                check("(3) gate:%g net %s dt %s: harmful %d / judged %d = recount %d / %d" % (
                    g, nm, dt, c["harmful"], c["judged"], sum(len(x["harm"]) for x in r), sum(x["judged"] for x in r)),
                    c["harmful"] == sum(len(x["harm"]) for x in r) and c["judged"] == sum(x["judged"] for x in r) and
                    c["steps_latched"] == 0 and len(b[0].g8_log) == c["harmful"])
    for g in tot:
        check("(2) gate:%g exercised: %d calls, %d passes closed by the limit" % (g, tot[g][0], tot[g][1]),
              tot[g][0] > 0 and tot[g][1] > 0)


def t_latch():
    fired = dict(full=0, piece=0, rearm=0, steps=0)
    for g in (0.2, 0.5, 0.8):
        for nm, corr in NETS:
            for rej, dt in RUNS:
                b, ev = run("gateoff:%g" % g, corr, rej, dt)
                c = b[0].g8_cnt
                r = recount(ev)
                bad, latched, was = [], 0, False
                for x in r:
                    if was and x["calls"]:
                        fired["rearm"] += 1
                    was = False
                    if not x["harm"]:
                        continue
                    latched += 1
                    was = True
                    si, i, kind = x["harm"][0]
                    fired[kind] += 1
                    # the harm of pass i is known at pass i + 1: from pass i + 1 on (and in every later solve of the
                    # step) there is no net call
                    late = [cl for cl in x["calls"] if (cl[0], cl[1]) > (si, i)]
                    if late:
                        bad.append(("net call after a harmful pass", si, i, late[:2]))
                    if len(x["harm"]) != 1:
                        bad.append(("more than one harmful pass in a step", x["harm"]))
                for x in r:                                  # before / without a latch: the calls obey the limit
                    for si, i, kind, qg in x["calls"]:
                        if not min(1.0, qg) > g:
                            bad.append(("call below the limit", qg))
                fired["steps"] += latched
                check("(4) gateoff:%g net %s reject %s dt %s: %d steps latched (counter %d), no call after the harmful "
                      "pass, harmful %d = recount %d %s" % (g, nm, list(rej), dt, latched, c["steps_latched"],
                                                           c["harmful"], sum(len(x["harm"]) for x in r), bad[:2]),
                      not bad and latched == c["steps_latched"] == c["harmful"] and
                      len(b[3]) == c["calls_full"] + c["calls_piece"] and b[0].o["pass_gate"] == 0.2)
                if latched == 0:                         # no harmful pass: gateoff:G is gate:G bit for bit
                    a2, ea = run("gate:%g" % g, corr, rej, dt)
                    ok, why = TP.same(a2, b)
                    check("(4) gateoff:%g with no harmful pass == gate:%g bit for bit (net %s dt %s) %s" % (
                        g, g, nm, dt, why), ok and TP.same_events(ea, ev)[0])
    check("(4) latches fired: %d steps (first harmful pass in a full-step attempt %d, in a piece %d); re-armed %d times"
          % (fired["steps"], fired["full"], fired["piece"], fired["rearm"]),
          fired["steps"] > 0 and fired["full"] > 0 and fired["piece"] > 0 and fired["rearm"] > 0)


def t_lock_and_refusals():
    nm, corr = NETS[0]
    b = TP.march(factory("gateoff:0.8"), dict(ARM), 0.5, net=TP.StubNet(), corr=corr)
    s = b[0]
    check("(5) the lock's exit rule wraps the variant: installed %s, exit tests run %d, budget rejections %d" % (
        getattr(s, "r4_exit_installed", False), s.v3cnt.get("r4_exit_tests", 0), s.v3cnt.get("r4_pass_budget", 0)),
        bool(getattr(s, "r4_exit_installed", False)) and s.v3cnt.get("r4_exit_tests", 0) > 0 and s.g8_installed
        and s.hl_installed)
    for what, fn, exc in (
            ("HERM (no net)", lambda: G.install(HL.make(TP.TB.ToyProb(), HL.FLAGS_LOCK6, **dict(R3.RULES_G7)),
                                                 "gate:0.8"), TypeError),
            ("unknown kind", lambda: G.parse("open:0.8"), ValueError),
            ("limit 1.0", lambda: G.parse("gate:1.0"), ValueError),
            ("limit -0.1", lambda: G.parse("gateoff:-0.1"), ValueError),
            ("second install", lambda: G.install(G.install(_net_scheme(), "gate:0.8"), "gate:0.8"), RuntimeError),
            ("delivered gate 0.4", lambda: G.install(_net_scheme(pass_gate=0.4), "gate:0.8"), ValueError)):
        try:
            fn()
            check("(5) refused: %s" % what, False)
        except exc:
            check("(5) refused: %s" % what, True)
    h = HL.make(TP.TB.ToyProb(), HL.FLAGS_LOCK6, **dict(R3.RULES_G7))
    check("(5) variant 'herm' installs nothing", G.install(h, "herm") is h and not getattr(h, "g8_installed", False)
          and G.finish(h)["g8"]["kind"] is None)


def _net_scheme(**kw):
    o = dict(R3.RULES_G7)
    o.update(warm_start="off", fallback_schedule="halves")
    o.update(ARM)
    o.update(kw)
    return R5.RHEM5(TP.TB.ToyProb(), pass_net=TP.StubNet(), **HL.scheme_options(HL.FLAGS_LOCK6, **o))


def t_pure():
    check("(6) rho_hat = |d_next| / (q |d|)", G.rho_hat(3.0e-9, 0.5, 4.0e-9) == 3.0e-9 / (0.5 * 4.0e-9) and
          G.rho_hat(1.0, 0.0, 1.0) is None and G.rho_hat(float("nan"), 0.5, 1.0) is None and
          G.rho_hat(1.0, 0.5, 0.0) is None and G.rho_hat(1.0, None, 1.0) is None)
    check("(6) parse / tag", G.parse("gate:0.8") == ("gate", 0.8) and G.parse("gateoff:0.8") == ("gateoff", 0.8) and
          G.parse("herm") == (None, None) and G.tag("gate:0.2") == "gate_0p2" and G.tag("gateoff:0.8") == "gateoff_0p8"
          and G.tag("herm") == "herm")
    check("(6) the delivered gate = rhem3's option default pass_gate (%r)" % R3.OPTIONS["pass_gate"],
          G.DELIVERED_GATE == float(R3.OPTIONS["pass_gate"]))


def main():
    t_pure()
    t_control()
    t_gate()
    t_latch()
    t_lock_and_refusals()
    print("test_g8_gate: %d failed" % NF[0])
    return 0 if NF[0] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
