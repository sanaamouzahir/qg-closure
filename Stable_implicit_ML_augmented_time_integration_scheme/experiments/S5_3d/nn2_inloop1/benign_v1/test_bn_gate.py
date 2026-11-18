"""test_bn_gate.py -- bn_gate.RHEM6 on the production rhem3/rhem4/rhem5 modules, marched by march3 on the CPU toy of
integrators/tests/test_rhem3_phi_pretest.py (no jax, no case data).  rhem3/4/5 are imported, never edited.
    <py> -B experiments/S5_3d/nn2_inloop1/benign_v1/test_bn_gate.py
(a) C1 audit: pure; aborts on caps-label with an infinite cap, on substep_net != G5, on live != manifest.
(b) C3 analogue on the toy: RHEM6 with the gate forced closed == rhem3.RHEM3 without a net, bit for bit (states,
    counters, ledger, pass sequences, pieces), g10p, with and without injected rejections.
(c) C2: a net pass followed by a plain pass is reject-tested on q_d = |d_k| / |d_(k-1)| (not on q_D): a stub net that
    shrinks D (c = -0.9 d) on odd passes, G6 closing the gate on even passes.  With bn_rate_after_net 'q_D' (deployed)
    such a pass is rejected (q_D ~ 10 q); with 'q_d' the reject reads the plain rate, checked against the event arrays.
(d) G3 / G4 come from the gate block (manifest), not from the arm: live pass_gate / il_gate_full_max equal it; every net
    call has G3 < q_Phi <= G4 and k >= 2; G6-closed passes are plain, counted, and carry their 7 values.
(e) fixed factor 0.6: on every gate-open pass D = 0.6 d exactly."""
import os
import sys
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
TESTS = os.path.join(SI, "integrators", "tests")
for _d in (SI, TESTS, HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import numpy as np  # noqa: E402
import test_rhem3_phi_pretest as TP  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import rhem5 as R5  # noqa: E402
import bn_gate as BG  # noqa: E402

check = TP.check


def gate_block(g3=0.4, g4=2.5, lo=None, hi=None):
    return dict(G1_k_min=2, G3_q_lower=g3, G4_q_upper=g4, G5_level="full", rate_test_after_net_reads="q_d",
                stop_full_reads="D", G6=dict(channels=list(range(19, 26)), lo=lo or [0.0] * 7, hi=hi or [1.0] * 7,
                                             margin=0.1))


R6 = BG.make_class(R5)


def test_class(g6_fn, corr):
    """RHEM6 with stubbed inputs (7 scalars from g6_fn(k)) and a stubbed net (corr(d))"""
    class T(R6):
        def _bn_inputs(self, d, d_prev, u, un, h, q_in):
            x = np.zeros((26, 1))
            x[19:26, 0] = g6_fn(self._il_ctx[0])
            return x, None

        def _bn_scalars(self, x):
            return [float(v) for v in x[19:26, 0]]

        def _bn_apply(self, x, sc, d):
            return corr(d)
    return T


def mod(cls):
    return types.SimpleNamespace(RHEM3=cls, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


def a_c1():
    g = gate_block()
    live = dict(pass_gate=0.4, full_max=2.5, substep_net="off", stop_reads="D")
    r = BG.c1_audit("benign gen, gate caps", g, live)
    check("(a) C1 passes on matching settings, lists G1..G6", r["ok"] and all(k in r for k in
                                                                             ("G1", "G2", "G3", "G4", "G5", "G6")))
    for why, gg, lv, words in (("infinite cap + caps label", gate_block(g4=1e300), dict(live, full_max=1e300), "gate caps"),
                               ("pieces on under G5 full", g, dict(live, substep_net="on"), ""),
                               ("live G3 != manifest", g, dict(live, pass_gate=0.2), ""),
                               ("live G4 != manifest", g, dict(live, full_max=1e300), "")):
        try:
            BG.c1_audit(words, gg, lv)
            check("(a) C1 aborts: %s" % why, False)
        except BG.C1Abort:
            check("(a) C1 aborts: %s" % why, True)


NET_KNOB_KEYS = ("net", "stop_reads", "phi_pretest", "phi_pretest_piece")   # descriptions a net scheme records


def b_identity():
    for rej, dt in TP.RUNS:
        a = TP.march(R3, dict(preset="g10p"), dt, reject=rej)
        b = TP.march(mod(R6), dict(preset="g10p", il_gate="on", bn_force_closed=True), dt, reject=rej,
                     net=TP.StubNet())
        for sch in (a[0], b[0]):                         # keys a net scheme creates at 0 (never incremented)
            sch.v3cnt = {k: v for k, v in sch.v3cnt.items() if v != 0}
        never = all(x[4] is not True for at in b[2].att for a_ in at for x in a_)
        b[2].att = [[[x[:4] + (None,) for x in a_] for a_ in at] for at in b[2].att]   # net_on False (record) -> None
        check("(b) force-closed: no pass had net_on True", never)
        ok, why = TP.same(a, b, knobs="record-only keys compared below")
        fa = dict(a[0].floor_knobs)
        fb = dict(b[0].floor_knobs)
        fb["stop_v3"] = {k: v for k, v in fb["stop_v3"].items() if k not in NET_KNOB_KEYS}
        ok = ok and fa == fb
        why = why or ("" if fa == fb else "floor knobs")
        check("(b) C3 toy: gate forced closed == RHEM3 no net (reject %s, dt %s) %s" % (list(rej), dt, why), ok)
        check("(b) force-closed passes counted", b[0].bncnt["n_force_closed"] > 0)


def b2_rates_recorded():
    """force-closed: every full pass k >= 1 carries a finite gate rate = |d_k| / |D_(k-1)| (nof's smoke check; job 29556590)"""
    sp = TP.Spy()
    TP.march(mod(R6), dict(preset="g10p", il_gate="on", bn_force_closed=True), 0.25, net=TP.StubNet(), hook=sp)
    ev = [e for e in sp.ev if e.get("ev") == "pass" and e.get("kind") == "full"]
    ok, prev = len(ev) > 0, None
    for e in ev:
        if e["k"] >= 1 and prev is not None:
            q = e.get("q_gate")
            ok = ok and q is not None and abs(q - float(e["nd_d"]) / float(prev["nD"])) <= 1e-15 * max(1.0, q)
        prev = e
    check("(b2) force-closed: q_gate recorded = |d_k| / |D_(k-1)| on every k >= 1 (%d passes)" % len(ev), ok)


def c_rate_after_net():
    g = gate_block(g3=0.05, g4=50.0)
    g6_even_closed = lambda k: [2.0 if k % 2 == 1 else 0.5] * 7       # noqa: E731  out of [0,1]+10% on odd k
    res = {}
    for mode in ("q_D", "q_d"):
        T = test_class(g6_even_closed, lambda d: -0.9 * d)
        sp = TP.Spy()
        s = TP.march(mod(T), dict(preset="g10p", il_gate="on", bn_gate=g, bn_rate_after_net=mode), 0.9, net=TP.StubNet(),
                     hook=sp)
        res[mode] = (s, sp.ev)
    nrm = TP.TB.ToyProb().norm if hasattr(TP.TB.ToyProb(), "norm") else None
    # find plain passes that follow a net pass inside one full solve
    hits_D, hits_d, checked = 0, 0, 0
    for mode, (s, ev) in res.items():
        prev = None
        for e in ev:
            if e.get("ev") != "pass" or e.get("kind") != "full":
                prev = None if e.get("ev") == "begin" else prev
                continue
            if prev is not None and prev.get("net_on") and not e.get("net_on") and e["k"] >= 2 and not e.get("phi_pre"):
                qd = float(e["nd_d"]) / float(prev["nd_d"])
                qD = float(e["nD"]) / float(prev["nD"])
                checked += 1
                if mode == "q_D" and e.get("test") == "rate_gt1" and qD > 1.0:
                    hits_D += 1
                if mode == "q_d":
                    rej = e.get("test") == "rate_gt1"
                    if rej != (qd > 1.0 and float(e["nD"]) > 0):
                        check("(c) q_d mode: reject <=> q_d > 1 at k %d (q_d %.3g, q_D %.3g, test %s)" % (
                            e["k"], qd, qD, e.get("test")), False)
                    hits_d += int(qD > 1.0 and not rej)
            prev = e
    check("(c) C2: plain passes after a net pass were exercised (%d)" % checked, checked > 0)
    check("(c) C2: deployed q_D rejects such a pass on q_D > 1 (%d)" % hits_D, hits_D > 0)
    check("(c) C2: q_d mode does NOT reject where q_D > 1 but q_d <= 1 (%d), counters %s" % (
        hits_d, res["q_d"][0][0].bncnt), hits_d > 0 and res["q_d"][0][0].bncnt["n_q_d_saved"] > 0)
    _ = nrm


def d_gate_values():
    g = gate_block(g3=0.4, g4=1.2)
    T = test_class(lambda k: [0.5] * 7 if k != 3 else [5.0] * 7, lambda d: -0.2 * d)
    for dt in (0.25, 0.9):
        sp = TP.Spy()
        s = TP.march(mod(T), dict(preset="g10p", il_gate="on", bn_gate=g), dt, net=TP.StubNet(), hook=sp)[0]
        check("(d) live pass_gate / full max = manifest G3 / G4", float(s.o["pass_gate"]) == 0.4 and
              float(s.il["il_gate_full_max"]) == 1.2)
        calls = [e for e in sp.ev if e.get("ev") == "pass" and e.get("net_on")]
        ok = all(e["k"] >= 2 and 0.4 < e["q_gate"] <= 1.2 for e in calls)
        check("(d) every net call: k >= 2 and G3 < q_Phi <= G4 (dt %s, %d calls)" % (dt, len(calls)), ok)
        g6 = [e for e in sp.ev if e.get("ev") == "pass" and e.get("g6_closed")]
        check("(d) G6-closed passes are plain and counted (dt %s: %d = %d)" % (dt, len(g6), s.bncnt["n_g6_closed"]),
              len(g6) == s.bncnt["n_g6_closed"] and all((not e["net_on"]) and e["k"] == 3 and e["g6_vals"] == [5.0] * 7
                                                       for e in g6))
    try:
        TP.march(mod(T), dict(preset="g10p", il_gate="on"), 0.25, net=TP.StubNet())
        check("(d) no manifest gate -> refused", False)
    except BG.C1Abort:
        check("(d) no manifest gate -> refused", True)


def e_fixed():
    g = gate_block(g3=0.05, g4=50.0)

    class F(R6):
        def _bn_inputs(self, d, d_prev, u, un, h, q_in):
            x = np.zeros((26, 1))
            x[19:26, 0] = 0.5
            return x, None

        def _bn_scalars(self, x):
            return [float(v) for v in x[19:26, 0]]
    sp = TP.Spy()
    s = TP.march(mod(F), dict(preset="g10p", il_gate="on", bn_gate=g, bn_fixed_factor=0.6), 0.25, net=TP.StubNet(),
                 hook=sp)[0]
    calls = [e for e in sp.ev if e.get("ev") == "pass" and e.get("net_on")]
    ok = len(calls) > 0 and all(np.array_equal(np.asarray(e["D"]), np.asarray(e["d"]) + (0.6 - 1.0) * np.asarray(e["d"]))
                                for e in calls)
    check("(e) fixed factor: D = d + (0.6 - 1) d on every gate-open pass (%d), n_fixed %d" % (len(calls),
                                                                                             s.bncnt["n_fixed"]), ok)


if __name__ == "__main__":
    a_c1()
    b_identity()
    b2_rates_recorded()
    c_rate_after_net()
    d_gate_values()
    e_fixed()
    bad = [n for n, c in TP.OK if not c]
    print("%d checks, %d failed" % (len(TP.OK), len(bad)))
    sys.exit(1 if bad else 0)
