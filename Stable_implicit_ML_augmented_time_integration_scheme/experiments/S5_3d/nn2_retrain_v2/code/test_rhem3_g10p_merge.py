"""test_rhem3_g10p_merge.py -- Sanaa ruling 3 (10 Nov): the merged rhem3 (v2.1 trainer branch + g10p stop rule v3 of
bb022135) runs a v2.1 pass net inside g10p's pass loop, and g10p WITHOUT a net is byte-identical to bb022135.
    python -B test_rhem3_g10p_merge.py           (needs git: the reference module is bb022135's rhem3.py, read by git show)
Production modules only: integrators.scheme.rhem3 (this tree) and bb022135's rhem3.py (the same file at that commit),
both marched by integrators.scheme.march3 on the 24-point toy of beat_ark3_night/code/test_bn.py (numpy, CPU, seconds).
(1) no net: g10p (and g10, g10s) at dt 0.25 / 0.9 and with injected rejections: the same final state (array_equal), the
    same counters, ledger, error log, v3 counters, the same per-attempt pass sequence (k, |d_k|, |D_k|, test) of every
    full-step attempt and the same per-pass |D| of every fallback piece, the same accepted states (stop_hook).
(2) with a v2.1 net (the net's evaluation _nn2_corr stubbed on the instance; the loops run unchanged): never on pass 0 or
    1; on clean passes k >= 2 with an open gate; D_k = d_k + c_k; q_in = the gate secant; a zero net gives the plain run's
    states and |D| sequences; a legacy (non-v2.1) net is refused under g10p; pieces use the net only with substep_net on."""
import copy
import math
import os
import subprocess
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(HERE))
SI = os.path.dirname(os.path.dirname(S5))
sys.dont_write_bytecode = True
for _d in (os.path.join(S5, "beat_ark3_night", "code"),):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import numpy as np  # noqa: E402
import test_bn as TB  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
BASE = "bb022135"
OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def in_git():
    try:
        return subprocess.run(["git", "-C", SI, "rev-parse", "--verify", BASE + "^{commit}"], capture_output=True,
                              timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def base_module():
    rel = "integrators/scheme/rhem3.py"
    src = subprocess.run(["git", "-C", SI, "show", "%s:./%s" % (BASE, rel)], capture_output=True, check=True).stdout
    m = types.ModuleType("rhem3_bb022135")
    m.__file__ = os.path.join(SI, rel.replace("/", os.sep))
    exec(compile(src.decode("utf-8"), "rhem3_bb022135", "exec"), m.__dict__)
    return m


class Trace:
    """per-step snapshots of the scheme's own logs (no re-implementation): every full-step attempt's pass list, every
    accepted state (stop_hook), the piece log's v3 passes"""

    def __init__(self):
        self.att, self.acc = [], []

    def stop_hook(self, e):
        self.acc.append((e["kind"], float(e["h"]), np.array(e["u"])))


def march(R3m, opts, dt=0.25, nsteps=16, reject=(), net=None, corr=None):
    import importlib
    M3 = importlib.import_module("integrators.scheme.march3")
    prob = TB.ToyProb()
    o = dict(R3m.RULES_G7)
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(opts)
    sch = R3m.RHEM3(prob, pass_net=net, **o) if net is not None else R3m.RHEM3(prob, **o)
    sch.piece_log = []
    tr = Trace()
    sch.stop_hook = tr.stop_hook
    calls = []
    if corr is not None:                                 # the net's evaluation only; every loop is the production one
        def _nn2_corr(d, d_prev, u, un, h, q_in):
            calls.append(dict(d=np.array(d), d_prev=None if d_prev is None else np.array(d_prev), q_in=float(q_in)))
            return corr(d)
        sch._nn2_corr = _nn2_corr
    body0, cnt = sch._step_body, [0]

    def body(S, h, tight):
        cnt[0] += 1
        if cnt[0] - 1 in reject:
            sch._last_st = dict(getattr(sch, "_last_st", None) or {}, attempts=[])
            raise R3m.StepFail("test: injected rejection")
        try:
            return body0(S, h, tight)
        finally:
            st = getattr(sch, "_last_st", None) or {}
            tr.att.append(copy.deepcopy([[(e.get("k"), e.get("d"), e.get("D"), e.get("test"), e.get("net_on"))
                                          for e in a.get("passes", [])] for a in st.get("attempts", [])]))
    sch._step_body = body
    r = M3.march(sch, TB.u0_of(prob.n), 0.0, dt, nsteps * dt, start="ramp1d")
    return sch, r, tr, calls


def pieces(sch):
    return [[(e["k"], e["D"], e["test"]) for e in x.get("v3_passes", [])] for x in sch.piece_log]


def same(a, b):
    sa, ra, ta, _ = a
    sb, rb, tb, _ = b
    if not np.array_equal(np.asarray(ra["u"]), np.asarray(rb["u"])):
        return False, "final state"
    if dict(sa.cnt.d) != dict(sb.cnt.d):
        return False, "counters"
    if sa.led.totals_by_key() != sb.led.totals_by_key():
        return False, "ledger"
    if [e for _t, e in sa.e_log] != [e for _t, e in sb.e_log]:
        return False, "e_log"
    if sa.v3cnt != sb.v3cnt:
        return False, "v3 counters"
    if ta.att != tb.att:
        return False, "full-step pass sequences"
    if pieces(sa) != pieces(sb):
        return False, "piece pass sequences"
    if len(ta.acc) != len(tb.acc) or any(x[0] != y[0] or x[1] != y[1] or not np.array_equal(x[2], y[2])
                                         for x, y in zip(ta.acc, tb.acc)):
        return False, "accepted states"
    if sa.floor_knobs != sb.floor_knobs:
        return False, "floor knobs"
    return True, ""


class StubNet:
    """an object rhem3 recognises as an NN2 v2.1 pass net (g7 features + target_norm); its evaluation is stubbed"""

    def __init__(self, v21=True):
        self.meta = {"features_version": R3.G7_FEATURES_VERSION, "macs_per_point": 0}
        if v21:
            self.meta["target_norm"] = {"rule": "dmax", "sigma": [1.0] * 5}


# ------------------------------------------------------------------------------------------------ (1) no net
def identity():
    B = base_module()
    for pre in ("g10p", "g10", "g10s"):
        for rej, dt in (((), 0.25), ((2, 5), 0.25), ((), 0.9), ((1,), 0.9)):
            a = march(B, dict(preset=pre), dt, reject=rej)
            b = march(R3, dict(preset=pre), dt, reject=rej)
            ok, why = same(a, b)
            npass = sum(len(p) for s in b[2].att for p in s)
            check("%s, no net: byte-identical to %s (reject %s, dt %s; %d steps, %d full-step passes, %d pieces, "
                  "%d accepted states) %s" % (pre, BASE, list(rej), dt, len(b[2].att), npass, len(b[0].piece_log),
                                              len(b[2].acc), why), ok)
            if pre == "g10p" and dt == 0.9 and not rej:
                check("g10p dt 0.9 exercises fallback pieces (%d) and full-step attempts (%d)" % (
                    len(b[0].piece_log), len(b[2].att)), len(b[0].piece_log) > 0 and len(b[2].att) > 0)


# ------------------------------------------------------------------------------------------------ (2) with a net
def with_net():
    base = march(R3, dict(preset="g10p"), 0.25)
    z = march(R3, dict(preset="g10p"), 0.25, net=StubNet(), corr=lambda d: 0.0 * d)
    same_states = np.array_equal(np.asarray(base[1]["u"]), np.asarray(z[1]["u"])) and \
        [[[(k, dd, DD, t) for k, dd, DD, t, _n in p] for p in s] for s in base[2].att] == \
        [[[(k, dd, DD, t) for k, dd, DD, t, _n in p] for p in s] for s in z[2].att]
    n_on = sum(1 for s in z[2].att for p in s for e in p if e[4])
    check("a ZERO v2.1 net inside g10p: the plain run's final state and every pass's |d|, |D|, test (%d net passes, "
          "%d net calls)" % (n_on, len(z[3])), same_states and n_on == len(z[3]) and n_on > 0)
    s, r, tr, calls = march(R3, dict(preset="g10p"), 0.25, net=StubNet(), corr=lambda d: -0.2 * d)
    full = [e for st in tr.att for p in st for e in p]
    on_k = sorted(set(e[0] for e in full if e[4]))
    check("v2.1 net under g10p full steps: never on pass 0 or 1 (clean-q rule v21_cross_l); on from pass 2 (net on at "
          "k %s)" % on_k, on_k and min(on_k) >= 2 and all(not e[4] for e in full if e[0] in (0, 1)))
    att_ok = all(abs(e[2] - 0.8 * e[1]) <= 1e-12 * e[1] for e in full if e[4]) and \
        all(e[2] == e[1] for e in full if not e[4])
    check("D_k = d_k + c_k on net passes (c = -0.2 d: |D| = 0.8 |d|), D_k = d_k elsewhere", att_ok)
    ents = [e for a in (s._last_st or {}).get("attempts", []) for e in a.get("passes", [])]
    qok = all((not e.get("net_on")) or abs(e["q_in"] - e["q_gate"]) <= 1e-15 for e in ents) and \
        any(e.get("net_on") for e in ents)
    check("q_in fed to the net = the gate secant (g7_q_in; after a net pass |d_k + c_(k-1)| / |D_(k-1)|)", qok)
    check("the net is counted (n_net_pass %d, n_gate_off %d); floor knobs name the net rule" % (
        s.cnt.d["n_net_pass"], s.cnt.d["n_gate_off"]),
        s.cnt.d["n_net_pass"] == len([e for e in full if e[4]]) == len(calls) and "net" in s.floor_knobs["stop_v3"])
    try:
        march(R3, dict(preset="g10p"), 0.25, net=StubNet(v21=False), corr=lambda d: 0.0 * d)
        refused = False
    except AssertionError as ex:
        refused = "v2.1" in str(ex)
    check("a legacy (non-v2.1) pass net is refused under g10p", refused)
    p_off = march(R3, dict(preset="g10p"), 0.9, net=StubNet(), corr=lambda d: -0.2 * d)
    p_on = march(R3, dict(preset="g10p", substep_net="on"), 0.9, net=StubNet(), corr=lambda d: -0.2 * d)
    np_off = sum(1 for x in p_off[0].piece_log for e in x.get("v3_passes", []) if e.get("net_on"))
    np_on = sum(1 for x in p_on[0].piece_log for e in x.get("v3_passes", []) if e.get("net_on"))
    k_on = sorted(set(e["k"] for x in p_on[0].piece_log for e in x.get("v3_passes", []) if e.get("net_on")))
    check("pieces: no net with substep_net off (%d net passes); with substep_net on the net acts from pass 2 only (%d "
          "passes, k %s)" % (np_off, np_on, k_on), np_off == 0 and np_on > 0 and min(k_on) >= 2)


if __name__ == "__main__":
    if not in_git():
        print("SKIP test_rhem3_g10p_merge: no git checkout with %s (the reference module is read by git show)" % BASE)
        sys.exit(0)
    identity()
    with_net()
    n_bad = sum(1 for _n, ok in OK if not ok)
    print("ALL OK (%d checks)" % len(OK) if not n_bad else "%d FAILED of %d" % (n_bad, len(OK)))
    sys.exit(1 if n_bad else 0)
