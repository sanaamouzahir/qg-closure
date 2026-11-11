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
    states and |D| sequences; a legacy (non-v2.1) net is refused under g10p; pieces use the net only with substep_net on.
(3) merge of 10 Nov (nn2_data_v3 86eeec09 pass hook): the hook ON in record-only mode (a recorder and a never-stopping
    nn2_data_v3 Collector), no net: the run byte-identical to bb022135 (no hook) and the event stream identical (every key,
    scalar and array) to 86eeec09's rhem3 with the same recorder.
(4) the hook with a v2.1 net (stub net on the toy, full steps and pieces): record-only (the run equals the same run
    without the hook); per pass the plain d_k, the net's c_k (None when the net did not act), D_k = d_k + c_k exactly,
    u_(k+1) = u_k + D_k; nd / q = what the stop read (|D_k| and its rate under the default).
(5) the open stop-reads switch v3_net_stop_reads (OPEN QUESTION for Sanaa; default 'D' = the merge f8dbba3c): 'd' makes
    the floor / stop / reject read |d_k| and |d_k| / |d_(k-1)|; recorded in the floor knobs and the pass log; a zero net
    under 'd' = the plain run; 'd' without stop_v3 refused."""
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
DATA = "86eeec09"                                        # nn2-data-v3-20261109 tip: the pass hook's reference module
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


def base_module(rev=BASE):
    rel = "integrators/scheme/rhem3.py"
    src = subprocess.run(["git", "-C", SI, "show", "%s:./%s" % (rev, rel)], capture_output=True, check=True).stdout
    m = types.ModuleType("rhem3_" + rev)
    m.__file__ = os.path.join(SI, rel.replace("/", os.sep))
    exec(compile(src.decode("utf-8"), "rhem3_" + rev, "exec"), m.__dict__)
    return m


class Trace:
    """per-step snapshots of the scheme's own logs (no re-implementation): every full-step attempt's pass list, every
    accepted state (stop_hook), the piece log's v3 passes"""

    def __init__(self):
        self.att, self.acc = [], []

    def stop_hook(self, e):
        self.acc.append((e["kind"], float(e["h"]), np.array(e["u"])))


def march(R3m, opts, dt=0.25, nsteps=16, reject=(), net=None, corr=None, hook=None):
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
    if hook is not None:
        sch.pass_hook = hook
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


# 11 Nov (Sanaa): rhem3's plain-Phi pre-tests (nn2-phipre-20261111; options v3_phi_pretest 'on', v3_phi_pretest_piece
# 'floor' by default): on a gate-open pass the plain d_k is tested first; a stop there is labelled 'phi_pre_floor' /
# 'phi_pre_theta' (no net call, D = d, the stop reads |d_k| and q_Phi = q_gate).  Both 'off' = the old labels bit for bit.
PRE_OFF = dict(v3_phi_pretest="off", v3_phi_pretest_piece="off")
PRE_KINDS = ("phi_pre_floor", "phi_pre_theta")


def seq(run, labels=True):
    return [[[(k, dd, DD, t) if labels else (k, dd, DD) for k, dd, DD, t, _n in p] for p in s] for s in run[2].att]


def labels_map(plain, zero):
    """with a ZERO net the pre-test stops exactly where the plain run stops, on the same |d| = |D|: every pass label is
    the plain one, except a pre-test stop, which must sit where the plain run stopped with the matching rule
    (phi_pre_floor <-> floor, phi_pre_theta <-> theta).  Returns (ok, number of pre-test stops)"""
    a, b = seq(plain), seq(zero)
    if seq(plain, False) != seq(zero, False):
        return False, 0
    n = 0
    for sa, sb in zip(a, b):
        for pa, pb in zip(sa, sb):
            for ea, eb in zip(pa, pb):
                if eb[3] in PRE_KINDS:
                    n += 1
                    if ea[3] != eb[3][len("phi_pre_"):]:
                        return False, n
                elif ea[3] != eb[3]:
                    return False, n
    return True, n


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
    lab_ok, n_pre = labels_map(base, z)
    same_states = np.array_equal(np.asarray(base[1]["u"]), np.asarray(z[1]["u"])) and lab_ok
    n_on = sum(1 for s in z[2].att for p in s for e in p if e[4])
    check("a ZERO v2.1 net inside g10p (pre-tests on, the defaults): the plain run's final state and every pass's "
          "|d|, |D|, test, a pre-test stop exactly where the plain run stopped by the matching rule (%d pre-test stops, "
          "%d net passes, %d net calls)" % (n_pre, n_on, len(z[3])),
          same_states and n_pre > 0 and n_on == len(z[3]) and n_on > 0)
    zo = march(R3, dict(preset="g10p", **PRE_OFF), 0.25, net=StubNet(), corr=lambda d: 0.0 * d)
    n_on_o = sum(1 for s in zo[2].att for p in s for e in p if e[4])
    check("a ZERO v2.1 net inside g10p, pre-tests OFF: the plain run's final state and every pass's |d|, |D|, test "
          "exactly (%d net passes, %d net calls)" % (n_on_o, len(zo[3])),
          np.array_equal(np.asarray(base[1]["u"]), np.asarray(zo[1]["u"])) and seq(base) == seq(zo) and
          n_on_o == len(zo[3]) and n_on_o > 0)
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


# ------------------------------------------------------------------------------------------------ (3) the hook, no net
class Spy:
    """every pass_hook event, arrays copied (record only)"""

    def __init__(self):
        self.ev = []

    def __call__(self, e):
        self.ev.append({k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in e.items()})


def same_events(a, b):
    if len(a) != len(b):
        return False, "event count %d vs %d" % (len(a), len(b))
    for i, (x, y) in enumerate(zip(a, b)):
        if set(x) != set(y):
            return False, "event %d keys %s vs %s" % (i, sorted(x), sorted(y))
        for k in x:
            vx, vy = x[k], y[k]
            if isinstance(vx, np.ndarray) or isinstance(vy, np.ndarray):
                if vx is None or vy is None or not np.array_equal(vx, vy):
                    return False, "event %d key %s (array)" % (i, k)
            elif vx != vy and not (isinstance(vx, float) and isinstance(vy, float) and math.isnan(vx) and math.isnan(vy)):
                return False, "event %d key %s: %r vs %r" % (i, k, vx, vy)
    return True, ""


def collector_mod():
    """the nn2_data_v3 core of this tree (its Collector; a huge budget never raises StopStep)"""
    d = os.path.join(S5, "nn2_data_v3", "code")
    if d not in sys.path:
        sys.path.insert(0, d)
    import n2d3_core as K
    return K


def hook_identity():
    B, Dm = base_module(), base_module(DATA)
    K = collector_mod()
    for rej, dt in (((), 0.25), ((2, 5), 0.25), ((), 0.9), ((1,), 0.9)):
        a = march(B, dict(preset="g10p"), dt, reject=rej)
        sp_new, sp_old = Spy(), Spy()
        b = march(R3, dict(preset="g10p"), dt, reject=rej, hook=sp_new)
        ok, why = same(a, b)
        npass = sum(1 for e in sp_new.ev if e["ev"] == "pass")
        check("g10p, no net, hook ON (record only): byte-identical to %s without a hook (reject %s, dt %s; %d events, "
              "%d passes) %s" % (BASE, list(rej), dt, len(sp_new.ev), npass, why), ok and npass > 0)
        march(Dm, dict(preset="g10p"), dt, reject=rej, hook=sp_old)
        ok2, why2 = same_events(sp_old.ev, sp_new.ev)
        check("g10p, no net: the hook's event stream = %s's (every key, scalar, array; %d events) %s" % (
            DATA, len(sp_old.ev), why2), ok2)
        col = K.Collector(np.array, budget=10 ** 9)
        c = march(R3, dict(preset="g10p"), dt, reject=rej, hook=col)
        ok3, why3 = same(a, c)
        check("g10p, no net, a never-stopping nn2_data_v3 Collector attached: byte-identical to %s (%d events) %s" % (
            BASE, col.n_events, why3), ok3 and col.n_events == len(sp_new.ev))


# ------------------------------------------------------------------------------------------------ (4) the hook + a net
def solves_of(ev):
    out, cur = [], None
    for e in ev:
        if e["ev"] == "begin":
            cur = dict(b=e, p=[], end=None)
            out.append(cur)
        elif e["ev"] == "pass":
            cur["p"].append(e)
        else:
            cur["end"] = e
            cur = None
    return out


def net_hook():
    for opts, dt in ((dict(preset="g10p"), 0.25), (dict(preset="g10p", substep_net="on"), 0.9)):
        tag = "full steps" if dt == 0.25 else "full steps + pieces (substep_net on)"
        a = march(R3, opts, dt, net=StubNet(), corr=lambda d: -0.2 * d)
        sp = Spy()
        b = march(R3, opts, dt, net=StubNet(), corr=lambda d: -0.2 * d, hook=sp)
        ok, why = same(a, b)
        check("v2.1 net, %s: the hook is record only (same run as without it) %s" % (tag, why), ok)
        sv = solves_of(sp.ev)
        ps = [p for s in sv for p in s["p"]]
        on = [p for p in ps if p.get("net_on")]
        kinds = sorted(set(s["b"]["kind"] for s in sv for p in s["p"] if p.get("net_on")))
        keys = {"d", "c", "D", "nd_d", "nD", "q_d", "q_D", "net_on", "q_gate", "stop_reads"}
        check("v2.1 net, %s: every pass event carries d, c, D, |d|, |D|, q_d, q_D, stop_reads; net acted on %d of %d "
              "passes (%s)" % (tag, len(on), len(ps), kinds),
              bool(ps) and all(keys <= set(p) for p in ps) and bool(on) and (dt == 0.25 or "piece" in kinds))
        dc = all(np.array_equal(p["D"], p["d"] + p["c"]) and np.allclose(p["c"], -0.2 * p["d"], rtol=1e-14, atol=0)
                 for p in on) and all(p["c"] is None and np.array_equal(p["D"], p["d"]) for p in ps if not p.get("net_on"))
        check("v2.1 net, %s: D_k = d_k + c_k exactly (c = the net's output, -0.2 d); c = None and D = d off the net" % tag,
              dc)
        chain = all(np.array_equal(s["p"][k]["u"] + s["p"][k]["D"], s["p"][k + 1]["u"])
                    for s in sv for k in range(len(s["p"]) - 1))
        endok = all(np.array_equal(s["end"]["u"], s["p"][-1]["u"] + s["p"][-1]["D"]) for s in sv
                    if s["end"] is not None and s["end"]["ok"] and s["p"])
        check("v2.1 net, %s: u_(k+1) = u_k + D_k along every solve; an accepted solve ends at u_k + D_k" % tag,
              chain and endok)
        pre = [p for p in ps if p.get("phi_pre")]
        rd = all(p["stop_reads"] == "D" and p["nd"] == p["nD"] and p["q"] == p["q_D"] for p in ps
                 if not p.get("phi_pre")) and \
            all(p["phi_pre"] in PRE_KINDS and p["test"] == p["phi_pre"] and p["nd"] == p["nd_d"] == p["nD"] and
                p["q"] == (p["q_gate"] if p["kind"] == "full" else p["q_D"]) and p["c"] is None for p in pre)
        check("v2.1 net, %s, default stop_reads 'D', pre-tests on: the event's nd / q = |D_k| / its rate (what the stop "
              "read); on the %d pre-test stops nd = |d_k| (= |D_k|, no net) and q = q_Phi (full steps; pieces: their D-rate)" % (
                  tag, len(pre)), rd and len(pre) > 0)
        spo = Spy()
        march(R3, dict(opts, **PRE_OFF), dt, net=StubNet(), corr=lambda d: -0.2 * d, hook=spo)
        pso = [e for e in spo.ev if e["ev"] == "pass"]
        check("v2.1 net, %s, default stop_reads 'D', pre-tests OFF: the event's nd / q = |D_k| / its rate on every pass; "
              "no pre-test key" % tag, bool(pso) and not any("phi_pre" in p for p in pso) and
              all(p["stop_reads"] == "D" and p["nd"] == p["nD"] and p["q"] == p["q_D"] for p in pso))


# ------------------------------------------------------------------------------------------------ (5) stop-reads switch
def stop_reads():
    check("v3_net_stop_reads default = 'D' (the merge f8dbba3c behaviour, unchanged)",
          R3.OPTIONS["v3_net_stop_reads"] == "D")
    base = march(R3, dict(preset="g10p"), 0.25)
    z = march(R3, dict(preset="g10p", v3_net_stop_reads="d"), 0.25, net=StubNet(), corr=lambda d: 0.0 * d)
    lab_ok, n_pre = labels_map(base, z)
    check("stop_reads 'd' + a ZERO net, pre-tests on = the plain run (final state, every pass's |d|, |D|, test; %d "
          "pre-test stops exactly where the plain run stopped by the matching rule)" % n_pre,
          np.array_equal(np.asarray(base[1]["u"]), np.asarray(z[1]["u"])) and lab_ok and n_pre > 0)
    zo = march(R3, dict(preset="g10p", v3_net_stop_reads="d", **PRE_OFF), 0.25, net=StubNet(), corr=lambda d: 0.0 * d)
    check("stop_reads 'd' + a ZERO net, pre-tests OFF = the plain run (final state, every pass's |d|, |D|, test exactly)",
          np.array_equal(np.asarray(base[1]["u"]), np.asarray(zo[1]["u"])) and seq(base) == seq(zo))
    for pre_opts, opts, dt in [(po, dict(o, **po), t) for po in ({}, PRE_OFF)
                               for o, t in ((dict(preset="g10p"), 0.25), (dict(preset="g10p", substep_net="on"), 0.9))]:
        Dr = march(R3, opts, dt, net=StubNet(), corr=lambda d: -0.5 * d)
        sp = Spy()
        dr = march(R3, dict(opts, v3_net_stop_reads="d"), dt, net=StubNet(), corr=lambda d: -0.5 * d, hook=sp)
        ents = [e for a in (dr[0]._last_st or {}).get("attempts", []) for e in a.get("passes", [])] +             [e for x in dr[0].piece_log for e in x.get("v3_passes", [])]
        pid = set(id(e) for x in dr[0].piece_log for e in x.get("v3_passes", []))   # piece pass entries
        # a full-step pre-test stop reads |d_k| and q_Phi (the gate secant); a piece one (floor only) |d_k| and the
        # piece's own rate; every other pass |d_k| and q_d.  OFF: no pre-test
        rd = all(e.get("stop_reads") == "d" and e.get("nd_stop") == e.get("d") and
                 e.get("q_stop") == (e.get("q_gate") if (e.get("phi_pre") and id(e) not in pid) else e.get("q_d"))
                 for e in ents if "stop_reads" in e) and any("stop_reads" in e for e in ents) and             (not pre_opts or not any(e.get("phi_pre") for e in ents))
        ps = [e for e in sp.ev if e["ev"] == "pass"]
        rd2 = bool(ps) and all(p["nd"] == p["nd_d"] and p["q"] == (p["q_gate"] if (p.get("phi_pre") and p["kind"] == "full") else p["q_d"]) and
                               p["stop_reads"] == "d" for p in ps) and             (not pre_opts or not any("phi_pre" in p for p in ps))
        differ = not np.array_equal(np.asarray(Dr[1]["u"]), np.asarray(dr[1]["u"])) or Dr[2].att != dr[2].att or             pieces(Dr[0]) != pieces(dr[0])
        check("stop_reads 'd' (%s, pre-tests %s): floor / stop / reject read |d_k| and q_d (pre-test stops: |d_k| and "
              "q_Phi) in the pass log and hook events; the decisions differ from 'D' with a -0.5 d net (%s); floor "
              "knobs record 'd' / 'D'" % ("dt 0.25" if dt == 0.25 else "pieces, dt 0.9",
                                          "OFF (old labels exactly)" if pre_opts else "on", "yes" if differ else "no"),
              rd and rd2 and differ and dr[0].floor_knobs["stop_v3"]["stop_reads"] == "d" and
              Dr[0].floor_knobs["stop_v3"]["stop_reads"] == "D")
    try:
        march(R3, dict(preset="g10", v3_net_stop_reads="d"), 0.25)
        refused = False
    except AssertionError as ex:
        refused = "stop_v3" in str(ex)
    check("stop_reads 'd' without stop_v3 (preset g10) is refused", refused)


if __name__ == "__main__":
    if not in_git():
        print("SKIP test_rhem3_g10p_merge: no git checkout with %s (the reference module is read by git show)" % BASE)
        sys.exit(0)
    identity()
    with_net()
    hook_identity()
    net_hook()
    stop_reads()
    n_bad = sum(1 for _n, ok in OK if not ok)
    print("ALL OK (%d checks)" % len(OK) if not n_bad else "%d FAILED of %d" % (n_bad, len(OK)))
    sys.exit(1 if n_bad else 0)
