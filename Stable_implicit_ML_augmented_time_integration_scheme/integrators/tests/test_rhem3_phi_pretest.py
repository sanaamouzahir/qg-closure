"""test_rhem3_phi_pretest.py -- option v3_phi_pretest (Sanaa 11 Nov): the g7 rule 3 / g6 "plain Phi tested before the
net" (HOI 1-D integrators/sanaa/rhem3.py:817-831) restored in the 3-D g10p scheme with an NN2 v2.1 pass net.
    python -B integrators/tests/test_rhem3_phi_pretest.py      (needs git: the reference is 4ff4bdab's rhem3.py)
Production modules only: integrators.scheme.rhem3 (this tree) and 4ff4bdab's rhem3.py (git show), marched by
integrators.scheme.march3 on the 24-point toy of experiments/S5_3d/beat_ark3_night/code/test_bn.py (numpy, CPU).  The
net's evaluation _nn2_corr is stubbed on the instance (as test_rhem3_g10p_merge.py); every loop is the production one.
(a) no net (g10p, g10, g10s; dt 0.25 / 0.9; injected rejections): byte-identical to 4ff4bdab (states, counters, ledger,
    e_log, v3 counters, pass sequences, piece passes, accepted states, floor knobs) and the same pass_hook event stream.
(b) a v2.1 net with v3_phi_pretest 'off': byte-identical to 4ff4bdab with the same net (the floor knobs differ only by
    the added record key stop_v3.phi_pretest = 'off'), the same net calls and the same pass_hook event stream.
(c) a v2.1 net with 'on' (the default): where the plain relative test F(q_Phi)|d_k| <= theta e_ref holds on an open-gate
    pass k >= 2, the step stops at k with u_k + d_k ('theta_pre'), no net call; net calls drop; everything before the
    first firing is identical to 'off'; on every pass where the net WAS called the pre-test did not hold; with theta
    1e-30 (the pre-test can never hold) 'on' == 'off' byte for byte.
(d) pieces: _v3_net is never given a pre-test threshold in a piece; no piece pass carries phi_pre; with the pre-test
    unable to fire, piece passes are identical to 'off'."""
import copy
import math
import os
import subprocess
import sys
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
for _d in (os.path.join(SI, "experiments", "S5_3d", "beat_ark3_night", "code"),):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import numpy as np  # noqa: E402
import test_bn as TB  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
BASE = "4ff4bdab"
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


class StubNet:
    """an object rhem3 recognises as an NN2 v2.1 pass net (g7 features + target_norm); its evaluation is stubbed"""

    def __init__(self):
        self.meta = {"features_version": R3.G7_FEATURES_VERSION, "macs_per_point": 0,
                     "target_norm": {"rule": "dmax", "sigma": [1.0] * 5}}


class Spy:
    """every pass_hook event, arrays copied (record only)"""

    def __init__(self):
        self.ev = []

    def __call__(self, e):
        self.ev.append({k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in e.items()})


class Trace:
    def __init__(self):
        self.att, self.acc, self.attfull = [], [], []

    def stop_hook(self, e):
        self.acc.append((e["kind"], float(e["h"]), np.array(e["u"])))


def march(R3m, opts, dt=0.25, nsteps=16, reject=(), net=None, corr=None, hook=None, spy_net=None):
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
    if corr is not None:
        def _nn2_corr(d, d_prev, u, un, h, q_in):
            calls.append(float(q_in))
            return corr(d)
        sch._nn2_corr = _nn2_corr
    if spy_net is not None:                              # record the pre-test threshold handed to every _v3_net call
        v3n = sch._v3_net

        def _v3_net(*a, **kw):
            spy_net.append((bool(kw.get("piece")), kw.get("pre_thr")))
            return v3n(*a, **kw)
        sch._v3_net = _v3_net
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
            tr.attfull.append(copy.deepcopy([dict(e_ref=a.get("e_ref"), passes=[dict(x) for x in a.get("passes", [])])
                                              for a in st.get("attempts", [])]))
    sch._step_body = body
    r = M3.march(sch, TB.u0_of(prob.n), 0.0, dt, nsteps * dt, start="ramp1d")
    return sch, r, tr, calls


def pieces(sch):
    return [[(e["k"], e["D"], e["test"], e.get("net_on")) for e in x.get("v3_passes", [])] for x in sch.piece_log]


def knobs_wo_pretest(fk):
    fk = copy.deepcopy(fk)
    if isinstance(fk.get("stop_v3"), dict):
        fk["stop_v3"].pop("phi_pretest", None)
    return fk


def same(a, b, knobs="exact", pre_zero=False):
    sa, ra, ta, ca = a
    sb, rb, tb, cb = b
    if not np.array_equal(np.asarray(ra["u"]), np.asarray(rb["u"])):
        return False, "final state"
    if dict(sa.cnt.d) != dict(sb.cnt.d):
        return False, "counters"
    if sa.led.totals_by_key() != sb.led.totals_by_key():
        return False, "ledger"
    if [e for _t, e in sa.e_log] != [e for _t, e in sb.e_log]:
        return False, "e_log"
    va, vb = dict(sa.v3cnt), dict(sb.v3cnt)
    if pre_zero:                                         # 'on' adds the record key n_stop_theta_pre; it must be 0
        if vb.pop("n_stop_theta_pre", 0) != 0 or va.pop("n_stop_theta_pre", 0) != 0:
            return False, "n_stop_theta_pre != 0"
    if va != vb:
        return False, "v3 counters"
    if ta.att != tb.att:
        return False, "full-step pass sequences"
    if pieces(sa) != pieces(sb):
        return False, "piece pass sequences"
    if len(ta.acc) != len(tb.acc) or any(x[0] != y[0] or x[1] != y[1] or not np.array_equal(x[2], y[2])
                                         for x, y in zip(ta.acc, tb.acc)):
        return False, "accepted states"
    if ca != cb:
        return False, "net calls"
    if knobs == "exact" and sa.floor_knobs != sb.floor_knobs:
        return False, "floor knobs"
    if knobs == "wo_pretest" and knobs_wo_pretest(sa.floor_knobs) != knobs_wo_pretest(sb.floor_knobs):
        return False, "floor knobs (without phi_pretest)"
    return True, ""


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


RUNS = (((), 0.25), ((2, 5), 0.25), ((), 0.9), ((1,), 0.9))
NETS = (("zero", lambda d: 0.0 * d), ("-0.2 d", lambda d: -0.2 * d), ("+0.3 d", lambda d: 0.3 * d))


# ------------------------------------------------------------------------------------------------ (a) no net
def no_net(B):
    check("option default v3_phi_pretest = 'on'", R3.OPTIONS["v3_phi_pretest"] == "on")
    for pre in ("g10p", "g10", "g10s"):
        for rej, dt in RUNS:
            for setting in ("on", "off"):
                a = march(B, dict(preset=pre), dt, reject=rej)
                b = march(R3, dict(preset=pre, v3_phi_pretest=setting), dt, reject=rej)
                ok, why = same(a, b)
                check("(a) %s, no net, v3_phi_pretest %s: byte-identical to %s (reject %s, dt %s; %d steps) %s" % (
                    pre, setting, BASE, list(rej), dt, len(b[2].att), why), ok)
    for rej, dt in RUNS:
        sa, sb = Spy(), Spy()
        march(B, dict(preset="g10p"), dt, reject=rej, hook=sa)
        march(R3, dict(preset="g10p"), dt, reject=rej, hook=sb)
        ok, why = same_events(sa.ev, sb.ev)
        check("(a) g10p, no net: the pass_hook event stream = %s's (reject %s, dt %s; %d events) %s" % (
            BASE, list(rej), dt, len(sb.ev), why), ok and len(sb.ev) > 0)


# ------------------------------------------------------------------------------------------------ (b) net, pretest off
def net_off(B):
    for nm, corr in NETS:
        for opts, rej, dt in ((dict(preset="g10p"), (), 0.25), (dict(preset="g10p"), (2, 5), 0.25),
                              (dict(preset="g10p", substep_net="on"), (), 0.9),
                              (dict(preset="g10p", v3_net_stop_reads="d"), (), 0.25)):
            sa, sb = Spy(), Spy()
            a = march(B, opts, dt, reject=rej, net=StubNet(), corr=corr, hook=sa)
            b = march(R3, dict(opts, v3_phi_pretest="off"), dt, reject=rej, net=StubNet(), corr=corr, hook=sb)
            ok, why = same(a, b, knobs="wo_pretest")
            ok2, why2 = same_events(sa.ev, sb.ev)
            check("(b) net %s, %s, v3_phi_pretest off: byte-identical to %s with the same net (reject %s, dt %s; %d net "
                  "calls; hook events %d) %s %s" % (nm, opts, BASE, list(rej), dt, len(b[3]), len(sb.ev), why, why2),
                  ok and ok2 and len(b[3]) > 0 and b[0].floor_knobs["stop_v3"]["phi_pretest"] == "off" and
                  "n_stop_theta_pre" not in b[0].v3cnt)


# ------------------------------------------------------------------------------------------------ (c) net, pretest on
def fired_passes(tr):
    out = []
    for i, st in enumerate(tr.attfull):
        for j, a in enumerate(st):
            for e in a["passes"]:
                if e.get("phi_pre"):
                    out.append((i, j, a, e))
    return out


def net_on():
    theta = None
    total_fired = 0
    for nm, corr in NETS:
        for opts, dt in ((dict(preset="g10p"), 0.25), (dict(preset="g10p"), 0.5),
                         (dict(preset="g10p", v3_net_stop_reads="d"), 0.25)):
            spn = []
            off = march(R3, dict(opts, v3_phi_pretest="off"), dt, net=StubNet(), corr=corr)
            sp = Spy()
            on = march(R3, dict(opts), dt, net=StubNet(), corr=corr, hook=sp, spy_net=spn)
            s, tr = on[0], on[2]
            theta = s.theta
            fired = fired_passes(tr)
            total_fired += len(fired)
            tag = "(c) net %s, %s, dt %s" % (nm, opts, dt)
            # every firing: k >= 2, the last pass of its attempt, test theta_pre, D = d, no net, the stop held on q_Phi
            fok = all(e["k"] >= 2 and e is a["passes"][-1] and e.get("test") == "theta_pre" and e.get("stop") ==
                      "theta_pre" and e["D"] == e["d"] and not e.get("net_on") and a["e_ref"] is not None and
                      e["q_stop"] == e["q_gate"] and e["nd_stop"] == e["d"] and
                      R3.fac_g7(e["q_gate"]) * e["d"] <= theta * a["e_ref"] for _i, _j, a, e in fired)
            check("%s: %d pre-test stops, each at k >= 2 on the plain update (D = d, net off, test 'theta_pre', "
                  "F(q_Phi)|d| <= theta e_ref, q_Phi = the gate secant); v3cnt n_stop_theta_pre = %d" % (
                      tag, len(fired), s.v3cnt.get("n_stop_theta_pre", -1)),
                  fok and s.v3cnt.get("n_stop_theta_pre") == len(fired) and
                  s.floor_knobs["stop_v3"]["phi_pretest"] == "on")
            # no net call on a firing pass: calls == net_on passes (full steps; pieces off here)
            n_on = sum(1 for st in tr.attfull for a in st for e in a["passes"] if e.get("net_on"))
            check("%s: net calls = net passes (%d = %d): the firing passes call no net; calls on %d vs off %d" % (
                tag, len(on[3]), n_on, len(on[3]), len(off[3])),
                len(on[3]) == n_on == s.cnt.d["n_net_pass"] and (len(on[3]) < len(off[3]) if fired else True))
            # where the net WAS called on a full step k >= 2 with e_ref, the pre-test did not hold
            nh = all(not (e.get("net_on") and e["k"] >= 2 and a["e_ref"] is not None) or
                     R3.fac_g7(e["q_gate"]) * e["d"] > theta * a["e_ref"]
                     for st in tr.attfull for a in st for e in a["passes"])
            check("%s: on every net-called pass the pre-test did not hold (F(q_Phi)|d| > theta e_ref)" % tag, nh)
            # hook: the firing pass event c None, D = d, phi_pre True, act stop; the solve ends at u_k + d_k
            hev = [e for e in sp.ev if e["ev"] == "pass" and e.get("phi_pre")]
            ends = []
            cur = None
            for e in sp.ev:
                if e["ev"] == "pass":
                    cur = e
                elif e["ev"] == "end" and cur is not None and cur.get("phi_pre"):
                    ends.append(e["ok"] and np.array_equal(e["u"], cur["u"] + cur["d"]) and e["reason"] == "theta_pre")
            hok = len(hev) == len(fired) and all(e["c"] is None and np.array_equal(e["D"], e["d"]) and
                                                 e["net_on"] is False and e["act"] == "stop" and e["test"] == "theta_pre"
                                                 for e in hev) and len(ends) == len(hev) and all(ends)
            check("%s: pass_hook firing events (%d): c None, D = d, net_on False, phi_pre True, stop; the solve ends at "
                  "u_k + d_k" % (tag, len(hev)), hok)
            # identical to 'off' before the first firing (steps, and the firing step's earlier passes)
            if fired:
                i0, j0, a0, e0 = fired[0]
                pre_same = tr.att[:i0] == off[2].att[:i0] and len(off[2].att) > i0
                k0 = e0["k"]
                st_on, st_off = tr.att[i0], off[2].att[i0]
                prefix = st_on[:j0] == st_off[:j0] and st_on[j0][:k0] == st_off[j0][:k0]
                acc_same = all(x[0] == y[0] and x[1] == y[1] and np.array_equal(x[2], y[2])
                               for x, y in zip(tr.acc[:i0], off[2].acc[:i0]))
                check("%s: before the first firing (step %d, pass %d) identical to 'off' (pass sequences, accepted "
                      "states); 'off' continued with the net there" % (tag, i0, k0),
                      pre_same and prefix and acc_same and st_off[j0][k0][4])
            check("%s: _v3_net never gets a pre-test threshold in a piece; full steps get one only from pass 2" % tag,
                  all(t is None for pc, t in spn if pc))
    check("(c) the pre-test fired in the scenarios above (%d firings in total)" % total_fired, total_fired > 0)
    # theta 1e-30: the relative stop (and so the pre-test) can never hold -> 'on' == 'off' byte for byte
    for nm, corr in NETS:
        for opts, dt in ((dict(preset="g10p"), 0.25), (dict(preset="g10p", substep_net="on"), 0.9)):
            a = march(R3, dict(opts, v3_phi_pretest="off", theta=1e-30), dt, net=StubNet(), corr=corr)
            b = march(R3, dict(opts, theta=1e-30), dt, net=StubNet(), corr=corr)
            ok, why = same(a, b, knobs="wo_pretest", pre_zero=True)
            check("(c) net %s, %s, dt %s, theta 1e-30 (pre-test can never hold): 'on' = 'off' (states, counters, "
                  "ledger, passes, pieces, net calls %d; v3cnt only + n_stop_theta_pre 0) %s" % (
                      nm, opts, dt, len(b[3]), why), ok)


# ------------------------------------------------------------------------------------------------ (d) pieces
def pieces_unchanged(B):
    for nm, corr in NETS:
        spn = []
        a = march(B, dict(preset="g10p", substep_net="on", theta=1e-30), 0.9, net=StubNet(), corr=corr)
        b = march(R3, dict(preset="g10p", substep_net="on", theta=1e-30), 0.9, net=StubNet(), corr=corr, spy_net=spn)
        npc = sum(1 for pc, _t in spn if pc)
        okp, whyp = same(a, b, knobs="wo_pretest", pre_zero=True)
        ok = pieces(a[0]) == pieces(b[0]) and okp and len(b[0].piece_log) > 0 and npc > 0
        nopre = not any(e.get("phi_pre") for x in b[0].piece_log for e in x.get("v3_passes", []))
        check("(d) net %s, substep_net on, dt 0.9, pretest on: %d pieces, every piece pass identical to %s; %d piece "
              "_v3_net calls, none given a pre-test threshold; no piece pass carries phi_pre" % (
                  nm, len(b[0].piece_log), BASE, npc),
              ok and nopre and all(t is None for pc, t in spn if pc))
        spn2 = []
        c = march(R3, dict(preset="g10p", substep_net="on"), 0.9, net=StubNet(), corr=corr, spy_net=spn2)
        check("(d) net %s, substep_net on, dt 0.9, pretest on, theta 0.1: no piece pass carries phi_pre, no piece "
              "_v3_net call has a threshold (%d pieces)" % (nm, len(c[0].piece_log)),
              not any(e.get("phi_pre") for x in c[0].piece_log for e in x.get("v3_passes", [])) and
              all(t is None for pc, t in spn2 if pc))


if __name__ == "__main__":
    if not in_git():
        print("SKIP test_rhem3_phi_pretest: no git checkout with %s (the reference module is read by git show)" % BASE)
        sys.exit(0)
    B = base_module()
    no_net(B)
    net_off(B)
    net_on()
    pieces_unchanged(B)
    n_bad = sum(1 for _n, ok in OK if not ok)
    print("ALL OK (%d checks)" % len(OK) if not n_bad else "%d FAILED of %d" % (n_bad, len(OK)))
    sys.exit(1 if n_bad else 0)
