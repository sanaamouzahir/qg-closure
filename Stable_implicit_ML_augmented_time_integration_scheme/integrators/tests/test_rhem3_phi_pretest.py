"""test_rhem3_phi_pretest.py -- the plain-Phi tests before the net in the 3-D g10p scheme with an NN2 v2.1 pass net
(Sanaa 11 Nov): option v3_phi_pretest (FULL steps: floor |d_k| <= floor nu, and from pass 2 with e_ref the relative
F(q_Phi)|d_k| <= theta e_ref; the g7 rule 3 / g6 of HOI 1-D integrators/sanaa/rhem3.py:817-831, extended to the floor by
Sanaa's order) and option v3_phi_pretest_piece (PIECES: the floor only).
    python -B integrators/tests/test_rhem3_phi_pretest.py      (needs git: the reference is 4ff4bdab's rhem3.py)
Production modules only: integrators.scheme.rhem3 (this tree) and 4ff4bdab's rhem3.py (git show), marched by
integrators.scheme.march3 on the 24-point toy of experiments/S5_3d/beat_ark3_night/code/test_bn.py (numpy, CPU).  The
net's evaluation _nn2_corr is stubbed on the instance (as test_rhem3_g10p_merge.py); every loop is the production one.
(a) no net (g10p, g10, g10s; dt 0.25 / 0.9; injected rejections; every setting of both options): byte-identical to
    4ff4bdab (states, counters, ledger, e_log, v3 counters, pass sequences, piece passes, accepted states, floor knobs)
    and the same pass_hook event stream.
(b) a v2.1 net with BOTH options 'off': byte-identical to 4ff4bdab with the same net (the floor knobs differ only by the
    added record keys stop_v3.phi_pretest / phi_pretest_piece = 'off'), same net calls, same pass_hook event stream.
(c) full steps, v3_phi_pretest 'on' (pieces 'off'): a gate-open pass whose plain d_k meets the floor (phi_pre_floor) or,
    from pass 2 with e_ref, the relative test (phi_pre_theta) stops with u_k + d_k, no net call; net calls drop; before
    the first firing everything is identical to 'off'; on every net-called pass neither pre-test held.  The floor one
    is exercised with theta 1e-30 (no relative stop: every step ends on the floor).
(d) pieces, v3_phi_pretest_piece 'floor' (full 'off'): a gate-open piece pass whose plain d_k meets piece_floor nu stops
    with u_k + d_k, no net call; net calls drop; no relative pre-test in pieces; before the first firing identical to
    'off'; on every net-called piece pass the floor pre-test did not hold."""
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
            spy_net.append((bool(kw.get("piece")), kw.get("pre_thr"), kw.get("pre_floor")))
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


PRE_KNOBS = ("phi_pretest", "phi_pretest_piece")
PRE_CNT = ("n_stop_phi_pre_floor", "n_stop_phi_pre_theta")


def knobs_wo_pretest(fk):
    fk = copy.deepcopy(fk)
    if isinstance(fk.get("stop_v3"), dict):
        for k in PRE_KNOBS:
            fk["stop_v3"].pop(k, None)
    return fk


def same(a, b, knobs="exact"):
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
    if sa.v3cnt != sb.v3cnt:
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
    if subnet_of(sa) != subnet_of(sb):
        return False, "subnet counters"
    if knobs == "exact" and sa.floor_knobs != sb.floor_knobs:
        return False, "floor knobs"
    if knobs == "wo_pretest" and knobs_wo_pretest(sa.floor_knobs) != knobs_wo_pretest(sb.floor_knobs):
        return False, "floor knobs (without the pre-test keys)"
    return True, ""


def subnet_of(s):
    return dict(getattr(s, "subnet", {}) or {})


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
    check("option defaults: v3_phi_pretest 'on', v3_phi_pretest_piece 'floor'",
          R3.OPTIONS["v3_phi_pretest"] == "on" and R3.OPTIONS["v3_phi_pretest_piece"] == "floor")
    for pre in ("g10p", "g10", "g10s"):
        for rej, dt in RUNS:
            for full, piece in (("on", "floor"), ("off", "off"), ("on", "off"), ("off", "floor")):
                a = march(B, dict(preset=pre), dt, reject=rej)
                b = march(R3, dict(preset=pre, v3_phi_pretest=full, v3_phi_pretest_piece=piece), dt, reject=rej)
                ok, why = same(a, b)
                check("(a) %s, no net, pretest %s / piece %s: byte-identical to %s (reject %s, dt %s; %d steps) %s" % (
                    pre, full, piece, BASE, list(rej), dt, len(b[2].att), why), ok)
    for rej, dt in RUNS:
        sa, sb = Spy(), Spy()
        march(B, dict(preset="g10p"), dt, reject=rej, hook=sa)
        march(R3, dict(preset="g10p"), dt, reject=rej, hook=sb)
        ok, why = same_events(sa.ev, sb.ev)
        check("(a) g10p, no net, defaults: the pass_hook event stream = %s's (reject %s, dt %s; %d events) %s" % (
            BASE, list(rej), dt, len(sb.ev), why), ok and len(sb.ev) > 0)


# ------------------------------------------------------------------------------------------------ (b) net, both off
OFF = dict(v3_phi_pretest="off", v3_phi_pretest_piece="off")


def net_off(B):
    for nm, corr in NETS:
        for opts, rej, dt in ((dict(preset="g10p"), (), 0.25), (dict(preset="g10p"), (2, 5), 0.25),
                              (dict(preset="g10p", substep_net="on"), (), 0.9),
                              (dict(preset="g10p", substep_net="on", theta=1e-30), (), 0.25),
                              (dict(preset="g10p", v3_net_stop_reads="d"), (), 0.25)):
            sa, sb = Spy(), Spy()
            a = march(B, opts, dt, reject=rej, net=StubNet(), corr=corr, hook=sa)
            b = march(R3, dict(opts, **OFF), dt, reject=rej, net=StubNet(), corr=corr, hook=sb)
            ok, why = same(a, b, knobs="wo_pretest")
            ok2, why2 = same_events(sa.ev, sb.ev)
            fk = b[0].floor_knobs["stop_v3"]
            check("(b) net %s, %s, both pre-tests off: byte-identical to %s with the same net (reject %s, dt %s; %d net "
                  "calls; hook events %d) %s %s" % (nm, opts, BASE, list(rej), dt, len(b[3]), len(sb.ev), why, why2),
                  ok and ok2 and len(b[3]) > 0 and fk["phi_pretest"] == "off" and fk["phi_pretest_piece"] == "off" and
                  not any(k in b[0].v3cnt for k in PRE_CNT))


# ------------------------------------------------------------------------------------------------ helpers (c), (d)
def nu_of(e):
    return float(e["D"]) / float(e["D_over_nu"])


def full_entries(tr):
    return [(i, a, e) for i, st in enumerate(tr.attfull) for a in st for e in a["passes"]]


def piece_entries(sch):
    return [(x, e) for x in sch.piece_log for e in x.get("v3_passes", [])]


def hook_firings(ev, kind):
    """(pass event, end event) of every firing pass of solves of this kind"""
    out, cur, beg = [], None, None
    for e in ev:
        if e["ev"] == "begin":
            beg = e["kind"]
        elif e["ev"] == "pass":
            cur = e
        elif e["ev"] == "end":
            if cur is not None and cur.get("phi_pre") and beg == kind:
                out.append((cur, e))
            cur = None
    return out


def first_fire_prefix(ev_on, ev_off):
    """events before the first firing identical; at that index 'off' has a pass where the net acted"""
    i0 = next((i for i, e in enumerate(ev_on) if e["ev"] == "pass" and e.get("phi_pre")), None)
    if i0 is None:
        return None, True
    ok, _w = same_events(ev_on[:i0], ev_off[:i0])
    e_off = ev_off[i0] if len(ev_off) > i0 else {}
    return i0, ok and e_off.get("ev") == "pass" and bool(e_off.get("net_on")) and e_off.get("k") == ev_on[i0]["k"]


# ------------------------------------------------------------------------------------------------ (c) full steps
def full_steps():
    tot = {"phi_pre_floor": 0, "phi_pre_theta": 0}
    for nm, corr in NETS:
        for opts, dt in ((dict(preset="g10p"), 0.25), (dict(preset="g10p"), 0.5),
                         (dict(preset="g10p", v3_net_stop_reads="d"), 0.25),
                         (dict(preset="g10p", theta=1e-30), 0.25), (dict(preset="g10p", theta=1e-30), 0.5)):
            tag = "(c) full, net %s, %s, dt %s" % (nm, opts, dt)
            so, sp = Spy(), Spy()
            off = march(R3, dict(opts, **OFF), dt, net=StubNet(), corr=corr, hook=so)
            spn = []
            on = march(R3, dict(opts, v3_phi_pretest="on", v3_phi_pretest_piece="off"), dt, net=StubNet(), corr=corr,
                       hook=sp, spy_net=spn)
            s, tr = on[0], on[2]
            theta, floor = s.theta, float(s.o["newton_tol"])
            ents = full_entries(tr)
            fired = [(i, a, e) for i, a, e in ents if e.get("phi_pre")]
            kinds = {}
            for _i, _a, e in fired:
                kinds[e["phi_pre"]] = kinds.get(e["phi_pre"], 0) + 1
                tot[e["phi_pre"]] += 1

            def held(a, e):
                fl = e["d"] <= floor * nu_of(e)
                th = e["k"] >= 2 and a["e_ref"] is not None and R3.fac_g7(e["q_gate"]) * e["d"] <= theta * a["e_ref"]
                return fl, th
            fok = all(e["k"] >= 2 and e is a["passes"][-1] and e["test"] == e["phi_pre"] == e["stop"] and
                      e["D"] == e["d"] and not e["net_on"] and e["nd_stop"] == e["d"] and
                      ((e["phi_pre"] == "phi_pre_floor" and held(a, e)[0]) or
                       (e["phi_pre"] == "phi_pre_theta" and not held(a, e)[0] and held(a, e)[1]))
                      for _i, a, e in fired)
            cnt_ok = s.v3cnt["n_stop_phi_pre_floor"] == kinds.get("phi_pre_floor", 0) and \
                s.v3cnt["n_stop_phi_pre_theta"] == kinds.get("phi_pre_theta", 0)
            check("%s: firings %s, each at k >= 2 on the last pass, D = d, net off, the test that fired held on |d_k| "
                  "(floor first, then theta); v3cnt matches" % (tag, kinds), fok and cnt_ok)
            n_on = sum(1 for _i, _a, e in ents if e.get("net_on"))
            check("%s: net calls = net passes (%d = %d); calls on %d vs off %d" % (tag, len(on[3]), n_on, len(on[3]),
                                                                                  len(off[3])),
                  len(on[3]) == n_on == s.cnt.d["n_net_pass"] and (len(on[3]) < len(off[3]) if fired else
                                                                  len(on[3]) == len(off[3])))
            nh = all(not any(held(a, e)) for _i, a, e in ents if e.get("net_on"))
            check("%s: on every net-called pass neither pre-test held" % tag, nh)
            hf = hook_firings(sp.ev, "full")
            hok = len(hf) == len(fired) and all(
                p["c"] is None and np.array_equal(p["D"], p["d"]) and p["net_on"] is False and p["act"] == "stop" and
                p["test"] == p["phi_pre"] and en["ok"] and en["reason"] == p["phi_pre"] and
                np.array_equal(en["u"], p["u"] + p["d"]) for p, en in hf)
            check("%s: pass_hook firings (%d): c None, D = d, net_on False, phi_pre = the kind, stop; ends at u_k + d_k"
                  % (tag, len(hf)), hok)
            i0, pok = first_fire_prefix(sp.ev, so.ev)
            check("%s: before the first firing (event %s) identical to both-off; there 'off' called the net" % (tag, i0),
                  pok)
            check("%s: _v3_net gets no relative threshold in pieces and no floor in pieces (piece option off)" % tag,
                  all(t is None and f is None for pc, t, f in spn if pc))
    check("(c) full steps: both kinds fired across the scenarios %s" % tot, tot["phi_pre_floor"] > 0 and
          tot["phi_pre_theta"] > 0)


# ------------------------------------------------------------------------------------------------ (d) pieces
def pieces_floor():
    tot = 0
    for nm, corr in NETS:
        for opts, dt in ((dict(preset="g10p", substep_net="on"), 0.9),
                         (dict(preset="g10p", substep_net="on", v3_net_stop_reads="d"), 0.9)):
            tag = "(d) pieces, net %s, %s, dt %s" % (nm, opts, dt)
            so, sp = Spy(), Spy()
            off = march(R3, dict(opts, **OFF), dt, net=StubNet(), corr=corr, hook=so)
            spn = []
            on = march(R3, dict(opts, v3_phi_pretest="off", v3_phi_pretest_piece="floor"), dt, net=StubNet(),
                       corr=corr, hook=sp, spy_net=spn)
            s = on[0]
            pfl = float(s.floor_knobs["piece_floor"])
            pe = piece_entries(s)
            fired = [(x, e) for x, e in pe if e.get("phi_pre")]
            tot += len(fired)
            fok = all(e["phi_pre"] == "phi_pre_floor" == e["test"] == x.get("stop_kind") and e is x["v3_passes"][-1]
                      and e["D"] == e["d"] and not e["net_on"] and e["d"] <= pfl * nu_of(e) and e["k"] >= 2
                      for x, e in fired)
            check("%s: %d piece firings, all 'phi_pre_floor', last pass of the piece, D = d, net off, |d_k| <= "
                  "piece_floor nu; v3cnt n_stop_phi_pre_floor = %d; no theta key" % (
                      tag, len(fired), s.v3cnt.get("n_stop_phi_pre_floor", -1)),
                  fok and s.v3cnt.get("n_stop_phi_pre_floor") == len(fired) and "n_stop_phi_pre_theta" not in s.v3cnt)
            n_net = sum(1 for _x, e in pe if e.get("net_on")) + sum(
                1 for _i, _a, e in full_entries(on[2]) if e.get("net_on"))
            check("%s: net calls = net passes (%d = %d); calls on %d vs off %d" % (tag, len(on[3]), n_net, len(on[3]),
                                                                                  len(off[3])),
                  len(on[3]) == n_net and (len(on[3]) < len(off[3]) if fired else len(on[3]) == len(off[3])))
            check("%s: on every net-called piece pass |d_k| > piece_floor nu" % tag,
                  all(e["d"] > pfl * nu_of(e) for _x, e in pe if e.get("net_on")))
            check("%s: no full-step firing (full option off)" % tag,
                  not any(e.get("phi_pre") for _i, _a, e in full_entries(on[2])))
            hf = hook_firings(sp.ev, "piece")
            hok = len(hf) == len(fired) and all(
                p["c"] is None and np.array_equal(p["D"], p["d"]) and p["net_on"] is False and p["act"] == "stop" and
                p["phi_pre"] == "phi_pre_floor" and en["ok"] and np.array_equal(en["u"], p["u"] + p["d"])
                for p, en in hf)
            check("%s: pass_hook piece firings (%d): c None, D = d, net_on False, stop; ends at u_k + d_k" % (
                tag, len(hf)), hok)
            i0, pok = first_fire_prefix(sp.ev, so.ev)
            check("%s: before the first firing (event %s) identical to both-off; there 'off' called the net" % (tag, i0),
                  pok)
            check("%s: pieces get a floor threshold only, never a relative one" % tag,
                  all(t is None and f is not None for pc, t, f in spn if pc) and any(pc for pc, _t, _f in spn))
    check("(d) pieces: the floor pre-test fired across the scenarios (%d)" % tot, tot > 0)


if __name__ == "__main__":
    if not in_git():
        print("SKIP test_rhem3_phi_pretest: no git checkout with %s (the reference module is read by git show)" % BASE)
        sys.exit(0)
    B = base_module()
    no_net(B)
    net_off(B)
    full_steps()
    pieces_floor()
    n_bad = sum(1 for _n, ok in OK if not ok)
    print("ALL OK (%d checks)" % len(OK) if not n_bad else "%d FAILED of %d" % (n_bad, len(OK)))
    sys.exit(1 if n_bad else 0)
