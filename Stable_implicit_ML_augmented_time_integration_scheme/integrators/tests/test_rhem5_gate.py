"""test_rhem5_gate.py -- integrators.scheme.rhem5 (in-loop round 1, SPEC inloop1 sections 2, 3, 10): the per-member q_phi
gate il_gate.  rhem3.py / rhem4.py untouched.
    python -B integrators/tests/test_rhem5_gate.py
Production modules, marched by march3 on the 24-point toy of test_bn.py (the harness of test_rhem3_phi_pretest.py).
(0) rhem3.py sha256 929b91d5; option defaults.
(1) il_gate 'off' (default, and explicit): RHEM5 == rhem3.RHEM3 bit for bit (states, counters, ledger, pass sequences,
    pieces) and the same pass_hook stream; no net, and three stub nets.
(2) il_gate 'on' with both limits 1e30: RHEM5 == RHEM3 bit for bit (event stream equal without the record-only keys).
(3) il_gate 'on' (defaults 2.5 / 1.1, and tight limits 0.8 / 0.5 that make the upper limit fire on the toy):
    - every net call: pass >= 2, no pre-test, pass_gate < q_phi <= the member's limit (full / piece by the event kind);
    - every pass with a clean secant, the lower gate open, no pre-test, q_phi above the member's limit: no net call and
      g1_gate_hi True; every g1_gate_hi pass has q_phi > its limit;
    - the gate reads the RECORDED q_phi: the event's q_gate equals an independent recomputation from the event arrays,
      |d_k + c_(k-1)| / |D_(k-1)| (previous pass of the same solve had a net call) or |d_k| / |D_(k-1)| = |d_k| / |d_(k-1)|;
    - il_member = the event kind; the stub's call count = net_on events = ilcnt calls; both members' upper limits fired
      somewhere over the runs."""
import hashlib
import math
import os
import sys
import types

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import test_rhem3_phi_pretest as TP  # noqa: E402
import numpy as np  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import rhem5 as R5  # noqa: E402

SHA_RHEM3 = "929b91d57d75c7687cc45cbd11f36300fd7c8b6a25b847ea79520b4112afb048"
check = TP.check
M5 = types.SimpleNamespace(RHEM3=R5.RHEM5, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)
IL_KEYS = ("il_member", "il_gate_max", "g1_gate_hi")
NET_CASES = ((dict(preset="g10p", substep_net="on"), (), 0.9), (dict(preset="g10p", substep_net="on"), (0, 3, 6), 0.9),
             (dict(preset="g10p"), (2, 5), 0.25), (dict(preset="g10p", substep_net="on"), (), 0.25),
             (dict(preset="g10p", substep_net="on"), (1,), 0.5))
NETS = TP.NETS + (("+0.8 d", lambda d: 0.8 * d), ("-0.9 d", lambda d: -0.9 * d))


def strip(ev, keys=IL_KEYS):
    return [{k: v for k, v in e.items() if k not in keys} for e in ev]


def zero():
    with open(os.path.join(SI, "integrators", "scheme", "rhem3.py"), "rb") as f:
        check("(0) rhem3.py sha256 = 929b91d5...", hashlib.sha256(f.read()).hexdigest() == SHA_RHEM3)
    check("(0) option defaults", R5.IL_OPTIONS == {"il_gate": "off", "il_gate_full_max": 2.5, "il_gate_piece_max": 1.1,
                                                 "il_inputs_fn": None})


def identity(tag, extra, keys=()):
    for pre in ("g10p", "g10"):
        for rej, dt in TP.RUNS:
            a = TP.march(R3, dict(preset=pre), dt, reject=rej)
            b = TP.march(M5, dict(preset=pre, **extra), dt, reject=rej)
            ok, why = TP.same(a, b)
            check("(%s) %s no net: RHEM5 == RHEM3 (reject %s, dt %s) %s" % (tag, pre, list(rej), dt, why), ok)
    for nm, corr in NETS[1:]:
        for opts, rej, dt in NET_CASES:
            sa, sb = TP.Spy(), TP.Spy()
            a = TP.march(R3, opts, dt, reject=rej, net=TP.StubNet(), corr=corr, hook=sa)
            b = TP.march(M5, dict(opts, **extra), dt, reject=rej, net=TP.StubNet(), corr=corr, hook=sb)
            ok, why = TP.same(a, b)
            ok2, why2 = TP.same_events(sa.ev, strip(sb.ev, keys) if keys else sb.ev)
            check("(%s) net %s %s (reject %s, dt %s): RHEM5 == RHEM3, same hook stream (%d events) %s %s" % (
                tag, nm, opts, list(rej), dt, len(sb.ev), why, why2), ok and ok2 and len(sb.ev) > 0)


def qphi_hand(prev, e, norm):
    """the recorded-rate definition (SPEC s2), from the event arrays only"""
    if prev is None:
        return None
    if prev.get("c") is not None:                        # the previous pass called the net: D_(k-1) = d_(k-1) + c_(k-1)
        return float(norm(e["d"] + prev["c"])) / max(float(norm(prev["D"])), 1e-300)
    return float(norm(e["d"])) / float(norm(prev["D"])) if float(norm(prev["D"])) > 0 else 1.0


def acting(fmax, pmax, fired):
    nbad, ncalls = 0, 0
    for nm, corr in NETS[1:]:
        for opts, rej, dt in NET_CASES:
            sb = TP.Spy()
            b = TP.march(M5, dict(opts, il_gate="on", il_gate_full_max=fmax, il_gate_piece_max=pmax), dt, reject=rej,
                         net=TP.StubNet(), corr=corr, hook=sb)
            sch = b[0]
            norm = sch.p.norm
            gate = float(sch.o["pass_gate"])
            bad, prev, n_on, q_err = [], None, 0, 0.0
            for i, e in enumerate(sb.ev):
                if e.get("ev") == "begin":
                    prev = None
                    continue
                if e.get("ev") != "pass" or "net_on" not in e:
                    continue
                lim = fmax if e["kind"] == "full" else pmax
                qg, k, pre = e.get("q_gate"), int(e["k"]), e.get("phi_pre")
                if e.get("il_member") != e["kind"] or e.get("il_gate_max") != lim:
                    bad.append(("member/limit", i, e.get("il_member"), e["kind"]))
                qh = qphi_hand(prev, e, norm) if k >= 1 else None
                if qg is not None and qh is not None:
                    q_err = max(q_err, abs(qg - qh) / max(abs(qh), 1e-300))
                    if abs(qg - qh) > 1e-12 * max(abs(qh), 1e-300):
                        bad.append(("q_gate != recomputed q_phi", i, qg, qh))
                if e["net_on"]:
                    n_on += 1
                    if not (k >= 2 and pre is None and qg is not None and gate < qg <= lim):
                        bad.append(("net call outside the member range", i, e["kind"], k, qg, pre))
                if e.get("g1_gate_hi"):
                    fired[e["kind"]] += 1
                    if e["net_on"] or not (qg is not None and qg > lim):
                        bad.append(("hi flag", i, qg, e["net_on"]))
                clean = k >= 2 and not e.get("cross_l")
                if (clean and pre is None and qg is not None and math.isfinite(qg) and min(1.0, qg) > gate and qg > lim
                        and not e.get("g1_gate_hi")):
                    bad.append(("above limit, not flagged", i, qg))
                prev = e
            ncalls += n_on
            nbad += len(bad)
            calls_ok = len(b[3]) == n_on == sch.ilcnt["n_calls_full"] + sch.ilcnt["n_calls_piece"]
            check("(3) limits %s/%s net %s %s (reject %s, dt %s): %d net calls, hi full %d piece %d; calls in range, "
                  "flags, recorded q_phi (max rel diff %.1e) %s" % (
                      fmax, pmax, nm, opts, list(rej), dt, n_on, sch.ilcnt["n_hi_full"], sch.ilcnt["n_hi_piece"], q_err,
                      bad[:2]), not bad and calls_ok)
    return nbad, ncalls


def main():
    zero()
    identity("1 default", {})
    identity("1 off", dict(il_gate="off", il_gate_full_max=0.3, il_gate_piece_max=0.3))
    identity("2 on 1e30", dict(il_gate="on", il_gate_full_max=1e30, il_gate_piece_max=1e30), keys=IL_KEYS)
    fired = {"full": 0, "piece": 0}
    acting(2.5, 1.1, fired)
    acting(0.8, 0.5, fired)
    check("(3) the upper limit fired for both members (full %d, piece %d)" % (fired["full"], fired["piece"]),
          fired["full"] > 0 and fired["piece"] > 0)
    try:
        R5.RHEM5(TP.TB.ToyProb(), il_gate="on", g1_gate_max=1.0, **dict(R3.RULES_G7, preset="g10p"))
        check("(4) il_gate with g1_gate_max refused", False)
    except AssertionError:
        check("(4) il_gate with g1_gate_max refused", True)
    nf = sum(1 for _n, ok in TP.OK if not ok)
    print("test_rhem5_gate: %d/%d %s" % (len(TP.OK) - nf, len(TP.OK), "OK" if nf == 0 else "FAILED"))
    return 0 if nf == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
