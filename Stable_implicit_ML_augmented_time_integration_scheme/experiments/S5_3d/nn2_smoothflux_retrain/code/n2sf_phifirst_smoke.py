"""n2sf_phifirst_smoke.py -- CPU smoke of rhem3 preset g10s: Phi-first with a REAL net at the FIRST full-step attempt AFTER a
fallback (spec v2.3: e_ref_src 'piece' / 'full_step', the most recent accepted estimate, pass 0 at q = 1).  The TGV16 toy of the dry run has no fallback, so this path is
not reached there.  Test only: nothing here is on a number path of the job; rhem3 is not edited.

Scheme: nnj.scheme with the options hfa's wiring gives the arm g10s_net (preset g10s, fallback_schedule halves, substep_net on,
warm_start off before the preset), pass_net = a real net by its normal loader (c3d.load_net, sha checked; default netA 66884ca4).
Smooth flux not installed (not needed for this logic).  Steps at dt = 2 h_RK3:
  A   accepted full steps until the scheme holds an accepted estimate (_eref_acc)
  P   probe: the net is proven live (m = 0.5 opens the gate at pass 0; e_prev x 1e-6 so Phi-first cannot fire there)
  F   the fallback: every full-step attempt of this step is rejected by the scheme's own _Reject (smoke-local wrapper of
      _passes_g7, raised before the attempt starts), so the step goes to the halves pieces
  T   the target: the first full-step attempt after the fallback (e_prev None)
Smoke-local STATE settings (attributes of the live scheme; no preset option is changed):
  _skip['qhat']  set to 0.25 x SKIP_QHAT before T only if the rule would skip T (the rule's own n_retry_rate condition)
  _q_meas = 0.5  before P and T: pass 0's gate secant is m, and the gate needs q > 0.2
  _eref_acc      before T.  Two cases: 'fire' = (1e6, dt_acc): 49 |d| <= 0.1 e_ref holds at pass 0;
                 'nofire' = the real estimate x 1e-3: the test fails and the net acts at pass 0
Asserted from the scheme's own records (_last_st['attempts'], cnt.d, the returned state); prints check -> key -> value -> yes/no,
then PHIFIRST OK or PHIFIRST FAIL (exit 0 / 1; 2 refused).
    python -B n2sf_phifirst_smoke.py [--net DIR --sha FULLSHA] [--steps-a 4]
    python -B n2sf_phifirst_smoke.py --selftest          (laptop: the logic on a stub scheme, numpy only, no sim)"""
import argparse
import math
import os
import sys
import types

CODE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
while SI in sys.path:                                  # the stamped tree FIRST, as every entry point of the job
    sys.path.remove(SI)
sys.path.insert(0, SI)

import numpy as np  # noqa: E402

NET_A = "/orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1_noslab"
NET_A_SHA = "66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab"
SRC = "piece"                                          # spec v2.3: the most recent accepted estimate of any kind
SRCS = ("piece", "full_step")
E_FIRE, NOFIRE_SCALE, M_OPEN, PROBE_SCALE, QHAT_SCALE = 1e6, 1e-3, 0.5, 1e-6, 0.25


def finite_state(u):
    return bool(np.all(np.isfinite(np.asarray(u))))


def drive(sch, u0, t0, dt, mode, R, steps_a=4):
    """the sequence on one scheme: (facts dict, exception text or None); an exception anywhere is a FAIL row, not a crash"""
    f = dict(mode=mode, net_probe=0, forced_rejects=0, skip_nudged=False)
    try:
        return _sequence(f, sch, u0, t0, dt, mode, R, steps_a)
    except Exception as ex:                             # noqa: BLE001
        return f, "%s: %s" % (type(ex).__name__, str(ex)[:300])


def _sequence(f, sch, u0, t0, dt, mode, R, steps_a):
    """A, P, F, T (module docstring)"""
    armed = {"on": False, "n": 0}
    pg0 = sch._passes_g7

    def pg(*a, **k):
        if armed["on"]:
            armed["n"] += 1
            raise R._Reject("smoke_forced", 0, None)
        return pg0(*a, **k)
    sch._passes_g7 = pg
    d = sch.cnt.d
    S, _r = sch.start_ramp1d(u0, t0, dt)
    for _ in range(steps_a):
        S, _r = sch.step(S, dt)
        if sch._eref_acc is not None:
            break
    f["eref_acc_real"] = None if sch._eref_acc is None else float(sch._eref_acc[0])
    if sch._eref_acc is None:
        return f, "no full step was accepted in %d steps: the carried estimate does not exist" % steps_a
    n0 = int(d.get("n_NN", 0))                          # P
    sch._q_meas = M_OPEN
    if S.get("e_prev") is not None:
        S = dict(S, e_prev=float(S["e_prev"]) * PROBE_SCALE)
    if getattr(sch, "_e_last", None) is not None:      # spec v2.3: the attempt reads _e_last; scaled so Phi-first cannot fire on the probe
        sch._e_last = (sch._e_last[0] * PROBE_SCALE, sch._e_last[1], sch._e_last[2])
    S, _r = sch.step(S, dt)
    f["net_probe"] = int(d.get("n_NN", 0)) - n0
    armed["on"] = True                                  # F
    S, rec_f = sch.step(S, dt)
    armed["on"] = False
    f.update(forced_rejects=armed["n"], fallback_kind=rec_f.get("kind"), fallback=bool(rec_f.get("substep_fallback")),
             e_prev_after_fallback=S.get("e_prev"))
    qh = sch._skip.get("qhat")
    if sch.o.get("skip_after_fallback") == "on" and (qh is None or qh >= R.SKIP_QHAT):
        sch._skip["qhat"] = QHAT_SCALE * R.SKIP_QHAT
        f["skip_nudged"] = True
    f["qhat_seen"] = qh
    ea = sch._eref_acc                                  # T
    sch._q_meas = M_OPEN
    sch._eref_acc = (E_FIRE, ea[1]) if mode == "fire" else (ea[0] * NOFIRE_SCALE, ea[1])
    el = getattr(sch, "_e_last", None) or (ea[0], ea[1], "full_step")        # spec v2.3: the attempt reads _e_last, (h / h_last)^5
    f["e_last_kind"] = el[2]
    sch._e_last = (E_FIRE if mode == "fire" else el[0] * NOFIRE_SCALE, float(dt), el[2])       # h_last = dt: the value used as set
    f["eref_set"] = float(sch._eref_acc[0])
    nn0, pf0 = int(d.get("n_NN", 0)), int(d.get("n_phi_first", 0))
    try:
        S2, rec = sch.step(S, dt)
    except Exception as ex:                             # noqa: BLE001  the review's crash line: a verdict, not a crash
        return f, "%s: %s" % (type(ex).__name__, str(ex)[:300])
    atts = (getattr(sch, "_last_st", None) or {}).get("attempts") or []
    f.update(n_NN_target=int(d.get("n_NN", 0)) - nn0, n_phi_first_target=int(d.get("n_phi_first", 0)) - pf0,
             n_NN_total=int(d.get("n_NN", 0)), kind=rec.get("kind"), attempts=atts, finite_u=finite_state(S2["u"]),
             e_prev_out=S2.get("e_prev"), S_in_e_prev=S.get("e_prev"))
    return f, None


def verdict(f, err):
    """[(check, key, value, ok)] of one case from the scheme's records"""
    C = [("no exception in the sequence", "exception", err, err is None)]
    C.append(("an accepted estimate existed before the fallback", "_eref_acc", f.get("eref_acc_real"), f.get("eref_acc_real") is not None))
    if err is not None:
        return C
    fire = f["mode"] == "fire"
    C.append(("the net is live (probe pass)", "cnt n_NN, probe step", f["net_probe"], f["net_probe"] > 0))
    C.append(("the fallback happened", "step kind, substep_fallback; forced rejects", (f.get("fallback_kind"), f.get("fallback"), f["forced_rejects"]),
              bool(f.get("fallback"))))
    C.append(("e_prev None after the fallback", "state e_prev", f.get("S_in_e_prev"), f.get("S_in_e_prev") is None))
    atts = f.get("attempts") or []
    C.append(("the next step made a full attempt", "_last_st attempts; skip nudged", (len(atts), f["skip_nudged"], f.get("qhat_seen")), len(atts) >= 1))
    if not atts:
        return C
    a = atts[0]
    ps = a.get("passes") or []
    p0 = ps[0] if ps else {}
    er = a.get("e_ref")
    C.append(("attempt e_ref_src is an accepted estimate (piece | full_step)", "attempts[0].e_ref_src", a.get("e_ref_src"), a.get("e_ref_src") in SRCS))
    C.append(("e_ref used finite", "attempts[0].e_ref", er, er is not None and math.isfinite(float(er)) and float(er) > 0))
    C.append(("threshold finite (no NaN from e_prev None)", "attempts[0].thr; e_prev", (a.get("thr"), a.get("e_prev")),
              a.get("thr") is not None and math.isfinite(float(a["thr"])) and a.get("e_prev") is None))
    C.append(("net gated on at pass 0", "passes[0].net_on", p0.get("net_on"), p0.get("net_on") is True))
    if fire:
        C.append(("stop == phi_first at pass 0", "passes[0].stop", p0.get("stop"), p0.get("stop") == "phi_first"))
        C.append(("Phi-first counted", "cnt n_phi_first, target step", f["n_phi_first_target"], f["n_phi_first_target"] > 0))
        C.append(("no net call on the target step", "cnt n_NN, target step", f["n_NN_target"], f["n_NN_target"] == 0))
        C.append(("net calls elsewhere", "cnt n_NN total", f["n_NN_total"], f["n_NN_total"] > 0))
    else:
        C.append(("Phi-first did not fire", "passes[0].stop; cnt n_phi_first", (p0.get("stop"), f["n_phi_first_target"]),
                  p0.get("stop") != "phi_first" and f["n_phi_first_target"] == 0))
        C.append(("the net acted on the target step", "cnt n_NN, target step", f["n_NN_target"], f["n_NN_target"] > 0))
    C.append(("finite state after the target step", "S2 u", f["finite_u"], f["finite_u"] is True))
    ep = f.get("e_prev_out")
    C.append(("e_prev after the step not NaN", "S2 e_prev", ep, ep is None or math.isfinite(float(ep))))
    return C


def table(mode, C):
    print("== case %s" % mode)
    print("%-48s | %-44s | %-3s | value" % ("check", "key", "ok"))
    for c, k, v, ok in C:
        print("%-48s | %-44s | %-3s | %s" % (c, k, "yes" if ok else "no", str(v)[:90]))
    return all(x[3] for x in C)


# ------------------------------------------------------------------------------------------------ the real run
def real(a):
    import atexit
    os.environ.setdefault("LTJ_JOB", "2")
    sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(CODE)), "lean_two_jobs", "code"))
    import ltj as L                                     # its import chain: nnj etc. on the path, no jax yet
    atexit.register(L._tree_check_at_exit)
    import nnj as NJ
    from integrators.scheme import rhem3 as R
    H = L.H
    net, ninfo = H.C.load_net(a.net, a.sha)
    print("net %s sha %s" % (ninfo.get("dir"), ninfo.get("sha256")), flush=True)
    case = NJ.S5R.Case("TGV16", refs=False)
    dt = 2.0 * float(case.h)
    opts = dict(warm_start="off", fallback_schedule="halves", substep_net="on", preset="g10s")
    print("options given (as hfa's wiring for g10s_net): %s; dt = 2 h_RK3 = %r" % (opts, dt), flush=True)
    ok = True
    for mode in ("fire", "nofire"):
        sch = NJ.scheme(case, pass_net=net, opts=dict(opts))
        print("scheme: stop_unified %s, skip_after_fallback %s, pass_gate %s" % (sch.o.get("stop_unified"), sch.o.get("skip_after_fallback"),
                                                                                 sch.o.get("pass_gate")), flush=True)
        f, err = drive(sch, case.u0, case.t0, dt, mode, R, a.steps_a)
        ok = table(mode, verdict(f, err)) and ok
    n, bad = L.tree_check()
    print("tree check: %d integrators/ml3d modules, outside the stamped tree %s" % (n, bad[:3]))
    ok = ok and n > 0 and not bad
    print("PHIFIRST %s" % ("OK" if ok else "FAIL"), flush=True)
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ laptop: stub scheme
class _Rej(Exception):
    def __init__(self, kind, k=None, rate=None):
        Exception.__init__(self, kind)


class Stub:
    """the interface drive() uses, with the g10s decisions of _passes_g7 pass 0 in miniature; d0 = |d| at pass 0"""

    def __init__(self, d0, bad_src=False, crash=False):
        self.cnt = types.SimpleNamespace(d={"n_NN": 0, "n_phi_first": 0})
        self.o = {"skip_after_fallback": "on"}
        self._skip, self._eref_acc, self._q_meas, self.d0 = {"qhat": 0.9}, None, None, d0
        self._last_st, self.bad_src, self.crash = None, bad_src, crash

    def start_ramp1d(self, u0, t0, dt):
        return dict(u=u0, e_prev=None, t=t0), []

    def _passes_g7(self, S):
        eprev = S.get("e_prev")
        if eprev is None and self.crash:
            raise TypeError("float() argument must be a real number, not NoneType")
        er = eprev if eprev is not None else (self._eref_acc[0] if self._eref_acc else None)
        src = "prev" if eprev is not None else (SRC if self._eref_acc else "none")
        if self.bad_src:
            src = "none"
        net_on = (self._q_meas or 1e-3) > 0.2
        p0 = dict(k=0, net_on=bool(net_on))
        at = dict(attempt="main", e_prev=eprev, e_ref=er, e_ref_src=src, thr=None if er is None else 0.1 * er, passes=[p0])
        self._last_st = dict(attempts=[at])
        if net_on and er is not None and 49.0 * self.d0 <= 0.1 * er:
            p0["stop"] = "phi_first"
            self.cnt.d["n_phi_first"] += 1
            return
        if net_on:
            self.cnt.d["n_NN"] += 1

    def step(self, S, dt, tight=False):
        try:
            self._passes_g7(S)
        except _Rej:
            self._last_st = dict(attempts=[])
            return dict(S, e_prev=None), dict(kind="three_step_substep_fallback", substep_fallback=True)
        self._eref_acc = self._eref_acc or (1e-6, dt)
        return dict(S, e_prev=1e-6), dict(kind="three_step", substep_fallback=False)


def selftest():
    R = types.SimpleNamespace(_Reject=_Rej, SKIP_QHAT=0.5)
    u = np.ones((5, 4, 4, 4))
    res = []

    def case(d0, mode, **kw):
        f, e = drive(Stub(d0, **kw), u, 0.0, 1.0, mode, R)
        return verdict(f, e)
    C = case(1e-2, "fire")
    res.append(("fire: every check yes", all(x[3] for x in C)))
    C = case(1e-2, "nofire")
    res.append(("nofire: every check yes", all(x[3] for x in C)))
    C = case(1e-2, "fire", bad_src=True)
    res.append(("a wrong e_ref_src is caught", not all(x[3] for x in C) and any(not x[3] and "e_ref_src" in x[0] for x in C)))
    C = case(1e4, "fire")                               # 49 |d| > 0.1 x 1e6: the test cannot fire
    res.append(("a Phi-first that did not fire is caught", any(not x[3] and "phi_first" in x[0] for x in C)))
    f, e = drive(Stub(1e-2), u, 0.0, 1.0, "fire", R)
    res.append(("the fallback is forced and qhat nudged", f["forced_rejects"] == 1 and f["skip_nudged"] is True))
    # the crash of the review's line class: an exception at the target becomes a verdict, not a crash of the script
    st = Stub(1e-2)
    pg = st._passes_g7
    st._passes_g7 = lambda S: (pg(S) if (S.get("e_prev") is not None or st._eref_acc is None) else
                               (_ for _ in ()).throw(TypeError("float(None)")))
    f, e = drive(st, u, 0.0, 1.0, "nofire", R)
    res.append(("an exception on the target step is a FAIL row", e is not None and "TypeError" in e and
                not all(x[3] for x in verdict(f, e))))
    for k, v in res:
        print("%s %s" % ("OK  " if v else "FAIL", k))
    ok = all(v for _k, v in res)
    print("ALL OK (%d checks)" % len(res) if ok else "SELFTEST FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--net", default=NET_A)
    ap.add_argument("--sha", default=NET_A_SHA)
    ap.add_argument("--steps-a", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    a_ = ap.parse_args()
    sys.exit(selftest() if a_.selftest else real(a_))
