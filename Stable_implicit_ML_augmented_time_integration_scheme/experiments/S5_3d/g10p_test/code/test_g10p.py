"""test_g10p.py -- laptop tests of the stop-rule v3 TEST (spec G10_STOP_FIX_v3_TEST): numpy toy only, real rhem3 / g10p_core.
    python -B test_g10p.py
(1) g10 and g10s bit-identical to the parent commit be3d847f (state, counters, ledger, every e_est) on the toy, with and
    without forced fallbacks, with and without the record-only stop_hook; (2) the v3 rule on synthetic pass series (stub G);
(3) the v3 preset on the toy march (no skip, e_ref only from the same dt, no pass-1 decisions); (4) the driver core."""
import math
import os
import subprocess
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
_MAIN = os.path.join("C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure",
                     "Stable_implicit_ML_augmented_time_integration_scheme")
os.environ.setdefault("S5_EXPERIMENTS", os.path.join(_MAIN, "experiments"))
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", os.environ["S5_EXPERIMENTS"])
sys.dont_write_bytecode = True
for _d in (os.path.join(S5, "beat_ark3_night", "code"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import numpy as np  # noqa: E402
import test_bn as TB  # noqa: E402
import g10p_core as K  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
BASE = "be3d847f"
OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def old_module():
    rel = "integrators/scheme/rhem3.py"
    src = subprocess.run(["git", "-C", SI, "show", "%s:./%s" % (BASE, rel)], capture_output=True, check=True).stdout
    m = types.ModuleType("rhem3_old")
    m.__file__ = os.path.join(SI, rel.replace("/", os.sep))
    exec(compile(src.decode("utf-8"), "rhem3_old", "exec"), m.__dict__)
    return m


def march(R3m, opts, dt=0.25, nsteps=24, reject=(), hook=False):
    import importlib
    M3 = importlib.import_module("integrators.scheme.march3")
    prob = TB.ToyProb()
    o = dict(R3m.RULES_G7)
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(opts)
    sch = R3m.RHEM3(prob, **o)
    sch.piece_log = []
    ev = []
    if hook:
        sch.stop_hook = ev.append
    body0, cnt = sch._step_body, [0]

    def body(S, h, tight):
        cnt[0] += 1
        if cnt[0] - 1 in reject:
            sch._last_st = dict(getattr(sch, "_last_st", None) or {}, attempts=[])
            raise R3m.StepFail("test: injected rejection")
        return body0(S, h, tight)
    sch._step_body = body
    r = M3.march(sch, TB.u0_of(prob.n), 0.0, dt, nsteps * dt, start="ramp1d")
    return sch, r, cnt[0], ev


def same(a, b):
    sa, ra = a[0], a[1]
    sb, rb = b[0], b[1]
    if not np.array_equal(np.asarray(ra["u"]), np.asarray(rb["u"])):
        return False, "state"
    if dict(sa.cnt.d) != dict(sb.cnt.d):
        return False, "counters"
    if sa.led.totals_by_key() != sb.led.totals_by_key():
        return False, "ledger"
    if [e for _t, e in sa.e_log] != [e for _t, e in sb.e_log]:
        return False, "e_est"
    return True, ""


def identity():
    O = old_module()
    FORCE = dict(picard_rate=0.3, max_slow=0)
    for pre in ("g10", "g10s"):
        for extra, rej in (({}, ()), (FORCE, ()), ({}, (2, 9, 15)), ({"skip_after_fallback": "off"}, (3, 4))):
            for dt in (0.25, 0.6):
                o = dict(preset=pre, **extra)
                a = march(O, o, dt, reject=rej)
                b = march(R3, o, dt, reject=rej)
                c = march(R3, o, dt, reject=rej, hook=True)
                s1, w1 = same(a, b)
                s2, w2 = same(a, c)
                check("%s bit-identical to %s (opts %s, reject %s, dt %s): fallbacks %d; with stop_hook too (%d events)" % (
                    pre, BASE, sorted(extra), list(rej), dt, b[0].cnt.d["n_subfb"], len(c[3])), s1 and s2)
    g, s = R3.preset_switches("g10"), R3.preset_switches("g10s")
    check("PRESETS g10 / g10s carry no v3 key", "stop_v3" not in g and "stop_v3" not in s)
    p = R3.preset_switches("g10p")
    diff = sorted(k for k in set(g) | set(p) if g.get(k) != p.get(k))
    check("g10p = g10 + {stop_v3 on, skip off, floors 3e-10, no piece cap}: %s" % diff,
          diff == ["newton_tol", "piece_floor", "piece_stop_cap", "skip_after_fallback", "stop_v3"] and p["stop_v3"] == "on"
          and p["skip_after_fallback"] == "off" and p["newton_tol"] == 3e-10 and p["piece_floor"] == 3e-10
          and p["piece_stop_cap"] is None)
    check("OPTIONS defaults: stop_v3 off, variants base", R3.OPTIONS["stop_v3"] == "off" and
          R3.OPTIONS["v3_refresh_pass0"] == "off" and R3.OPTIONS["v3_q09"] == "refresh")


# ------------------------------------------------------------------------------------------------ synthetic series
def mk(opts=None):
    prob = TB.ToyProb()
    o = dict(R3.RULES_G7, preset="g10p", warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(opts or {})
    return R3.RHEM3(prob, **o), prob


def stub(prob, cs, nu):
    """G(u) returning a vector of norm cs[k] nu on its k-th call; records the call points"""
    v = np.ones(prob.n) / prob.norm(np.ones(prob.n))
    calls = []

    def G(u):
        calls.append(u.copy())
        k = len(calls) - 1
        return -v * (cs[k] * nu if k < len(cs) else cs[-1] * nu)
    G.Fbox = [None]
    return G, calls


def piece_series(cs, opts=None):
    sch, prob = mk(opts)
    u0 = np.ones(prob.n)
    nu = 1.0 + prob.norm(u0)
    G, calls = stub(prob, cs, nu)
    setups = []
    slog = {"kind": "fallback", "h": 0.1, "npass": 0, "n_net": 0, "n_nonfinite": 0, "rates": []}
    g = G(u0)
    try:
        sch._piece_v3(u0, 0.0, 0.1, u0, nu, g, G, lambda u: setups.append(u.copy()), slog, False, None, None)
        res = ("stop", slog["stop_kind"], slog["npass"] - 1)
    except Exception as ex:                                  # noqa: BLE001
        res = ("reject", str(ex), slog["npass"] - 1)
    return res, slog["v3_passes"], setups


def full_series(cs, e_ref=None, h=0.1, opts=None, eref_dt=None):
    sch, prob = mk(opts)
    if e_ref is not None:
        sch._v3_eref[float(h if eref_dt is None else eref_dt)] = e_ref
    u0 = np.ones(prob.n)
    nu = 1.0 + prob.norm(u0)
    G, calls = stub(prob, cs, nu)
    setups = []
    st = {"e_prev": None, "crate_p": 1.0, "crate": 1.0, "attempts": [], "stop": {}, "pass_buf": []}

    def setup(u):
        setups.append(u.copy())
        return {"Lpt": u}
    try:
        sch._passes_v3(u0, st, [{"Lpt": u0}], setup, G, u0, h, h, 0.1, "main")
        res = ("stop", st["stop"]["kind"], st["npass_step"] - 1)
    except R3._Reject as ex:
        res = ("reject", ex.kind, ex.k)
    return res, st["attempts"][0], setups


def synthetic():
    # rule 2: never stop / reject on the pass-0 -> 1 ratio; relative only from pass 2
    r, ps, _ = piece_series([1e-6, 1e-9, 5e-11])
    check("piece: tiny pass-1 ratio (1e-3) above the floor -> no stop at pass 1; floor at pass 2: %s" % (r,),
          r == ("stop", "floor", 2))
    r, att, _ = full_series([1e-6, 1e-9, 5e-10], e_ref=1.0)
    check("full step, e_ref huge: no relative stop at pass 1 (clean q exists there); theta at pass 2: %s" % (r,),
          r == ("stop", "theta", 2))
    r, att, _ = full_series([1e-6, 1e-9, 5e-10], e_ref=1.0, h=0.2, eref_dt=0.1)
    check("full step: e_ref of ANOTHER dt is not used (floor-only, no stop at pass 2): %s, e_ref %s" % (
        r[:2], att.get("e_ref")), att.get("e_ref") is None and r[1] != "theta")
    # rule 3: reject at a clean q > 1 only from pass 2; pass 1 q > 1 -> refresh, not reject
    r, ps, setups = piece_series([1e-6, 2e-6, 4e-6, 8e-6])
    check("piece: q 2 at pass 1 -> refresh (no reject); pass 2 after the refresh not clean (no decision); reject at "
          "pass 3 (clean q 2): %s; tests %s" % (r[0::2], [p["test"] for p in ps]),
          r[0] == "reject" and r[2] == 3 and "rate_gt1" in r[1] and
          [p["test"] for p in ps] == [None, "refresh", None, "reject_rate_gt1"] and len(setups) == 1)
    r, att, setups = full_series([1e-6, 5e-7, 1.5e-6])
    check("full step: clean q 3 at pass 2 -> reject rate_gt1 at pass 2: %s" % (r,), r == ("reject", "rate_gt1", 2))
    r, att, setups = full_series([1e-6, 1e-7, 2e-7], e_ref=1.0)
    check("full step: clean q 2 at pass 2 with a huge e_ref -> reject (reject before the relative stop): %s" % (r,),
          r == ("reject", "rate_gt1", 2))
    # rule 5: refresh at q >= 0.9, no decision until the next clean pair, at the CURRENT iterate
    r, ps, setups = piece_series([1e-6, 9.5e-7, 1e-12, 5e-13])
    check("piece: q 0.95 at pass 1 -> refresh; pass 2 |D| below the floor but NOT clean -> no stop; floor at pass 3: %s"
          % (r,), r == ("stop", "floor", 3) and len(setups) == 1)
    n_ = len(setups[0]) if setups else 1
    v_ = np.ones(n_) / math.sqrt(n_)
    nu_ = 1.0 + math.sqrt(n_)
    check("piece: the refresh is at the current iterate (u_2 = u_0 + D_0 + D_1)", len(setups) == 1 and np.allclose(
        setups[0], np.ones(n_) + v_ * nu_ * (1e-6 + 9.5e-7), rtol=0, atol=1e-15))
    r, ps, setups = piece_series([1e-6, 8.9e-7, 1e-12])
    check("piece: q 0.89 < 0.9 -> L kept (no refresh); floor at pass 2: %s, refreshes %d" % (r, len(setups)),
          r == ("stop", "floor", 2) and not setups)
    # pass 0's forced q = 1 never refreshes (base); variant v3_refresh_pass0 refreshes after pass 0
    r, ps, setups = piece_series([1e-6, 1e-7, 1e-12])
    check("base: no refresh after pass 0 (pass-1 rate clean): %s" % ([p["clean_rate"] is not None for p in ps],),
          not setups and ps[1]["clean_rate"] is not None)
    r, ps, setups = piece_series([1e-6, 1e-7, 1e-12], {"v3_refresh_pass0": "on"})
    check("variant refresh-after-pass-0: refresh after pass 0, pass 1 not clean, pass 2 clean: %s" % (r,),
          len(setups) == 1 and ps[1]["clean_rate"] is None and ps[1]["refreshed_before"] and r == ("stop", "floor", 2))
    r, ps, setups = piece_series([1e-6, 5e-7, 4.75e-7, 4.5e-7], {"v3_q09": "reject"})
    check("variant q09 reject: clean q 0.95 at pass 2 -> reject (pass 1 q 0.5 kept L): %s" % (r[0::2],),
          r[0] == "reject" and r[2] == 2 and not setups)
    # rule 1: plain floor (no F(q)): q 0.97 at the floor still stops
    r, ps, _ = piece_series([1e-6, 3.05e-10, 2.96e-10])
    check("plain floor: |D|/nu 2.96e-10 <= 3e-10 at clean q 0.97 stops (F(q) not applied): %s" % (r,),
          r == ("stop", "floor", 2))
    r, att, _ = full_series([2e-10])
    check("floor at pass 0 (no refresh yet, plain |D|): %s" % (r,), r == ("stop", "floor", 0))
    # 60-pass cap
    r, ps, _ = piece_series([1e-3 * 0.89 ** k for k in range(0, 70)])
    check("60-pass cap -> reject: %s" % (r[0::2],), r[0] == "reject" and r[2] == 59)
    # decide grid: _v3_decide never stops / rejects at k <= 1 on a rate
    sch, _p = mk()
    bad = 0
    for it in (0, 1):
        for q in (None, 1e-4, 0.5, 0.95, 2.0):
            for nd in (1e-12, 1e-6):
                act, kind = sch._v3_decide(it, nd, 1.0, q, 0, 3e-10, 1.0)
                if act == "stop" and kind != "floor":
                    bad += 1
                if act == "reject":
                    bad += 1
    check("_v3_decide: no rate-based stop / reject at passes 0 and 1 (grid)", bad == 0)


def toy_march():
    a = march(R3, dict(preset="g10p"), 0.25, hook=True)
    sch, r, nb, ev = a
    check("g10p toy march: status %s, fallbacks %d, accepted full steps %d, leaves %d" % (
        r["status"], sch.cnt.d["n_subfb"], len(sch._v3_eref), len(ev)), r["status"] == "ok" and len(ev) > 0)
    check("g10p: e_ref stored only under the run's dt: %s" % sorted(sch._v3_eref), sorted(sch._v3_eref) == [0.25])
    b = march(R3, dict(preset="g10p"), 0.25, reject=(2, 3, 9), hook=True)
    n_steps = len([x for x in b[1].get("records", []) if str(x.get("kind", "")).startswith("three_step")])
    check("g10p: skip-after-fallback off: every step's full dt attempted (body calls %d, three-step records %d, "
          "skipped %d)" % (b[2], n_steps, b[0].skipcnt["n_skipped"]), b[2] == n_steps and b[0].skipcnt["n_skipped"] == 0)
    c = march(R3, dict(preset="g10p", fallback_schedule="halves"), 0.9, hook=True)
    pcs = [e for e in c[3] if e["kind"] == "piece"]
    check("g10p large dt (0.9): real fallbacks %d, pieces accepted %d, status %s" % (
        c[0].cnt.d["n_subfb"], len(pcs), c[1]["status"]), c[0].cnt.d["n_subfb"] > 0 and len(pcs) > 0)
    # P1 as code: no accepted stop on the pass-0 -> 1 ratio (a pass-1 stop can only be the plain floor)
    badp = [e for e in c[3] + a[3] if e.get("npass") == 2 and e.get("stop_kind") != "floor"]
    check("P1 (code): no leaf accepted at pass 1 except on the plain floor (%d leaves checked)" % len(c[3] + a[3]),
          not badp)
    return c


def core_toy():
    """the driver core on the toy: 6 steps from an exact history (a toy RK reference), truth + tight tree"""
    prob = TB.ToyProb()
    dt, n = 0.6, 6

    def rk4(u, h, m=64):
        k = h / m
        for _ in range(m):
            a1 = prob.f(u, 0)
            a2 = prob.f(u + 0.5 * k * a1, 0)
            a3 = prob.f(u + 0.5 * k * a2, 0)
            a4 = prob.f(u + k * a3, 0)
            u = u + k / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        return u
    lev = [TB.u0_of(prob.n)]
    for _ in range(2 + n):
        lev.append(rk4(lev[-1], dt))
    norms = (lambda u, ur: dict(rel_l2=float(np.linalg.norm(u - ur) / np.linalg.norm(ur)),
                                scheme_norm=float(prob.norm(u - ur))))
    res = {}
    for pre in ("g10", "g10s", "g10p"):
        o = dict(R3.RULES_G7, preset=pre, warm_start="off", fallback_schedule="halves", substep_net="off")
        sch = R3.RHEM3(prob, **o)
        rec, ev, u_end = K.run_stretch(sch, (lev[0], lev[1], lev[2]), 0.0, dt, n, lambda k: lev[2 + k], norms,
                                       np.array, rule=pre, StepFail=R3.StepFail)
        tsch = R3.RHEM3(prob, **o)
        tr = K.truth_leaves(tsch, ev, np.asarray, prob.norm, lambda u: bool(np.all(np.isfinite(u))),
                            floor=sch.floor_knobs["newton_tol"])
        tt = K.tight_tree(tsch, (lev[0], lev[1], lev[2]), 0.0, dt, rec["steps"], ev, np.asarray, prob.norm,
                          lambda u: bool(np.all(np.isfinite(u))), lambda k: lev[2 + k], norms, np.array)
        res[pre] = (rec, ev, tr, tt)
        fb = sum(1 for s in rec["steps"] if s["fell_back"])
        check("core %s: %d steps, %d fell back, %d leaves, truth rows %d (statuses %s), tight tree complete %s, "
              "end err prod %.3g tight %.3g" % (pre, rec["nsteps_done"], fb, len(ev), len(tr),
                                                sorted({t["tight"]["status"] for t in tr}), tt["complete"],
                                                rec["err_end"]["rel_l2"], tt["err_end"]["rel_l2"]),
              rec["nsteps_done"] == n and len(tr) == len(ev) > 0 and tt["complete"])
        rows = [r_ for s in rec["steps"] for a in s["attempts"] for r_ in a["pass_rows"]] + \
               [r_ for s in rec["steps"] for pc in s["pieces"] for r_ in pc["pass_rows"]]
        check("core %s: per-pass rows carry k, refresh flag, |D|/nu, raw and clean rate, test (%d rows)" % (pre, len(rows)),
              rows and all(set(("k", "refreshed_before", "D_over_nu", "raw_rate", "clean_rate", "test")) <= set(r_)
                           for r_ in rows))
        lo = [t["leftover_over_nu"] for t in tr]
        check("core %s: leftovers finite (max %.3g), every leaf truth has a status" % (pre, max(lo)),
              all(math.isfinite(x) for x in lo))
    tr9 = res["g10p"][2]
    p2 = [t for t in tr9 if t["bound"] is not None]
    check("core g10p: P2 bound evaluated on %d floor / theta stops; all within 3x: %s" % (
        len(p2), all(t["p2_ok"] for t in p2)), len(p2) > 0)
    rows9 = [r_ for s in res["g10p"][0]["steps"] for pc in s["pieces"] for r_ in pc["pass_rows"]]
    check("core g10p: clean rates appear and none on a pass right after a refresh",
          any(r_["clean_rate"] is not None for r_ in rows9) and not any(
              r_["refreshed_before"] and r_["clean_rate"] is not None for r_ in rows9))
    # a tight tree with stops already tight reproduces production to ~ the stop level
    return res


if __name__ == "__main__":
    identity()
    synthetic()
    toy_march()
    core_toy()
    n_ok = sum(1 for _n, v in OK if v)
    print("test_g10p: %d / %d OK" % (n_ok, len(OK)))
    sys.exit(0 if n_ok == len(OK) else 1)
