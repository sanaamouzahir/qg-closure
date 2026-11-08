"""test_g1s.py -- laptop tests of the g10 unified-stop job (spec G10_STOP_FIX v2.1; real rhem3 / hfa / ltj / g1s modules; numpy
toy only, no jax, no simulation).  S5_EXPERIMENTS defaults to the laptop main tree.
    python -B test_g1s.py [core]        core = the preset tests only (a-d)"""
import json
import os
import subprocess
import sys
import tempfile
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
for _d in (os.path.join(S5, "beat_ark3_night", "code"), os.path.join(S5, "halves_fullT_vs_ark3", "code"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import numpy as np  # noqa: E402
import g1s as G  # noqa: E402
import test_bn as TB  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
H = G.H
BASE = "728a2231"
OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def old_src(rel, base=None):
    return subprocess.run(["git", "-C", SI, "show", "%s:./%s" % (base or BASE, rel)], capture_output=True,
                          check=True).stdout.decode("utf-8")


def old_module(rel, name, base=None):
    m = types.ModuleType(name)
    m.__file__ = os.path.join(SI, rel.replace("/", os.sep))
    exec(compile(old_src(rel, base) if base else old_src(rel), name, "exec"), m.__dict__)
    return m


def march(R3m, opts, dt=0.25, nsteps=24, reject=()):
    """the wiring of nnj.scheme + hfa.wire_scheme on the numpy toy; every step's (rec, attempts) and every piece logged"""
    import importlib
    M3 = importlib.import_module("integrators.scheme.march3")
    prob = TB.ToyProb()
    o = dict(R3m.RULES_G7)
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(opts)
    sch = R3m.RHEM3(prob, **o)
    sch.piece_log = []
    log = []
    step0 = sch.step
    body0, cnt = sch._step_body, [0]

    def body(S, h, tight):
        cnt[0] += 1
        if cnt[0] - 1 in reject:                         # an injected rejection whose attempt carries a marked estimate
            st0 = dict(getattr(sch, "_last_st", None) or {})
            sch._last_st = dict(st0, e_prev=REJ_MARK, attempts=[])
            raise R3m.StepFail("test: injected rejection")
        return body0(S, h, tight)
    sch._step_body = body

    def step(S, dt_, tight=False):
        n0 = len(sch.piece_log)
        S2, rec = step0(S, dt_, tight=tight)
        st = getattr(sch, "_last_st", None) or {}
        log.append(dict(rec=rec, attempts=list(st.get("attempts") or []), e_prev_in=S.get("e_prev"), dt=dt_,
                        pieces=list(sch.piece_log[n0:]), stop=dict(st.get("stop") or {})))
        return S2, rec
    sch.step = step
    r = M3.march(sch, TB.u0_of(prob.n), 0.0, dt, nsteps * dt, start="ramp1d")
    return sch, r, prob, log


FORCE = dict(picard_rate=0.3, max_slow=0)
REJ_MARK = 123.456                                  # the estimate of an injected rejected attempt (must never be used)


def pass0(e_ref, acc=None):
    """_passes_g7 alone on a stub map: |D_0| = 1e-9 nu, carried crate_p 0.02, then |D_1| = 1e-14 nu; (npass, stop kind, q of the stop)"""
    prob = TB.ToyProb()
    sch = R3.RHEM3(prob, **dict(R3.RULES_G7, preset="g10s"))
    n = prob.n
    u0 = np.ones(n)
    nu = 1.0 + prob.norm(u0)
    v = np.ones(n) / prob.norm(np.ones(n))
    calls = [0]

    def G(u):
        calls[0] += 1
        return v * (1e-9 * nu if calls[0] == 1 else 1e-14 * nu)
    G.Fbox = [None]
    sch._e_last = acc
    st = {"e_prev": e_ref, "crate_p": 0.02, "crate": 1.0, "attempts": [], "stop": {}, "pass_buf": []}
    sch._G_at = lambda g, u, nd, nu_: g(u)
    sch._passes_g7(u0, st, [None], lambda u: None, G, u0, 0.1, 0.1, 0.1, "main", False)
    return st["npass_step"], st["stop"]["kind"], st["stop"]["rate_stop"], st["stop"]["e_ref_src"], st["attempts"][0].get("e_ref")


def core():
    # --- preset
    g, s = R3.preset_switches("g10"), R3.preset_switches("g10s")
    diff = {k for k in set(g) | set(s) if g.get(k) != s.get(k)}
    check("g10s differs from g10 in exactly {stop_unified, newton_tol, piece_floor, piece_stop_cap}: %s" % sorted(diff),
          diff == {"stop_unified", "newton_tol", "piece_floor", "piece_stop_cap"})
    check("g10s values: on, 1e-10, 1e-10, cap None", s["stop_unified"] == "on" and s["newton_tol"] == 1e-10 and
          s["piece_floor"] == 1e-10 and s["piece_stop_cap"] is None)
    check("production g10 preset has no new key", "stop_unified" not in g and g["piece_stop_cap"] == 1e-7)
    check("OPTIONS default stop_unified off", R3.OPTIONS["stop_unified"] == "off")
    # --- (a) the one stop function on a grid + F(q) inside both tests
    bad = 0
    n = 0
    for q in (0.0, 0.05, 0.5, 0.97, 0.98, 0.99, 1.0, 1.5):
        for nD in (1e-13, 1e-11, 1e-10, 1e-9, 1e-7):
            for eref in (None, 1e-12, 1e-9, 1e-6):
                for nu in (1.0, 1.6):
                    a, k = R3.stop_unified(q, nD, eref, nu, 0.1, 1e-10)
                    b = R3.fac_g7(q) * nD
                    wa = (eref is not None and b <= 0.1 * eref)
                    wk = "theta" if wa else ("floor" if b <= 1e-10 * nu else None)
                    n += 1
                    bad += int(a != (wk is not None) or k != wk)
    check("(a) stop_unified = the two tests with the same F(q) over a grid of %d" % n, bad == 0)
    calls = []
    orig = R3.stop_unified
    box = {}

    def spy(q, nD, e_ref, nu, theta, floor):
        calls.append(dict(q=q, nD=nD, e_ref=e_ref, nu=nu, theta=theta, floor=floor,
                          piece=bool(box["sch"]._subnet_live)))
        return orig(q, nD, e_ref, nu, theta, floor)
    R3.stop_unified = spy
    import importlib
    M3 = importlib.import_module("integrators.scheme.march3")
    orig_init = R3.RHEM3.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        box["sch"] = self
    R3.RHEM3.__init__ = init
    try:
        a_ = march(R3, dict(preset="g10s", **FORCE), 0.25)
        b_ = march(R3, dict(preset="g10s"), 0.25)
    finally:
        R3.stop_unified = orig
        R3.RHEM3.__init__ = orig_init
    fc = [c for c in calls if not c["piece"]]
    pc = [c for c in calls if c["piece"]]
    check("(a) both call sites reach the one function: full-step calls %d, piece calls %d" % (len(fc), len(pc)),
          len(fc) > 0 and len(pc) > 0)
    check("(a) both sites pass theta 0.1 and floor 1e-10", {c["theta"] for c in calls} == {0.1} and
          {c["floor"] for c in calls} == {1e-10})
    sch, r, _p, log = a_
    check("(forced fallback toy) status %s, fallbacks %d, accepted full steps %d" % (r["status"], sch.cnt.d["n_subfb"], sum(
        1 for x in log if not x["rec"].get("substep_fallback"))), r["status"] == "ok" and sch.cnt.d["n_subfb"] > 0)
    # --- (b) e_ref sourcing
    for lab, (s_, _r, _pp, l_) in (("forced", a_), ("plain", b_)):
        check("(b) no est_first under g10s (%s): n_firstest %d" % (lab, s_.cnt.d["n_firstest"]), s_.cnt.d["n_firstest"] == 0)
    gg = march(R3, dict(preset="g10", **FORCE), 0.25)
    check("(b) control: g10 computes est_first (n_firstest %d)" % gg[0].cnt.d["n_firstest"], gg[0].cnt.d["n_firstest"] > 0)
    fl = [x for x in log if x["attempts"]][:1]           # before any estimate exists: the first attempt of the run
    check("(b) the first attempt of the run has no e_ref (source none): %d" % len(fl),
          len(fl) == 1 and all(a["e_ref_exists"] is False and a["e_prev"] is None and a["e_ref_src"] == "none" for a in fl[0]["attempts"]))
    srcs_fl = {a["e_ref_src"] for x in log for a in x["attempts"]}
    check("(v2.3) attempts after a fallback take the piece estimates: sources seen %s" % sorted(srcs_fl), "piece" in srcs_fl)
    mx = march(R3, dict(preset="g10s", skip_after_fallback="off"), 0.25, 24, reject={2, 9, 15})
    log_m = mx[3]
    check("(mixed toy) accepted %d, fallbacks %d" % (sum(1 for x in log_m if not x["rec"].get("substep_fallback")),
                                                     mx[0].cnt.d["n_subfb"]), mx[0].cnt.d["n_subfb"] == 3)
    acc, nchecked, nfloor, wrong = None, 0, 0, 0
    for x in log_m:
        for pc_ in x["pieces"]:
            if not pc_.get("ok"):
                continue
            if acc is None:
                nfloor += int(pc_.get("e_ref_src") == "none" and pc_.get("e_ref") is None)
                wrong += int(pc_.get("e_ref_src") != "none")
            else:
                nchecked += 1
                ep = acc[0] * (pc_["h"] / acc[1]) ** 5
                wrong += int(not (pc_.get("e_ref_src") == "full_step" and pc_.get("e_ref") == acc[0] and
                                  pc_.get("dt_ref") == acc[1] and pc_.get("e_piece") == ep))
        if not x["rec"].get("substep_fallback"):
            e = x["rec"].get("e_est")
            acc = (float(e), float(x["dt"])) if e is not None else acc
    check("(b) piece e_ref = the last accepted full step's estimate, scaled (h/h_last)^5: %d pieces; floor-only before any "
          "accepted step: %d; wrong %d" % (nchecked, nfloor, wrong), nchecked > 0 and wrong == 0)
    fo = march(R3, dict(preset="g10s", picard_rate=0.0, max_slow=0), 0.25, 6)
    srcs = {p.get("e_ref_src") for x in fo[3] for p in x["pieces"] if p.get("ok")}
    n_acc = sum(1 for x in fo[3] if not x["rec"].get("substep_fallback"))
    kinds = {p.get("stop_kind") for x in fo[3] for p in x["pieces"] if p.get("ok")}
    fo_p = [p for x in fo[3] for p in x["pieces"] if p.get("ok")]
    check("(v2.3) no full step ever accepted (%d): sources %s: none only before the first piece estimate, then piece; stops %s" % (n_acc, srcs, kinds),
          n_acc == 0 and srcs == {"none", "piece"} and fo_p[0]["e_ref_src"] == "none" and fo_p[-1]["e_ref_src"] == "piece" and
          all(p["e_ref"] > 0 for p in fo_p if p["e_ref_src"] == "piece"))
    fc = [p for p in fo_p if p.get("four_levels")]
    check("(v2.3) piece records carry the estimate and the four-level flag: %d with four levels, %d without" % (len(fc), len(fo_p) - len(fc)),
          len(fc) > 0 and len(fo_p) > len(fc) and all(p.get("est_prev", 0) > 0 and p.get("est_prev_h", 0) > 0 for p in fc) and
          all(p.get("est_prev") is None for p in fo_p if not p.get("four_levels")))
    # --- the estimate's formula and the level rules, by hand
    pz = TB.ToyProb()
    sz = R3.RHEM3(pz, **dict(R3.RULES_G7, preset="g10s"))
    ul = [TB.u0_of(pz.n) * (1.0 + 0.1 * j) for j in range(5)]
    sz.setL(ul[3])
    fl_ = [pz.f(u_, 0.0) for u_ in ul]
    jl_ = [pz.jvp(ul[j], fl_[j]) for j in range(5)]
    r0 = [sz._piece_level(0.1 * j, ul[j], fl_[j], jl_[j]) for j in range(3)]
    check("(v2.3) fewer than four levels: no estimate, flag False", all(r_ == (None, None, False) for r_ in r0))
    check("(v2.3) a repeated level (a halved piece restarting) adds nothing", sz._piece_level(0.2, ul[2], fl_[2], jl_[2]) == (None, None, False) and len(sz._levels) == 3)
    h4 = sz._piece_level(0.3, ul[3], fl_[3], jl_[3])
    a4 = R3.ALPHA3
    af = a4[0] * fl_[0] + a4[1] * fl_[1] + a4[2] * fl_[2] + a4[3] * 0.1 * jl_[2] + a4[4] * fl_[3] + a4[5] * 0.1 * jl_[3]
    au = a4[0] * ul[0] + a4[1] * ul[1] + a4[2] * ul[2] + a4[3] * 0.1 * fl_[2] + a4[4] * ul[3] + a4[5] * 0.1 * fl_[3]
    e4 = float(R3.HEM3["EWom"][0] * 0.1 * pz.norm(af - sz.Lap(au)))
    check("(v2.3) the estimate = EW_omega(0) h |alpha| over the four levels (%.6g, by hand %.6g)" % (h4[0], e4), h4[2] is True and abs(h4[1] - 0.1) < 1e-14 and
          abs(h4[0] - e4) <= 1e-12 * e4 and sz._e_last[:2] == (h4[0], h4[1]) and sz._e_last[2] == "piece")
    h5 = sz._piece_level(0.55, ul[4], fl_[4], jl_[4])
    check("(v2.3) unequal levels: no estimate, flag False, e_last kept", h5 == (None, None, False) and sz._e_last[0] == h4[0])
    # --- validation (spec: reported, does not block): per-piece estimate against the true local error of that piece
    captured, s0_ = [], R3.RHEM3._onestep_1d_solve
    def cap_(self, u0, t0, h):
        u1 = s0_(self, u0, t0, h)
        if self._subnet_live:
            captured.append((u0.copy(), float(t0), float(h), np.array(u1)))
        return u1
    R3.RHEM3._onestep_1d_solve = cap_
    try:
        vr = march(R3, dict(preset="g10s", **FORCE), 0.25, 24)
    finally:
        R3.RHEM3._onestep_1d_solve = s0_
    pv = vr[2]
    def rk4(u, t, T, n=800):
        hh = (T - t) / n
        for _ in range(n):
            k1 = pv.f(u, t); k2 = pv.f(u + 0.5 * hh * k1, t); k3 = pv.f(u + 0.5 * hh * k2, t); k4 = pv.f(u + hh * k3, t)
            u = u + hh / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += hh
        return u
    v_p = [p for x in vr[3] for p in x["pieces"] if p.get("ok")]
    ratios = []
    for k in range(len(captured) - 1):                   # the estimate of piece k is recorded by the next piece's start
        if k + 1 < len(v_p) and v_p[k + 1].get("est_prev"):
            u0_, t0_, h_, u1_ = captured[k]
            err_ = pv.norm(u1_ - rk4(u0_, t0_, t0_ + h_))
            if err_ > 0:
                ratios.append(v_p[k + 1]["est_prev"] / err_)
    print("[v2.3 validation] per-piece estimate / true local error of that piece, toy: n %d, min %.3g, median %.3g, max %.3g" % (
        len(ratios), min(ratios), sorted(ratios)[len(ratios) // 2], max(ratios)) if ratios else "[v2.3 validation] no estimates")
    check("(v2.3) validation ran: %d pieces compared" % len(ratios), len(ratios) > 0)
    accs = {float(x["rec"]["e_est"]) for x in log_m if not x["rec"].get("substep_fallback") and x["rec"].get("e_est") is not None}
    used = {p.get("e_ref") for x in log_m for p in x["pieces"] if p.get("e_ref") is not None}
    check("(b) every piece e_ref is an accepted step's estimate (%d values); the rejected attempt's marked estimate never used"
          % len(used), used <= accs and len(used) > 0 and REJ_MARK not in used)
    aft = [x for i, x in enumerate(log_m) if i > 0 and log_m[i - 1]["rec"].get("substep_fallback") and not x["rec"].get("substep_fallback")]
    def acc_before(i_):
        for y in reversed(log_m[:i_]):
            if not y["rec"].get("substep_fallback") and y["rec"].get("e_est") is not None:
                return float(y["rec"]["e_est"]), float(y["dt"])
        return None
    bad_ = 0
    for x in aft:
        i_ = next(j for j, y in enumerate(log_m) if y is x)
        a_c = acc_before(i_)
        want = None if a_c is None else a_c[0] * (x["dt"] / a_c[1]) ** 5
        a0 = x["attempts"][0]
        bad_ += int(not (x["e_prev_in"] is None and a_c is not None and a0["e_ref_src"] == "full_step" and
                         a0["e_ref"] == want and a0["e_ref_exists"] is True and x["stop"].get("e_ref_src") == a0["e_ref_src"]))
    check("(v2.2) the full step right after a fallback uses the carried accepted estimate, scaled (dt/dt_acc)^5: %d steps, wrong %d"
          % (len(aft), bad_), len(aft) == 3 and bad_ == 0)
    nxt = [x for i, x in enumerate(log_m) if i > 0 and not log_m[i - 1]["rec"].get("substep_fallback") and
           not x["rec"].get("substep_fallback") and x["attempts"]]
    check("(v2.3) a full step after an accepted full step uses its estimate (source full_step): %d" % len(nxt), len(nxt) > 0 and all(
        x["attempts"][0]["e_ref_src"] == "full_step" and x["attempts"][0]["e_ref"] == x["e_prev_in"] for x in nxt))
    # --- the pass-0 rule of a floor-only full step (review of 7c5d8ba8)
    res = []
    for e_ref in (None, 1e-20):
        res.append(pass0(e_ref))
    check("floor-only full step, carried crate_p 0.02, |D_0| = 1e-9 nu: no stop at pass 0 (F(0.98) = 49), stops at pass %s"
          % res[0][0], res[0][0] == 2 and res[0][1] == "floor" and res[0][2] < 1e-3)
    c0 = pass0(None, acc=(1e-20, 0.2, "full_step"))
    check("(v2.2) first attempt after a fallback with a carried e_ref: pass 0 uses rate 1, no stop at pass 0 (npass %s, q %s, source %s, e_ref %s)"
          % (c0[0], c0[2], c0[3], c0[4]), c0[0] == 2 and c0[2] < 1e-3 and c0[3] == "full_step" and
          abs(c0[4] - 1e-20 * 0.5 ** 5) < 1e-33)
    n0 = pass0(None)
    check("(v2.2) no full step ever accepted: floor only (source %s, kind %s)" % (n0[3], n0[1]), n0[3] == "none" and n0[1] == "floor")
    check("the same step with an e_ref present keeps the carried rate at pass 0 (stops at pass %s, kind %s), as g10" % res[1][:2],
          res[1][0] == 1 and res[1][1] == "floor" and abs(res[1][2] - 0.02) < 1e-15)
    try:
        R3.RHEM3(TB.ToyProb(), **dict(R3.RULES_G7, preset="g10s", first="tight"))
        check("stop_unified refuses first = tight", False)
    except AssertionError as ex:
        check("stop_unified refuses first = tight", "tight" in str(ex))
    # --- (c) production g10 bit-identical to the base commit
    R0 = old_module("integrators/scheme/rhem3.py", "rhem3_%s" % BASE)
    nn = 0
    for opts, dt in ((dict(preset="g10"), 0.25), (dict(preset="g10"), 0.6), (dict(preset="g10", **FORCE), 0.25),
                     (dict(fallback_schedule="halves"), 0.25)):
        a0 = march(R0, opts, dt)
        a1 = march(R3, opts, dt)
        TB.same_run(a0[:3], a1[:3])
        same = json.dumps([x["rec"].get("e_est") for x in a0[3]]) == json.dumps([x["rec"].get("e_est") for x in a1[3]])
        check("(c) g10 bit-identical to %s (opts %s, dt %s): state, counters, ledger, every e_est" % (BASE, sorted(opts), dt),
              same)
        nn += 1
    # --- plain g10s bit-identical to 9bb0566e (the last reviewed numerics; the commit after it only adds records and net paths)
    R9 = old_module("integrators/scheme/rhem3.py", "rhem3_9bb0566e", base="9bb0566e")
    for opts, dt, rej in ((dict(preset="g10s"), 0.25, ()),):    # no fallback: v2.3 changes nothing there (the e_ref of a fallback run changes by design)
        a0 = march(R9, opts, dt, 24, reject=rej)
        a1 = march(R3, opts, dt, 24, reject=rej)
        TB.same_run(a0[:3], a1[:3])
        same = json.dumps([[x["rec"].get("e_est"), x["stop"].get("kind")] for x in a0[3]]) == json.dumps(
            [[x["rec"].get("e_est"), x["stop"].get("kind")] for x in a1[3]])
        check("plain g10s bit-identical to 9bb0566e (opts %s, reject %s): state, counters, ledger, e_est, stop kinds" % (sorted(opts), sorted(rej)), same)
    # --- (d) arms
    H0 = old_module("experiments/S5_3d/halves_fullT_vs_ark3/code/hfa.py", "hfa_%s" % BASE)
    for k in ("g10_plain", "g10_net", "g10_id"):
        check("(d) ARMS[%s] unchanged" % k, json.dumps(H0.ARMS[k], sort_keys=True) == json.dumps(H.ARMS[k], sort_keys=True))
    ep, en = H.expected_options(H.ARMS["g10s_plain"]), H.expected_options(H.ARMS["g10_plain"])
    d = {k for k in set(ep) | set(en) if ep.get(k) != en.get(k)}
    check("(d) expected_options(g10s_plain) vs (g10_plain) differ in %s" % sorted(d),
          d == {"preset", "stop_unified", "newton_tol", "piece_floor", "piece_stop_cap"})
    for a, b in (("g10s_plain", "g10_plain"), ("g10s_net", "g10_net")):
        x, y = dict(H.ARMS[a]), dict(H.ARMS[b])
        x.pop("words"), y.pop("words"), x.pop("opts"), y.pop("opts")
        check("(d) %s mirrors %s" % (a, b), x == y and H.ARMS[a]["opts"] == {"preset": "g10s"})


def main():
    core()
    if len(sys.argv) < 2 or sys.argv[1] != "core":
        import test_g1s_job as TJ
        TJ.run(check)
    n = sum(1 for _k, v in OK if v)
    print("test_g1s: %d / %d OK" % (n, len(OK)))
    return 0 if n == len(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
