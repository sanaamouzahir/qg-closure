"""test_rhem4_piece_eref.py -- integrators.scheme.rhem4 (arm P of the piece/floor/net diagnostic job, Sanaa 11 Nov): the
piece relative stop with an outside e_piece (option v3_piece_eref), rhem3.py untouched.
    python -B integrators/tests/test_rhem4_piece_eref.py      (needs git for the rhem3.py byte check)
Production modules only, marched by integrators.scheme.march3 on the 24-point toy of test_bn.py (the harness of
test_rhem3_phi_pretest.py, imported).
(0) rhem3.py is byte-identical to 6ee867e7 (sha256 929b91d5...); scheme_class('P') = RHEM4, every other arm = RHEM3.
(1) v3_piece_eref None (default): RHEM4 == rhem3.RHEM3 byte for byte (states, counters, ledger, e_log, v3 counters, pass
    sequences, piece passes, accepted states, net calls, floor knobs) and the same pass_hook stream; no net and a net.
(2) a callable that always returns None: the same identity; every piece was asked.
(3) e_piece = 0 (thr 0: the relative test can never act): states / counters identical to RHEM3 (the floor and reject
    branches are rhem3's own order).
(4) an acting e_piece (F '1' and 'q1mq', theta 1 and 0.3): on every piece pass the logged test_value = F |D_k|, thr =
    theta e_piece; stop 'theta' exactly where floor fails, k >= 2, q <= 1 and F |D_k| <= thr; theta stops happen; no
    theta stop before pass 2; piece_stop_cnt n_theta / n_floor = the logged stop kinds (fallback pieces); the callable
    sees the previous accepted piece's (h, e_piece); before the first theta stop the run is identical to RHEM3."""
import hashlib
import os
import subprocess
import sys
import types

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # BLAS single-threaded (before numpy)
    os.environ[_v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import test_rhem3_phi_pretest as TP  # noqa: E402  (puts SI and test_bn on sys.path)
import numpy as np  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import rhem4 as R4  # noqa: E402

BASE = "6ee867e7"
SHA_RHEM3 = "929b91d57d75c7687cc45cbd11f36300fd7c8b6a25b847ea79520b4112afb048"
check = TP.check
M4 = types.SimpleNamespace(RHEM3=R4.RHEM4, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)
RUNS = (((), 0.25), ((2, 5), 0.25), ((), 0.9), ((1,), 0.9), ((0, 3, 6), 0.9))


def n_pieces(s):
    return len(s.piece_log or [])


def zero():
    with open(os.path.join(SI, "integrators", "scheme", "rhem3.py"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    check("(0) rhem3.py sha256 = %s..." % SHA_RHEM3[:8], sha == SHA_RHEM3)
    try:
        r = subprocess.run(["git", "-C", SI, "diff", "--quiet", BASE, "--", "integrators/scheme/rhem3.py"], timeout=60)
        check("(0) rhem3.py: git diff vs %s empty" % BASE, r.returncode == 0)
    except (OSError, subprocess.SubprocessError):
        print("SKIP git diff (no git)")
    check("(0) scheme_class: P -> RHEM4, A/B1/C1 -> RHEM3", R4.scheme_class("P") is R4.RHEM4 and
          all(R4.scheme_class(a) is R3.RHEM3 for a in ("A", "B1", "B3", "C1", "C2", "C3")))
    check("(0) option defaults", R4.P4_OPTIONS == {"v3_piece_eref": None, "v3_piece_F": "1", "v3_piece_theta": 1.0})


def identity(tag, extra, expect_asked=False):
    tot = 0
    for pre in ("g10p", "g10", "g10s"):
        for rej, dt in RUNS:
            a = TP.march(R3, dict(preset=pre), dt, reject=rej)
            b = TP.march(M4, dict(preset=pre, **extra()), dt, reject=rej)
            ok, why = TP.same(a, b)
            tot += n_pieces(b[0])
            if expect_asked:
                ok = ok and b[0].p4cnt["n_asked"] == sum(1 for x in b[0].piece_log if "v3_passes" in x)
            check("(%s) %s no net: RHEM4 == RHEM3 (reject %s, dt %s; %d pieces) %s" % (
                tag, pre, list(rej), dt, n_pieces(b[0]), why), ok)
    for nm, corr in TP.NETS[1:]:
        for opts, rej, dt in ((dict(preset="g10p", substep_net="on"), (), 0.9),
                              (dict(preset="g10p", substep_net="on"), (0, 3, 6), 0.9),
                              (dict(preset="g10p"), (2, 5), 0.25)):
            sa, sb = TP.Spy(), TP.Spy()
            a = TP.march(R3, opts, dt, reject=rej, net=TP.StubNet(), corr=corr, hook=sa)
            b = TP.march(M4, dict(opts, **extra()), dt, reject=rej, net=TP.StubNet(), corr=corr, hook=sb)
            ok, why = TP.same(a, b)
            ok2, why2 = TP.same_events(sa.ev, sb.ev)
            tot += n_pieces(b[0])
            check("(%s) net %s %s: RHEM4 == RHEM3, same hook stream (reject %s, dt %s; %d pieces, %d events) %s %s" % (
                tag, nm, opts, list(rej), dt, n_pieces(b[0]), len(sb.ev), why, why2), ok and ok2)
    for rej, dt in RUNS:
        sa, sb = TP.Spy(), TP.Spy()
        TP.march(R3, dict(preset="g10p"), dt, reject=rej, hook=sa)
        TP.march(M4, dict(preset="g10p", **extra()), dt, reject=rej, hook=sb)
        ok, why = TP.same_events(sa.ev, sb.ev)
        check("(%s) g10p no net: same pass_hook stream (reject %s, dt %s; %d events) %s" % (
            tag, list(rej), dt, len(sb.ev), why), ok and len(sb.ev) > 0)
    check("(%s) pieces were exercised (%d)" % (tag, tot), tot > 0)


def acting():
    n_theta_all = 0
    for F in ("1", "q1mq"):
        for theta in (1.0, 0.3):
            for scale in (1e-6, 1e-3):
                for rej, dt in RUNS[1:]:
                    seen = []

                    def eref(info, seen=seen, scale=scale):
                        seen.append(dict(info))
                        return scale * info["h"] ** 5

                    sp = TP.Spy()
                    b = TP.march(M4, dict(preset="g10p", v3_piece_eref=eref, v3_piece_F=F, v3_piece_theta=theta), dt,
                                 reject=rej, hook=sp)
                    s = b[0]
                    pl = [x for x in s.piece_log if "v3_passes" in x]
                    bad, nth, nfl, first_theta = [], 0, 0, None
                    for j, x in enumerate(pl):
                        e = None
                        for ent in x["v3_passes"]:
                            e = ent["e_piece"]
                            q, D, k = ent["raw_rate"], ent["D"], ent["k"]
                            Fv = 1.0 if F == "1" else (R3.fac_g7(q) if q is not None else None)
                            tv = None if Fv is None else Fv * D
                            if ent["test_value"] != tv or ent["thr"] != theta * e:
                                bad.append((j, k, "log"))
                            fl = D <= float(s.floor_knobs["piece_floor"]) * D / ent["D_over_nu"]
                            want = "floor" if fl else ("reject_rate_gt1" if (q is not None and k >= 2 and q > 1.0) else
                                                       ("theta" if (q is not None and k >= 2 and tv <= theta * e) else None))
                            got = ent["test"]
                            if got != want and not (want is None and got in ("reject_nonfinite", "reject_cap")):
                                bad.append((j, k, got, want))
                            if got == "theta":
                                nth += 1
                                first_theta = j if first_theta is None else first_theta
                                if k < 2:
                                    bad.append((j, k, "theta before pass 2"))
                            if got == "floor":
                                nfl += 1
                    n_theta_all += nth
                    psc = s.piece_stop_cnt
                    ok_cnt = psc["n_theta"] == nth and psc["n_floor"] == nfl and s.p4cnt["n_stop_theta"] == nth
                    # the callable sees the previous ACCEPTED piece
                    lag_ok = True
                    acc = []
                    for info in seen:
                        if acc:
                            lag_ok &= info["prev_h"] == acc[-1][0] and info["prev_e_piece"] == acc[-1][1]
                        else:
                            lag_ok &= info["prev_h"] is None
                        mt = [x for x in pl if x["t0"] == info["t0"] and x["h"] == info["h"]]
                        if mt and mt[-1].get("ok"):
                            acc.append((info["h"], scale * info["h"] ** 5))
                    ev_ok = all(("e_piece" in e and "thr" in e and "test_value" in e)
                                for e in sp.ev if e.get("ev") == "pass" and e.get("kind") == "piece")
                    check("(4) F %s theta %s e = %g h^5 (reject %s, dt %s): %d pieces, %d theta / %d floor stops; logged "
                          "F|D| and thr; stop rule as specified; counters book the kinds; lag info; hook fields %s" % (
                              F, theta, scale, list(rej), dt, len(pl), nth, nfl, bad[:3]),
                          not bad and ok_cnt and lag_ok and ev_ok and len(seen) == len(pl))
                    if first_theta is not None:          # before the first theta stop: identical to RHEM3
                        a = TP.march(R3, dict(preset="g10p"), dt, reject=rej)
                        pa = [x for x in a[0].piece_log if "v3_passes" in x]
                        same_pre = all([(e["k"], e["D"], e["test"]) for e in pa[j]["v3_passes"]] ==
                                       [(e["k"], e["D"], e["test"]) for e in pl[j]["v3_passes"]]
                                       for j in range(first_theta))
                        tp = [(e["k"], e["D"]) for e in pl[first_theta]["v3_passes"]]
                        same_pre &= tp == [(e["k"], e["D"]) for e in pa[first_theta]["v3_passes"]][:len(tp)]
                        check("(4)   ... before the first theta stop the pieces equal RHEM3's", same_pre)
    check("(4) theta stops fired overall (%d)" % n_theta_all, n_theta_all > 0)


# ------------------------------------------------------------------ diagnostic job 2: S1, G1, G3 (Sanaa 11 Nov evening)
G10P_FLOOR = 3.0e-10                                     # the g10p floors (spec G10_STOP_FIX_v3_TEST), test's own constant
S1_TOL = 1.0e-12                                         # arm B3's solve_tol (nof_core DIAG_ARMS B3)


def d2_off_identity():
    """(5) every job-2 switch OFF (explicitly, also with the inert sub-settings changed): RHEM4 == RHEM3 bit for bit"""
    identity("5", lambda: dict(s1_tight="off", s1_factor=10.0, s1_solve_tol=1e-12, s1_jf="exact", g1_gate_max=None,
                               g3_cap="off"))
    identity("5b", lambda: dict(s1_tight="off", s1_factor=3.0, s1_solve_tol=1e-13, s1_jf="same"))
    check("(5) scheme_class: S1 / G1 / G3 / P2 -> RHEM4; G2 / S2 / B3 -> RHEM3",
          all(R4.scheme_class(a) is R4.RHEM4 for a in ("S1", "G1", "G3", "P2")) and
          all(R4.scheme_class(a) is R3.RHEM3 for a in ("G2", "S2", "B3", "A", "B1")))
    check("(5) option defaults (all off)", R4.D2_OPTIONS == {"s1_tight": "off", "s1_factor": 10.0, "s1_solve_tol": 1e-12,
                                                             "s1_jf": "exact", "g1_gate_max": None, "g3_cap": "off"})


def s1_tests():
    """(6) S1: every G call of a stop_v3 loop after an applied update D_k: tight (all its solves at 1e-12, J.f exact = the
    toy's own jvp called, no FD J.f) iff |D_k| <= 10 floor nu, recomputed here from the loop that called (full step:
    newton_tol, piece: piece_floor) and the test's own floor constants; otherwise the inexact tolerance
    max(1e-10, min(1e-6, 0.1 |D_k| / nu)) recomputed here, FD J.f.  s1_factor 0: never tight -> RHEM3 bit for bit."""
    import inspect
    TB = TP.TB
    for rej, dt in RUNS:
        a = TP.march(R3, dict(preset="g10p"), dt, reject=rej)
        b = TP.march(M4, dict(preset="g10p", s1_tight="on", s1_factor=0.0), dt, reject=rej)
        ok, why = TP.same(a, b)
        check("(6) S1 on, s1_factor 0 (never tight): RHEM4 == RHEM3 (reject %s, dt %s) %s" % (list(rej), dt, why), ok)
    n_t_all, n_l_all = 0, 0
    for pov, fl_piece in (({}, G10P_FLOOR), ({"piece_floor": 1.0e-9}, 1.0e-9)):
        for rej, dt in RUNS:
            rows = []
            jv0 = TB.ToyProb.jvp
            cnt = {"jv": 0}

            def jv_count(self, u, v, t=None, _f=jv0):
                cnt["jv"] += 1
                return _f(self, u, v, t)
            TB.ToyProb.jvp = jv_count
            orig_init = R4.RHEM4.__init__

            def init_wrap(self, prob, **o):           # wrap _G_at on the instance: record what each call did
                orig_init(self, prob, **o)
                g_at = self._G_at

                def _G_at(G, u, nD, nu, _s=self):
                    caller = inspect.stack()[1].function
                    t0, j0, fd0 = len(_s.prob_raw.tols), cnt["jv"], _s.fdjv["n_jv_fd"]
                    out = g_at(G, u, nD, nu)
                    rows.append(dict(caller=caller, nD=float(nD), nu=float(nu), tols=list(_s.prob_raw.tols[t0:]),
                                     jv=cnt["jv"] - j0, fd=_s.fdjv["n_jv_fd"] - fd0))
                    return out
                self._G_at = _G_at
            R4.RHEM4.__init__ = init_wrap
            try:
                b = TP.march(M4, dict(preset="g10p", preset_override=dict(pov) or None, s1_tight="on"), dt, reject=rej)
            finally:
                R4.RHEM4.__init__ = orig_init
                TB.ToyProb.jvp = jv0
            bad, nt, nl = [], 0, 0
            for r in rows:
                if r["caller"] == "_passes_v3":
                    fl = G10P_FLOOR
                elif r["caller"] in ("_piece_v3", "_piece_v3_eref"):
                    fl = fl_piece
                else:
                    bad.append(("caller", r["caller"]))
                    continue
                tight = r["nD"] <= 10.0 * fl * r["nu"]
                if tight:
                    nt += 1
                    if not (r["tols"] and all(t == S1_TOL for t in r["tols"]) and r["jv"] >= 1 and r["fd"] == 0):
                        bad.append(("tight", r))
                else:
                    nl += 1
                    want = max(1e-10, min(1e-6, 0.1 * r["nD"] / r["nu"]))
                    if not (r["tols"] and all(abs(t - want) <= 1e-15 * want for t in r["tols"]) and r["jv"] == 0 and
                            r["fd"] >= 1):
                        bad.append(("loose", r["nD"], r["nu"], want, r["tols"][:2], r["jv"], r["fd"]))
            s = b[0]
            n_t_all += nt
            n_l_all += nl
            cnt_ok = s.d2cnt["n_s1_tight"] == nt and s.d2cnt["n_s1_G"] == nt + nl and len(s.s1_log) == nt + nl
            check("(6) S1 on %s (reject %s, dt %s): %d G calls tight, %d inexact; decision = |D_k| <= 10 floor nu "
                  "(independent); tight: all solves 1e-12 + exact J.f; else inexact tol + FD J.f; counters %s" % (
                      pov or "g10p", list(rej), dt, nt, nl, bad[:2]),
                  not bad and cnt_ok and b[1]["status"] == "ok")
    check("(6) S1: both branches exercised (tight %d, inexact %d)" % (n_t_all, n_l_all), n_t_all > 0 and n_l_all > 0)


def strip(ev, keys):
    return [{k: v for k, v in e.items() if k not in keys} for e in ev]


def g1_tests():
    """(7) G1 (g1_gate_max): no net call on a pass whose gate secant q_gate > the limit.  Independent: every hook pass
    event with an open lower gate and no pre-test that was handed to the net has q_gate <= limit; every such event with
    q_gate > limit has net_on False and g1_gate_hi True; the stub's call count = net_on events; before the first G1 skip
    the event stream equals RHEM3's.  g1_gate_max 1e30: RHEM3 bit for bit (events equal without the added key)."""
    n_skip_all = 0
    for nm, corr in TP.NETS[1:]:
        for opts, rej, dt in ((dict(preset="g10p", substep_net="on"), (), 0.9),
                              (dict(preset="g10p", substep_net="on"), (0, 3, 6), 0.9),
                              (dict(preset="g10p"), (2, 5), 0.25), (dict(preset="g10p", substep_net="on"), (), 0.25)):
            sa = TP.Spy()
            a = TP.march(R3, opts, dt, reject=rej, net=TP.StubNet(), corr=corr, hook=sa)
            sb = TP.Spy()
            b = TP.march(M4, dict(opts, g1_gate_max=1e30), dt, reject=rej, net=TP.StubNet(), corr=corr, hook=sb)
            ok, why = TP.same(a, b)
            ok2, why2 = TP.same_events(sa.ev, strip(sb.ev, ("g1_gate_hi",)))
            check("(7) G1 limit 1e30 net %s %s (reject %s, dt %s): RHEM4 == RHEM3 %s %s" % (
                nm, opts, list(rej), dt, why, why2), ok and ok2)
            for lim in (1.0, 0.6):
                sb = TP.Spy()
                b = TP.march(M4, dict(opts, g1_gate_max=lim), dt, reject=rej, net=TP.StubNet(), corr=corr, hook=sb)
                pe = [e for e in sb.ev if e.get("ev") == "pass" and "net_on" in e]
                bad, nskip, first = [], 0, None
                for i, e in enumerate(sb.ev):
                    if e.get("ev") != "pass" or "net_on" not in e:
                        continue
                    qg = e.get("q_gate")
                    if e["net_on"] and (qg is None or qg > lim):
                        bad.append(("net on above limit", i, qg))
                    if e.get("g1_gate_hi"):
                        nskip += 1
                        first = i if first is None else first
                        if e["net_on"] or not (qg is not None and qg > lim and min(1.0, qg) > 0.2):
                            bad.append(("skip", i, qg, e["net_on"]))
                n_on = sum(1 for e in pe if e["net_on"])
                pre_ok = True
                if first is not None:
                    pre_ok, _w = TP.same_events(sa.ev[:first], strip(sb.ev[:first], ("g1_gate_hi",)))
                n_skip_all += nskip
                check("(7) G1 limit %s net %s %s (reject %s, dt %s): %d skips, %d net calls; no net call with q_gate > "
                      "limit; calls = net_on events; identical to RHEM3 before the first skip %s" % (
                          lim, nm, opts, list(rej), dt, nskip, n_on, bad[:2]),
                      not bad and len(b[3]) == n_on and pre_ok and b[0].d2cnt["n_g1_skip"] == nskip)
    check("(7) G1 skips fired overall (%d)" % n_skip_all, n_skip_all > 0)


def g3_tests():
    """(8) G3 (g3_cap on).  The stub net's raw c = raw(d), mean-removed in the stub (as arm C2's wrapper of _nn2_corr:
    the projection happens INSIDE _nn2_corr, so before the cap).  Independent numpy re-computation on every net pass
    event: c_want = P(raw(d)) min(1, |d| / |P(raw(d))|), |.| = numpy sqrt(sum x^2), P = x - mean(x); the applied c
    (event) equals it to 1e-13 relative; the logged scale equals the numpy scale; scaled passes have |c| = |d|.  A stub
    that never exceeds |d| (0.3 d): states / passes = RHEM3 with the same stub, ledger = RHEM3 + exactly one norm + one
    axpy per net call."""
    rawbig = lambda d: -0.5 * d + 1.5 * np.roll(d, 1) + 0.2   # noqa: E731  (|c| > |d| typically; a mean to remove)
    proj = lambda x: x - np.mean(x)                           # noqa: E731
    n_scaled_all, n_order_differs = 0, 0
    for opts, rej, dt in ((dict(preset="g10p", substep_net="on"), (), 0.9),
                          (dict(preset="g10p", substep_net="on"), (0, 3, 6), 0.9),
                          (dict(preset="g10p"), (2, 5), 0.25), (dict(preset="g10p", substep_net="on"), (), 0.25)):
        sb = TP.Spy()
        b = TP.march(M4, dict(opts, g3_cap="on"), dt, reject=rej, net=TP.StubNet(), corr=lambda d: proj(rawbig(d)),
                     hook=sb)
        bad, nsc, nnet = [], 0, 0
        for i, e in enumerate(sb.ev):
            if e.get("ev") != "pass" or not e.get("net_on"):
                continue
            nnet += 1
            d = np.asarray(e["d"])
            cr = proj(rawbig(d))
            nd, nc = float(np.sqrt(np.sum(d * d))), float(np.sqrt(np.sum(cr * cr)))
            s = min(1.0, nd / nc)
            cw = cr * s
            c = np.asarray(e["c"])
            if not np.allclose(c, cw, rtol=1e-13, atol=1e-13 * nd):
                bad.append(("c", i))
            if abs(e["g3_scale"] - s) > 1e-13 * s:
                bad.append(("scale", i, e["g3_scale"], s))
            if s < 1.0:
                nsc += 1
                if abs(float(np.sqrt(np.sum(c * c))) - nd) > 1e-13 * nd:
                    bad.append(("|c| != |d|", i))
                rb = rawbig(d)                           # capping BEFORE the projection would give another c
                cb = proj(rb * min(1.0, nd / float(np.sqrt(np.sum(rb * rb)))))
                n_order_differs += int(not np.allclose(cb, cw, rtol=1e-12, atol=0.0))
        n_scaled_all += nsc
        check("(8) G3 %s (reject %s, dt %s): %d net passes, %d scaled; applied c = numpy P(raw) min(1, |d|/|P(raw)|); "
              "logged scale; |c| = |d| when scaled %s" % (opts, list(rej), dt, nnet, nsc, bad[:2]),
              not bad and nnet > 0 and b[0].d2cnt["n_g3_scaled"] == nsc and b[0].d2cnt["n_g3_net"] == nnet)
        # a stub that never exceeds |d|: same run as RHEM3, ledger + one norm + one axpy per net call
        small = lambda d: 0.3 * d                        # noqa: E731
        sa, sb = TP.Spy(), TP.Spy()
        a = TP.march(R3, opts, dt, reject=rej, net=TP.StubNet(), corr=small, hook=sa)
        b = TP.march(M4, dict(opts, g3_cap="on"), dt, reject=rej, net=TP.StubNet(), corr=small, hook=sb)
        A_, B_ = a[0], b[0]
        st_ok = (np.array_equal(np.asarray(a[1]["u"]), np.asarray(b[1]["u"])) and A_.v3cnt == B_.v3cnt and
                 a[2].att == b[2].att and TP.pieces(A_) == TP.pieces(B_) and a[3] == b[3] and
                 [e for _t, e in A_.e_log] == [e for _t, e in B_.e_log])
        la, lb = A_.led.totals_by_key(), B_.led.totals_by_key()
        n = 24
        want = dict(la)
        for k in ("norm[n=%d]" % n, "axpy[n=%d]" % n):
            want[k] = want.get(k, 0) + len(a[3])
        ev_ok, why = TP.same_events(sa.ev, strip(sb.ev, ("g3_scale", "g3_c_raw")))
        sc_ok = all(e["g3_scale"] == 1.0 for e in sb.ev if e.get("ev") == "pass" and e.get("net_on"))
        check("(8) G3 with |c| <= |d| %s (reject %s, dt %s): states / passes / net calls = RHEM3; ledger = RHEM3 + %d "
              "norm + %d axpy exactly; hook stream equal (scale 1) %s" % (opts, list(rej), dt, len(a[3]), len(a[3]), why),
              st_ok and lb == want and ev_ok and sc_ok and len(a[3]) > 0)
    check("(8) G3 scaled passes overall (%d); capping before the projection would differ on %d" % (
        n_scaled_all, n_order_differs), n_scaled_all > 0 and n_order_differs > 0)


# ------------------------------------------------------------------ diagnostic job 3: piece_floor_reads (Sanaa 12 Nov)
def l2(x):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.sum(x * x)))


def f3_hand(mode, w, nd, nD, nu, q, k, net_on, floor=G10P_FLOOR):
    """independent hand rule of one PIECE pass (no pre-test fired): returns (act, kind)"""
    fl = floor * nu
    if net_on and mode == "d":
        hit = nd <= fl
    elif net_on and mode == "d_within":
        hit = nD <= fl and nd <= w * fl
    else:
        hit = nD <= fl                                   # plain pass: D = d; today's rule
    if hit:
        return "stop", "floor"
    if q is not None and k >= 2 and q > 1.0:
        return "reject", "rate_gt1"
    return None, None


def f3_tests():
    """(9) piece_floor_reads.  "D" (explicit): RHEM4 == RHEM3 bit for bit (the full identity suite).  No net: "d" and
    "d_within:1.5" == RHEM3 (no net pass exists).  Acting (substep_net on; pre-test on as in the job AND off so that net
    passes can have |d| <= floor nu): on every piece pass event the decision equals the hand rule computed from numpy
    |d| = |ev.d|, |D| = |ev.D| (l2 on the toy), ev.nu and the test's own floor 3e-10: arm "d" stops a net pass only when
    |d| <= floor nu; arm "d_within:1.5" only when |D| <= floor nu AND |d| <= 1.5 floor nu; plain passes = today's rule;
    full-step events never carry the switch; before the first pass where the hand rule differs from today's the event
    stream equals RHEM3's."""
    identity("9", lambda: dict(piece_floor_reads="D"))
    check("(9) scheme_class F0 / FA / FB -> RHEM4; option default 'D'",
          all(R4.scheme_class(a) is R4.RHEM4 for a in ("F0", "FA", "FB")) and R4.F3_OPTIONS == {"piece_floor_reads": "D"})
    for v in ("d", "d_within:1.5"):
        for rej, dt in RUNS:
            a = TP.march(R3, dict(preset="g10p"), dt, reject=rej)
            b = TP.march(M4, dict(preset="g10p", piece_floor_reads=v), dt, reject=rej)
            ok, why = TP.same(a, b)
            check("(9) no net, piece_floor_reads %s: RHEM4 == RHEM3 (reject %s, dt %s; %d pieces) %s" % (
                v, list(rej), dt, n_pieces(b[0]), why), ok)
    bad_opt = False
    try:
        R4.parse_floor_reads("x")
    except AssertionError:
        bad_opt = True
    check("(9) an unknown value is refused", bad_opt)
    tot = {"d": [0, 0, 0], "d_within": [0, 0, 0]}        # net piece passes, decisions differing from today, stops
    for v in ("d", "d_within:1.5"):
        mode, w = R4.parse_floor_reads(v)
        for nm, corr in TP.NETS[1:] + (("-0.5 d", lambda d: -0.5 * d), ("+0.05 d", lambda d: 0.05 * d)):
            for extra, rej, dt in ((dict(), (), 0.9), (dict(), (0, 3, 6), 0.9), (dict(), (), 0.25),
                                   (dict(v3_phi_pretest_piece="off"), (), 0.9),
                                   (dict(v3_phi_pretest_piece="off"), (), 0.25)):
                opts = dict(preset="g10p", substep_net="on", **extra)
                sa, sb = TP.Spy(), TP.Spy()
                TP.march(R3, opts, dt, reject=rej, net=TP.StubNet(), corr=corr, hook=sa)
                b = TP.march(M4, dict(opts, piece_floor_reads=v), dt, reject=rej, net=TP.StubNet(), corr=corr, hook=sb)
                s = b[0]
                bad, nnet, ndiff, nstop, first = [], 0, 0, 0, None
                fl_ok = float(s.floor_knobs["piece_floor"]) == G10P_FLOOR
                for i, e in enumerate(sb.ev):
                    if e.get("ev") != "pass":
                        continue
                    if e.get("kind") != "piece":
                        if any(k in e for k in R4.F3_REC):
                            bad.append(("full-step event carries f3", i))
                        continue
                    if e.get("phi_pre"):
                        if not (e["act"] == "stop" and e["test"] == e["phi_pre"] and not e["net_on"]):
                            bad.append(("pre", i))
                        continue
                    net_on = bool(e.get("net_on"))
                    nd = l2(e["d"])
                    nD = l2(e["D"]) if "D" in e else nd
                    if abs(nd - (e["nd_d"] if "nd_d" in e else e["nd"])) > 1e-12 * nd or abs(nD - e["nd"]) > 1e-12 * max(nD, 1e-300):
                        bad.append(("norm", i, nd, nD))
                    want = f3_hand(mode, w, nd, nD, e["nu"], e["q"], e["k"], net_on)
                    today = f3_hand("D", None, nd, nD, e["nu"], e["q"], e["k"], net_on)
                    if (e["act"], e["test"]) != want:
                        bad.append(("decision", i, e["k"], net_on, nd, nD, e["nu"], (e["act"], e["test"]), want))
                    if net_on:
                        nnet += 1
                        if e.get("f3_D_floor") != (nD <= G10P_FLOOR * e["nu"]) or \
                                e.get("f3_d_floor") != (nd <= G10P_FLOOR * e["nu"]) or e.get("f3_reads") != v:
                            bad.append(("f3 record", i))
                        if want[1] == "floor":
                            nstop += 1
                    if want != today:
                        ndiff += 1
                        first = i if first is None else first
                pre_ok = True
                if first is not None:
                    pre_ok, _w = TP.same_events(sa.ev[:first], strip(sb.ev[:first], R4.F3_REC))
                else:
                    pre_ok, _w = TP.same_events(sa.ev, strip(sb.ev, R4.F3_REC))
                tot[mode][0] += nnet
                tot[mode][1] += ndiff
                tot[mode][2] += nstop
                check("(9) %s net %s %s (reject %s, dt %s): %d net piece passes, %d decisions differ from today, %d net "
                      "floor stops; every piece decision = hand rule; RHEM3 stream before the first difference %s" % (
                          v, nm, extra, list(rej), dt, nnet, ndiff, nstop, bad[:2]),
                      fl_ok and not bad and pre_ok and s.f3cnt["n_net_floor_tests"] == nnet)
    check("(9) acting overall: d %s / d_within %s (net passes, differing decisions, net floor stops)" % (
        tot["d"], tot["d_within"]), all(t[0] > 0 and t[1] > 0 for t in tot.values()))


def main():
    zero()
    d2_off_identity()
    s1_tests()
    g1_tests()
    g3_tests()
    f3_tests()
    identity("1", lambda: {})
    identity("1b", lambda: dict(v3_piece_eref=None, v3_piece_F="q1mq", v3_piece_theta=0.5))
    identity("2", lambda: dict(v3_piece_eref=lambda info: None), expect_asked=True)

    # (3) e_piece = 0: thr 0, no theta stop; states / counters identical
    for rej, dt in RUNS:
        a = TP.march(R3, dict(preset="g10p"), dt, reject=rej)
        b = TP.march(M4, dict(preset="g10p", v3_piece_eref=lambda info: 0.0), dt, reject=rej)
        sa, sb = a[0], b[0]
        ok = (np.array_equal(np.asarray(a[1]["u"]), np.asarray(b[1]["u"])) and dict(sa.cnt.d) == dict(sb.cnt.d) and
              sa.led.totals_by_key() == sb.led.totals_by_key() and sa.v3cnt == sb.v3cnt and a[2].att == b[2].att and
              [[(e["k"], e["D"], e["test"]) for e in x.get("v3_passes", [])] for x in sa.piece_log] ==
              [[(e["k"], e["D"], e["test"]) for e in x.get("v3_passes", [])] for x in sb.piece_log])
        check("(3) e_piece = 0: identical states, counters, ledger, passes (reject %s, dt %s; %d pieces)" % (
            list(rej), dt, n_pieces(sb)), ok)
    acting()
    nf = sum(1 for _n, c in TP.OK if not c)
    print("\n%d checks, %d failed" % (len(TP.OK), nf))
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
