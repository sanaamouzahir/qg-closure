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


def main():
    zero()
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
