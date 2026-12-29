"""test_s8_decisions.py -- the 28 Dec decisions (s8_decisions_20261228) on the 24-point numpy toy.  CPU, numpy only.
    python -B test_s8_decisions.py
(1) the lock's tol_p is 3e-10 (g10p piece_floor); herm_tol_opts() sets tol_p = 1e-7 and changes nothing else in the
    floor knobs (full step newton_tol 3e-10, start_tol 3e-10 = the ramp's 'tol in place of tol_p');
(2) the new HERM (switch on, Section 7.4 rule) at tol_p = 1e-7: T_k = 1e-7 (1 + |u^(0)|) / min(1, q_k);
(3) Adams-Pade default = variant (i) = Pade(3, 4), four poles = two complex pairs; lambda0 fixed 4.72 / 7.08."""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_s8_herm as TH  # noqa: E402  (paths, toy, factory)
import s8_decisions_20261228 as DEC  # noqa: E402
import s8_herm31new as NH  # noqa: E402
import s8_coef as K  # noqa: E402
import numpy as np  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402

check, FAILS = TH.check, TH.FAILS


def tolerances():
    TB = __import__("test_bn")
    o = dict(TH.R3.RULES_G7, warm_start="off", fallback_schedule="halves", substep_net="off", preset="g10p")
    a = HL.make(TB.ToyProb(), HL.FLAGS_LOCK6, **o)
    b = HL.make(TB.ToyProb(), HL.FLAGS_LOCK6, **dict(o, **DEC.herm_tol_opts()))
    fa, fb = dict(a.floor_knobs), dict(b.floor_knobs)
    check("(1) lock tol_p (piece_floor) = %g = 3e-10" % fa["piece_floor"], fa["piece_floor"] == DEC.TOL_P_LOCKED)
    check("(1) decisions: tol_p = %g; full step newton_tol %g / %g; start_tol %g / %g" % (
        fb["piece_floor"], a.o["newton_tol"], b.o["newton_tol"], fa["start_tol"], fb["start_tol"]),
        fb["piece_floor"] == 1e-7 and a.o["newton_tol"] == b.o["newton_tol"] == DEC.TOL_FULL and
        fa["start_tol"] == fb["start_tol"] == 3e-10)
    diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
    check("(1) only piece_floor differs in the floor knobs: %s" % diff, diff == ["piece_floor"])
    check("(1) herm_tol_opts(locked=True) = {}", DEC.herm_tol_opts(True) == {})


def new_herm_at_tolp():
    class F(object):
        def __new__(cls, prob, **o):
            s = HL.make(prob, HL.FLAGS_LOCK6, **dict(o, **DEC.herm_tol_opts()))
            NH.install_piece_exit(s, on=True)
            F.last = s
            return s
    import types
    m = types.SimpleNamespace(RHEM3=F, RULES_G7=TH.R3.RULES_G7, StepFail=TH.R3.StepFail)
    TH.TP.march(m, TH.G10P, 0.9, reject=(1,))
    s = F.last
    rows = s.s8_piece_log
    ok = bool(rows) and all(abs(r["T"] - 1e-7 * r["nu"] / min(1.0, r["q"])) <= 1e-22 and r["tol_p"] == 1e-7
                            for r in rows)
    sp = s.s8_piece
    check("(2) new HERM (Section 7.4 rule) at tol_p 1e-7: %d stops, %d exit tests, %d rejects, %d q > 0.98 failures; "
          "T_k = 1e-7 nu / min(1, q) on every row" % (sp["stops"], sp["exit_tests"], sp["exit_rejects"],
                                                       sp["fail_q098"]), ok and sp["rule"] == "sec74")


def methods():
    mu, nu = K.AP_VARIANTS["i"](5)
    P, Q, _ = K.adams_pade(5, mu, nu)
    P0, Q0 = K.pade(3, 4)
    r = np.roots([float(c) for c in reversed(Q)])
    ncx = sum(1 for z in r if abs(z.imag) > 1e-8)
    check("(3) Adams-Pade default %s = variant (i) = Pade(%d,%d) = K.pade(3,4); poles %s (%d complex = 2 pairs)" % (
        DEC.ADAMS_PADE_DEFAULT, mu, nu, np.round(r, 4).tolist(), ncx),
        DEC.ADAMS_PADE_DEFAULT == "AdamsPade5_i" and (mu, nu) == (3, 4) and list(map(str, P)) == list(map(str, P0))
        and list(map(str, Q)) == list(map(str, Q0)) and ncx == 4)
    check("(3) lambda0 fixed: d=3 4.72, d=2 7.08 = 1.5 x 4.72", DEC.LAMBDA0_FIXED == {3: 4.72, 2: 7.08} and
          abs(DEC.LAMBDA0_FIXED[2] - 1.5 * DEC.LAMBDA0_FIXED[3]) < 1e-12)


if __name__ == "__main__":
    tolerances()
    new_herm_at_tolp()
    methods()
    print("FAILS: %s" % FAILS if FAILS else "all OK")
    sys.exit(1 if FAILS else 0)
