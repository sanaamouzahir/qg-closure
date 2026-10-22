"""1-D identity of the 3-D three-step scheme (integrators/scheme/rhem3.py) against the 1-D reference
HighOrderIntegration_18oct_v2 integrators/sanaa/rhem3.py (the SANAA-5 exact scheme), laptop CPU, numpy, no jax.

    python -B -I integrators/tests/test_rhem3_id1d.py            (or pytest; HOI_ROOT = the HighOrderIntegration folder
                                                                  of HighOrderIntegration_18oct_v2, default: the laptop path)
Design (the reduced configuration): the 3-D code is driven through its problem interface by a 1-D HOI equation
(xp = numpy, Euclidean dot / norm, Lmake(u) = the HOI conduction Jacobian as a dense matrix with exact dense shifted
solves (I - g dt L) w = v, complex g for the complex pole).  Both codes start from the SAME three history levels (the
HOI Radau reference at t0, t0 + h, t0 + 2 h) and take K steps at constant h with matching options:
  HOI   RHEM3(eq, backend DenseExact, solver 'hybrid', pred, L_at, stop_bound 'exact', picard_rate 0.9, E1 0.1,
        substep_fallback False, first_step 'estimate', pass_trace)
  3-D   RHEM3(prob, pred, L_at, stop_bound 'exact', picard_rate 0.9, fallback 'measured', newton_switch False,
        first 'estimate', cap_action 'accept', check_admissible False, trace)  = the 1-D rules
Asserted, per step: |u_3d - u_1d| / |u_1d| <= TOL (1e-12: rounding only -- the 1-D dense back-end forms E(hL)^-1 as one
matrix, the 3-D code applies it as two partial-fraction shifted solves) and the identical pass trace (mode, number of
passes, refreshes) with the rates and update norms equal to rounding:
|d nd| / |u| and |d rate| nd / |u| <= TOL (an update of size nd carries an absolute rounding error ~ eps |u|).  test_mutation_detected: a relative change of 1e-9
of one weight of the 3-D code (EW1[0]) must break the state identity (the test is not vacuous; a 1-ulp change is below the
rounding tolerance of a non-bitwise comparison, so the mutation size is chosen as the smallest that the tolerance can see).
Cells: F3 Burgers-conduction (J - L = the convection part: several passes per step) with pred rational / quintic and
L_at pred / iterate; F1 heater (non-autonomous, f_t enters) with pred rational, L_at pred.
test_jax_variant: the same with jax.numpy arrays on the 3-D side (skipped without jax; run by tests/gpu/rhem3_3d.slurm).
"""
import math
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SIROOT = os.path.dirname(os.path.dirname(HERE))
if SIROOT not in sys.path:
    sys.path.insert(0, SIROOT)
HOI_DEFAULT = r"C:\Users\mouza\Downloads\qg-closure\HighOrderIntegration_18oct_v2\HighOrderIntegration"
TOL = 1e-12
K = 10


def hoi_root():
    r = os.environ.get("HOI_ROOT", HOI_DEFAULT)
    return r if os.path.isdir(os.path.join(r, "HighOrderIntegration", "integrators", "sanaa")) else None


class SkipTest(Exception):
    pass


def _skip(msg):
    if __name__ != "__main__" and "pytest" in sys.modules:
        import pytest
        pytest.skip(msg)
    raise SkipTest(msg)


def _hoi():
    r = hoi_root()
    if r is None:
        _skip("HOI 1-D package not found (set HOI_ROOT)")
    if r not in sys.path:
        sys.path.insert(0, r)
    from HighOrderIntegration.integrators.sanaa.rhem3 import RHEM3 as H3
    from HighOrderIntegration.integrators.linear.solvers import DenseExact
    from HighOrderIntegration.equations import FAMILIES
    from HighOrderIntegration.equations.banded_operator import as_dense
    return H3, DenseExact, FAMILIES, as_dense


class Prob1D:
    """a HOI 1-D equation through the 3-D problem interface (numpy or jax.numpy arrays on the scheme side)"""

    def __init__(self, eq, as_dense, xp=np):
        self.eq, self.as_dense, self.xp = eq, as_dense, xp
        self.solves = []

    def _np(self, a):
        return np.asarray(a)

    def f(self, u, t):
        return self.xp.asarray(self.eq.f(self._np(u), t))

    def jvp(self, u, v, t=None):
        return self.xp.asarray(self.eq.jvp(self._np(u), self._np(v), t))

    def hvp(self, u, v, w, t=None):
        e = 1e-7 * (1.0 + float(np.linalg.norm(self._np(u)))) / max(float(np.linalg.norm(self._np(v))), 1e-300)
        return (self.jvp(u + e * v, w, t) - self.jvp(u, w, t)) / e

    def ft(self, u, t):
        return self.xp.asarray(self.eq.ft(self._np(u), t))

    def dot(self, a, b):
        return float(np.dot(np.real(self._np(a)), np.real(self._np(b))))

    def norm(self, a):
        return float(np.linalg.norm(self._np(a)))

    def admissible(self, u):
        return bool(self.eq.admissible(self._np(u)))

    def Lmake(self, u):
        return _L1(self, np.asarray(self.as_dense(self.eq.L(self._np(u)))))


class _L1:
    def __init__(self, p, A):
        self.p, self.A = p, A

    def apply(self, v):
        return self.p.xp.asarray(self.A @ np.asarray(v))

    def solve(self, g, v, dt, cycles=None):
        v = np.asarray(v)
        M = np.eye(self.A.shape[0]) - (g * dt) * self.A
        w = np.linalg.solve(M, v.astype(complex) if (np.iscomplexobj(M) or np.iscomplexobj(v)) else v)
        self.p.solves.append({"g": "c" if isinstance(g, complex) else "r", "vcycles": 0, "fixed": False})
        return self.p.xp.asarray(w), None


CELLS = [
    ("F3", dict(M=32, case="smooth", mean=1.4, amp=0.45, kappa0=0.15, n_exp=3.0), 0.04, "rational", "pred"),
    ("F3", dict(M=32, case="smooth", mean=1.4, amp=0.45, kappa0=0.15, n_exp=3.0), 0.04, "quintic", "pred"),
    ("F3", dict(M=32, case="smooth", mean=1.4, amp=0.45, kappa0=0.15, n_exp=3.0), 0.04, "rational", "iterate"),
    ("F3", dict(M=32, case="smooth", mean=1.4, amp=0.45, kappa0=0.15, n_exp=3.0), 0.04, "quintic", "iterate"),
    ("F1", dict(M=32, S=45.0, tau=0.045, width=0.42, kappa0=0.95, n_exp=1.0), 0.004, "rational", "pred"),
]


def run_hoi(H3, DenseExact, eq, hist, h, pred, L_at, k=K):
    tr = []
    s = H3(eq, backend=DenseExact, solver="hybrid", pred=pred, L_at=L_at, stop_bound="exact", picard_rate=0.9,
           E1=0.1, substep_fallback=False, first_step="estimate", pass_trace=tr)
    s.hist = list(hist)
    s.dt = h
    t = hist[-1][0]
    us = []
    for _ in range(k):
        u = s.step(t, h)
        t = t + h
        s.hist.append((t, u))
        s.hist = s.hist[-3:]
        us.append(np.array(u))
    return us, tr


def run_3d(eq, as_dense, hist, h, pred, L_at, k=K, xp=np, mutate=None):
    from integrators.scheme import rhem3 as P3
    old = None
    if mutate is not None:
        old = P3.HEM3["EW1"][0]
        P3.HEM3["EW1"][0] = old * (1.0 + mutate)
    try:
        prob = Prob1D(eq, as_dense, xp=xp)
        tr = []
        sch = P3.RHEM3(prob, pred=pred, L_at=L_at, stop_bound="exact", picard_rate=0.9, fallback="measured",
                       newton_switch=False, first="estimate", cap_action="accept", check_admissible=False, trace=tr)
        (t0, u0), (t1, u1), (t2, u2) = hist
        S, _ = sch.exact_history(xp.asarray(u0), xp.asarray(u1), xp.asarray(u2), t0, h)
        us, recs = [], []
        for _ in range(k):
            S, rec = sch.step(S, h, tight=False)
            us.append(np.asarray(S["u"]))
            recs.append(rec)
        return us, tr, recs, sch
    finally:
        if old is not None:
            P3.HEM3["EW1"][0] = old


def _history(eq, h, t0=0.0):
    return [(t0 + k * h, np.array(eq.ref_at(t0 + k * h))) for k in range(3)]


def compare(us_a, tr_a, us_b, tr_b):
    """(max relative state difference, trace identical?, max rel difference of the rates / norms)"""
    dmax = max(float(np.linalg.norm(a - b) / np.linalg.norm(a)) for a, b in zip(us_a, us_b))
    same = len(tr_a) == len(tr_b) and all(x[1] == y[1] and x[2] == y[2] and x[6] == y[6] for x, y in zip(tr_a, tr_b))
    # rounding-scaled: an update norm nd carries an absolute rounding error ~ eps |u| (cond), so a rate nd_k / nd_{k-1}
    # has relative error ~ eps |u| / nd: compare |d nd| / |u| and |d rate| nd / |u| (both must be at rounding level)
    us = max(float(np.linalg.norm(a)) for a in us_a)
    rmax = 0.0
    for x, y in zip(tr_a, tr_b):
        rmax = max(rmax, abs(x[4] - y[4]) / us, abs(x[3] - y[3]) * x[4] / us)
    return dmax, same, rmax


def _cell(fam, kw, h, pred, L_at, xp=np):
    H3, DE, FAM, as_dense = _hoi()
    eq = FAM[fam](**kw)
    hist = _history(eq, h)
    ua, ta = run_hoi(H3, DE, eq, hist, h, pred, L_at)
    ub, tb, recs, sch = run_3d(eq, as_dense, hist, h, pred, L_at, xp=xp)
    d, same, r = compare(ua, ta, ub, tb)
    npass = [sum(1 for x in ta if abs(x[0] - (hist[-1][0] + j * h)) < 1e-12 * max(1.0, abs(hist[-1][0])) + 1e-15)
             for j in range(K)]
    return d, same, r, len(ta), npass, recs, sch


def test_step_identity():
    out = []
    for fam, kw, h, pred, L_at in CELLS:
        d, same, r, ntot, npass, recs, sch = _cell(fam, kw, h, pred, L_at)
        out.append((fam, pred, L_at, h, d, same, r, ntot, npass))
        print("%s pred=%-8s L_at=%-7s h=%g  max rel |du| %.3e  trace identical %s  rates/norms (rounding-scaled) %.2e  passes %d %s"
              % (fam, pred, L_at, h, d, same, r, ntot, npass))
        assert same, ("pass trace differs", fam, pred, L_at)
        assert d <= TOL, ("state differs beyond rounding", fam, pred, L_at, d)
        assert r <= TOL, ("rates / update norms differ beyond rounding", fam, pred, L_at, r)
        assert ntot > K, ("vacuous cell: one pass per step everywhere", fam, pred, L_at, ntot)
    return out


def test_ledger_consistency():
    """ledger totals agree with the scheme counters (two independent tallies of the same calls)"""
    fam, kw, h, pred, L_at = CELLS[0]
    H3, DE, FAM, as_dense = _hoi()
    eq = FAM[fam](**kw)
    hist = _history(eq, h)
    _, _, recs, sch = run_3d(eq, as_dense, hist, h, pred, L_at, k=4)
    tot = sch.led.totals_by_key()
    c = sch.cnt.d
    assert tot.get("f", 0) == c["n_f"], (tot.get("f"), c["n_f"])
    assert tot.get("jv", 0) == c["n_J"] - c["n_H"], (tot.get("jv"), c["n_J"])
    assert tot.get("L_apply", 0) == c["n_L"], (tot.get("L_apply"), c["n_L"])
    assert tot.get("solve_r", 0) == c["n_S_real"] and tot.get("solve_c", 0) == c["n_S_cplx"], tot
    assert c["n_S_real"] == c["n_S_cplx"] == c["n_actions"], c          # one real + one complex solve per action
    assert tot.get("L_form[3d]", 0) == c["n_Lform"], (tot.get("L_form[3d]"), c["n_Lform"])
    print("ledger == counters: f %d, jv %d, L_apply %d, solves %d + %d, L forms %d"
          % (c["n_f"], tot.get("jv", 0), c["n_L"], c["n_S_real"], c["n_S_cplx"], c["n_Lform"]))


def test_mutation_detected():
    fam, kw, h, pred, L_at = CELLS[0]
    H3, DE, FAM, as_dense = _hoi()
    eq = FAM[fam](**kw)
    hist = _history(eq, h)
    ua, ta = run_hoi(H3, DE, eq, hist, h, pred, L_at)
    ub, tb, _, _ = run_3d(eq, as_dense, hist, h, pred, L_at, mutate=1e-9)
    d, same, r = compare(ua, ta, ub, tb)
    print("mutation EW1[0] * (1 + 1e-9): max rel |du| %.3e (tolerance %.0e)" % (d, TOL))
    assert d > TOL, ("a 1e-9 weight mutation was not detected: the identity test is vacuous", d)


def test_jax_variant():
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
    except ImportError:
        _skip("jax not installed (ORCD GPU job runs this)")
    fam, kw, h, pred, L_at = CELLS[1]
    d, same, r, ntot, npass, recs, sch = _cell(fam, kw, h, pred, L_at, xp=jnp)
    print("jax arrays: max rel |du| %.3e trace identical %s retraces %s" % (d, same, sch.retrace.retraced()))
    assert same and d <= 1e-11, (d, same)
    assert not sch.retrace.retraced(), sch.retrace.traces


RULES1D_CELLS = [   # (family, kwargs, h, pass_tight): a plain cell, the slow-rate L refresh, sub-step fallbacks, tight
    ("F3", dict(M=32, case="smooth", mean=1.4, amp=0.45, kappa0=0.15, n_exp=3.0), 0.04, None),
    ("F3", dict(M=32, case="smooth", mean=1.4, amp=0.45, kappa0=0.15, n_exp=3.0), 0.3, None),
    ("F3", dict(M=32, case="steep", mean=1.15, amp=0.85, steep=2.8, kappa0=0.25, n_exp=1.0), 0.3, None),
    ("F3", dict(M=32, case="smooth", mean=1.4, amp=0.45, kappa0=0.15, n_exp=3.0), 0.1, 1e-12),
    # the REJECTED REGIME: every step redone by sub-steps (6 of 6), with sub-step halvings (n_starthalve 11)
    ("F3", dict(M=32, case="steep", mean=1.15, amp=0.85, steep=2.8, kappa0=0.25, n_exp=1.0), 1.0, None),
]


class PoisonEq:
    """the same 1-D equation, but f is non-finite for t > t_bad: from that time on every solve fails, so the step falls
    back to sub-steps, every sub-step halves 4 times and still fails, and the RUN fails (the 1-D rule) -- identically in
    both codes (they evaluate the same eq.f).  Every other attribute is the wrapped equation's."""

    def __init__(self, eq, t_bad):
        self._eq, self._tb = eq, float(t_bad)

    def __getattr__(self, k):
        return getattr(self._eq, k)

    def f(self, u, t, *a, **kw):
        r = np.asarray(self._eq.f(u, t, *a, **kw))
        return r * np.nan if float(t) > self._tb else r


def _steps_until_fail(stepper, k):
    """run k steps; (states before the failure, index of the failing step or None, exception text)"""
    us = []
    for j in range(k):
        try:
            us.append(stepper())
        except Exception as ex:                                   # noqa: BLE001  (the run fails)
            return us, j, "%s: %s" % (type(ex).__name__, str(ex)[:160])
    return us, None, ""


def test_rules1d_refresh_and_start_cost(k=6):
    """the ledger components of C_adj = Cmeas - C_start - C_refresh (rules '1d', Sanaa 22 Oct; the 1-D definition, HOI
    benchmark/main_plots_v3_adjusted.py): every slow-pass refresh of an ACCEPTED main step charges its redundant work (L
    formed again + the E^-1 set-up + r, one G(u), dup and its norm) to the sticky component 'refresh' -- exactly one
    L_form and one f per refresh; a rejected attempt's refreshes move to 'refresh_rejected' (not deducted); the whole
    start ramp, its solves included, is 'start'.  The data-lane cells never refresh in an accepted step (their refreshes
    are all in attempts that fall back), so the accepted case uses picard_rate 0.35 (3-D side only: a counting test)."""
    from integrators.scheme import rhem3 as P3
    from integrators.tools import cost3d as CO
    H3, DE, FAM, as_dense = _hoi()

    def run(h, **kw):
        eq = FAM["F4"](M=32)
        sch = P3.RHEM3(Prob1D(eq, as_dense), rules="1d", **kw)
        S, _ = sch.start_ramp1d(np.array(eq.u0()), 0.0, h)
        n_acc = 0
        for _ in range(k):
            S, rec = sch.step(S, h)
            n_acc += len(rec.get("Lrefresh_at") or [])
        byc = sch.led.totals_by_comp()
        prices = {kk: 1e-3 for dd in byc.values() for kk in dd}
        c = CO.price({(cc, kk): n for cc, dd in byc.items() for kk, n in dd.items()}, prices)
        return n_acc, byc, c, sch
    n_acc, byc, c, sch = run(0.1, picard_rate=0.35)
    ref, start = byc.get("refresh", {}), byc.get("start", {})
    lf_ref = sum(v for kk, v in ref.items() if kk.startswith("L_form"))
    assert n_acc > 0 and lf_ref == n_acc and ref.get("f", 0) == n_acc, (n_acc, lf_ref, ref)
    assert ref.get("solve_r", 0) > 0 and ref.get("solve_c", 0) > 0, ref     # the redone G(u)'s E^-1 action is in it
    assert start.get("solve_r", 0) > 0 and start.get("f", 0) > 0, start       # the start's solves are in 'start'
    assert c["C_refresh"] > 0 and c["C_start"] > 0 and c["C_adj"] < c["Cmeas"], c
    assert abs(c["C_adj"] - (c["Cmeas"] - c["C_start"] - c["C_refresh"])) < 1e-9 * c["Cmeas"]
    assert abs(c["T_adj"] - (c["T_model"] - c["T_start"] - c["T_refresh"])) < 1e-12 * c["T_model"]
    print("accepted-step refreshes: %d; L_form[refresh] %d, f[refresh] %d; unit prices: Cmeas %.0f, C_start %.0f, "
          "C_refresh %.0f, C_adj %.0f" % (n_acc, lf_ref, ref.get("f", 0), c["Cmeas"], c["C_start"], c["C_refresh"],
                                         c["C_adj"]))
    n2, byc2, c2, sch2 = run(0.2)                     # every step falls back: its refreshes are rejected-attempt work
    assert sch2.cnt.d["n_subfb"] > 0 and n2 == 0 and not any((byc2.get("refresh") or {}).values()), byc2
    assert byc2.get("refresh_rejected"), byc2
    assert c2["C_refresh"] == 0 and abs(c2["C_adj"] - (c2["Cmeas"] - c2["C_start"])) < 1e-9 * c2["Cmeas"]
    print("all steps redone (%d sub-step fallbacks): refresh {} , refresh_rejected L_form %d -> C_refresh 0"
          % (sch2.cnt.d["n_subfb"], sum(v for kk, v in byc2["refresh_rejected"].items() if kk.startswith("L_form"))))
    return c


def test_rules1d_constants():
    """rules '1d': start tolerance 1e-7 as the 1-D start_tol default (HOI rhem2.py:206 opts.get('start_tol', 1e-7)), at
    most 3 start refreshes, no Newton anywhere (newton_switch False, estimate first step, no tight Newton step)"""
    from integrators.scheme import rhem3 as P3
    assert P3.START_TOL_1D == 1e-7 and P3.START_MAX_REFRESH_1D == 3
    o = dict(P3.OPTIONS, **P3.RULES_1D)
    assert o["newton_switch"] is False and o["first"] == "estimate" and o["rules"] == "1d", o
    print("rules 1d constants: start_tol %g, start refreshes <= %d, newton_switch %s, first %s"
          % (P3.START_TOL_1D, P3.START_MAX_REFRESH_1D, o["newton_switch"], o["first"]))


def test_rules1d_run_failure(k=5, h=0.04):
    """a fallback that still fails after 4 halvings fails the RUN in both codes, at the same step, with the same states
    before it and the same counters (sub-step fallbacks, sub-step halvings); march3 under rules '1d' then reports
    status 'failed_run' with the reason and does NOT halve dt"""
    from integrators.scheme import rhem3 as P3, march3 as M3
    H3, DE, FAM, as_dense = _hoi()
    base = FAM["F3"](M=32, case="smooth", mean=1.4, amp=0.45, kappa0=0.15, n_exp=3.0)
    t_bad = 3 * h + 2 * h + 1e-9 * h                 # start levels t0 + h, 2h, 3h; steps to 4h, 5h fine; 6h poisoned
    eq = PoisonEq(base, t_bad)
    u0 = np.array(base.u0())
    s = H3(eq, backend=DE, solver="hybrid", picard_rate=0.9, stop_bound="exact")
    s.hist = s.practical_start(0.0, u0, h)
    s.dt = h
    st = {"t": s.hist[-1][0]}

    def hoi_step():
        u = s.step(st["t"], h)
        if not np.all(np.isfinite(u)):                # 1-D advance (base.py:246): a non-finite step result fails the run
            raise RuntimeError("non-finite step result")
        st["t"] += h
        s.hist.append((st["t"], u))
        s.hist = s.hist[-3:]
        return np.array(u)
    ua, ja, ea = _steps_until_fail(hoi_step, k)
    sch = P3.RHEM3(Prob1D(eq, as_dense), rules="1d")
    S0, _ = sch.start_ramp1d(u0, 0.0, h)
    box = {"S": S0}

    def port_step():
        box["S"], _rec = sch.step(box["S"], h)
        return np.asarray(box["S"]["u"])
    ub, jb, eb = _steps_until_fail(port_step, k)
    ca = {"nsubfb": s.c.nsubfb, "nstarthalve": s.c.nstarthalve}
    cb = {"nsubfb": sch.cnt.d["n_subfb"], "nstarthalve": sch.cnt.d["n_starthalve"]}
    d = max([float(np.linalg.norm(a - b) / np.linalg.norm(a)) for a, b in zip(ua, ub)] or [0.0])
    print("run failure: 1-D fails at step %s (%s); 3-D fails at step %s (%s); states before %.2e; counters 1-D %s / 3-D %s"
          % (ja, ea[:70], jb, eb[:70], d, ca, cb))
    assert ja is not None and ja == jb == 2, (ja, jb)
    assert len(ua) == len(ub) and d <= 1e-11 and ca == cb, (d, ca, cb)
    sch2 = P3.RHEM3(Prob1D(eq, as_dense), rules="1d")
    res = M3.march(sch2, u0, 0.0, h, (3 + k) * h, start="ramp1d")
    assert res["status"] == "failed_run" and res["fail_reason"] and not res["halvings"] and res["dt_final"] == h, res
    assert abs(res["t"] - 5 * h) < 1e-12, res["t"]
    print("march3 rules '1d': status %s at t = %.3g (no halving): %s" % (res["status"], res["t"], res["fail_reason"][:90]))
    return ja


def _hoi_data_lane(H3, DE, eq, u0, h, k, tight):
    """the 1-D data-lane scheme: REGISTRY['rHEM3'] (solver 'hybrid') + BASE_OPTS (picard_rate 0.9, stop_bound 'exact'),
    practical start 'ramp' (advance(start='ramp') protocol), record_passes + pass_tight when tight"""
    tr, prec = [], []
    kw = dict(solver="hybrid", picard_rate=0.9, stop_bound="exact", pass_trace=tr)
    if tight is not None:
        kw.update(record_passes=prec, pass_tight=tight)
    s = H3(eq, backend=DE, **kw)
    s.hist = s.practical_start(0.0, u0, h)
    s.dt = h
    levels = [np.array(v) for _, v in s.hist]
    t = s.hist[-1][0]
    us = []
    for _ in range(k):
        u = s.step(t, h)
        t = t + h
        s.hist.append((t, u))
        s.hist = s.hist[-3:]
        us.append(np.array(u))
    c = s.c
    return levels, us, tr, {"nsubfb": c.nsubfb, "nLrefresh": c.nLrefresh, "nswitch": c.nswitch,
                            "nstarthalve": c.nstarthalve, "nfirstnewton": c.nfirstnewton}, prec


def _port_rules1d(eq, as_dense, u0, h, k, tight):
    from integrators.scheme import rhem3 as P3
    tr, prec = [], []
    kw = dict(rules="1d", trace=tr)
    if tight is not None:
        kw.update(record_passes=prec, pass_tight=tight)
    sch = P3.RHEM3(Prob1D(eq, as_dense), **kw)
    S, _ = sch.start_ramp1d(u0, 0.0, h)
    levels = [np.asarray(S[k_]) for k_ in ("uq", "um", "u")]
    us = []
    for _ in range(k):
        S, rec = sch.step(S, h)
        us.append(np.asarray(S["u"]))
    c = sch.cnt.d
    return levels, us, tr, {"nsubfb": c["n_subfb"], "nLrefresh": c["n_Lrefresh"], "nswitch": c["n_switch"],
                            "nstarthalve": c["n_starthalve"], "nfirstnewton": 0}, prec


def test_rules1d_identity(k=6):
    """the 3-D code in rules='1d' (start 'ramp1d') against the 1-D data-lane scheme from the same u0: start levels, every
    step state, the pass trace (mode, pass index, refreshes; rates / norms rounding-scaled) and the counters (sub-step
    fallbacks, L refreshes, start halvings; Newton switches 0 on both sides)"""
    H3, DE, FAM, as_dense = _hoi()
    out = []
    for fam, kw, h, tight in RULES1D_CELLS:
        eq = FAM[fam](**kw)
        u0 = np.array(eq.u0())
        la, ua, ta, ca, pa = _hoi_data_lane(H3, DE, eq, u0, h, k, tight)
        lb, ub, tb, cb, pb = _port_rules1d(eq, as_dense, u0, h, k, tight)
        dl = max(float(np.linalg.norm(a - b) / np.linalg.norm(a)) for a, b in zip(la, lb))
        d, same, r = compare(ua, ta, ub, tb)
        print("rules 1d %s %s h=%g tight=%s: start levels %.2e, steps %.2e, trace identical %s (%d passes), "
              "rates/norms %.1e, counters 1-D %s / 3-D %s, pass records %d / %d"
              % (fam, kw.get("case"), h, tight, dl, d, same, len(ta), r, ca, cb, len(pa), len(pb)))
        assert dl <= TOL and d <= 1e-11, (fam, kw.get("case"), h, dl, d)
        assert same and r <= 1e-11, (fam, h, same, r)
        assert ca == cb and ca["nswitch"] == 0 and ca["nfirstnewton"] == 0, (ca, cb)
        assert len(pa) == len(pb), (len(pa), len(pb))
        out.append((h, ca))
    assert any(c["nsubfb"] > 0 for _, c in out), "no cell exercised the sub-step fallback"
    return out


def test_production_rules_1d():
    """the 3-D production configuration (defaults: start half2 by the two-step package, one tight two-step step, tight
    first three-step step, L at the predictor, 'predicted' Newton switch, exact stop bound) on the 1-D problem: the march
    completes without halving, and the observed order between h and h/2 against the Radau reference is >= 4.5"""
    from integrators.scheme import rhem3 as P3, march3 as M3
    H3, DE, FAM, as_dense = _hoi()
    fam, kw = CELLS[0][0], CELLS[0][1]
    eq = FAM[fam](**kw)
    T = 0.48
    uT = np.array(eq.ref_at(T))
    errs = []
    for h in (0.04, 0.02):
        prob = Prob1D(eq, as_dense)
        sch = P3.RHEM3(prob)
        res = M3.march(sch, np.array(eq.u0()), 0.0, h, T)
        assert res["status"] == "ok", (res["status"], res["halvings"])
        assert abs(res["t"] - T) < 1e-9, res["t"]
        errs.append(float(np.linalg.norm(res["u"] - uT) / np.linalg.norm(uT)))
        kinds = [r.get("kind") for r in res["records"]]
        assert kinds.count("three_step") >= 3 and "two_step" in kinds and "start_one_step" in kinds, kinds
        tight = [r for r in res["records"] if r.get("kind") == "three_step" and r.get("tight")]
        assert len(tight) == 1, len(tight)
    p = math.log(errs[0] / errs[1]) / math.log(2.0)
    print("production rules on the 1-D problem: rel err at T %.3e (h) %.3e (h/2), observed order %.2f" % (errs[0], errs[1], p))
    assert p >= 4.5, (errs, p)


if __name__ == "__main__":
    test_step_identity()
    test_ledger_consistency()
    test_mutation_detected()
    test_production_rules_1d()
    test_rules1d_identity()
    test_rules1d_constants()
    test_rules1d_refresh_and_start_cost()
    test_rules1d_run_failure()
    try:
        test_jax_variant()
    except SkipTest as ex:
        print("SKIP test_jax_variant:", ex)
    print("ALL PASS")
