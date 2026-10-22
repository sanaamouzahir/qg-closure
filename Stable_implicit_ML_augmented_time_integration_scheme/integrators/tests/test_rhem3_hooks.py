"""The ML / data hooks of the three-step scheme (integrators/scheme/rhem3.py), laptop numpy, no jax, 1-D HOI problem
(the Prob1D wrapper of test_rhem3_id1d.py).  Stub feature builders and stub nets (numpy) stand in for ml3d's:

  test_zero_pass_net_is_identity   a pass net that outputs 0 (secant rate rules on) gives the same states and pass trace as
                                   no net (the secant rate of an uncorrected pass equals the measured ratio)
  test_est_net_bounded             a learned estimate never exceeds the bound e_bound (e = e_bound 10^min(0, net))
  test_records_and_tight           record / record_passes carry every 1-D key (PASS_KEYS, RECORD_KEYS), pass_tight runs the
                                   loop to the fixed point (ustar_res <= tol), and a StepFail drops the attempt's records
"""
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_rhem3_id1d as T  # noqa: E402

PASS_KEYS = ('t', 'k', 'u', 'dup', 'dup_prev', 'rate', 'delta', 'corr', 'scale', 'bound', 'thr', 'refreshed', 't_pass',
             'h', 't_step', 'ustar', 'un', 'kappa', 'dx', 'npass', 'e_prev', 'vel', 'crate_start', 'q_in')
RECORD_KEYS = ('h', 't', 'un', 'um', 'uq', 'fn', 'fm', 'fq', 'uP', 'u1', 'alpha', 'e_sharp', 'e_bound', 'kappa', 'upp', 'dx',
               'ncorr', 'Jf1')


class StubF3:
    """stand-in for ml3d.features3d (same call signatures, 1-D arrays)"""
    @staticmethod
    def pass_channels(dup, dup_prev, u, un, kappa, speed, h, dx, consts=None, rate=1.0, xp=np):
        sd = max(float(np.abs(dup).max()), 1e-300)
        q = max(float(rate), 1e-3)
        x = np.stack([dup / sd, np.zeros_like(dup) if dup_prev is None else dup_prev / sd])
        return x, np.zeros(4), np.array([q * sd])

    @staticmethod
    def est_features(alpha, h, kappa, dx, w, ewom=0.3, xp=np):
        eb = ewom * h * float(np.linalg.norm(alpha))
        return np.zeros(9), eb, eb


class ZeroNet:
    def __init__(self, kind, name):
        self.meta = {"name": name, "kind": kind, "macs_per_point": 4, "macs": 9 * 16 + 16 * 16 + 16, "mu": [0.0] * 9,
                     "sd": [1.0] * 9, "consts": None}

    def infer(self, x, c=None):
        if self.meta["kind"] == "N3":
            return -0.5                                   # 10^-0.5 e_bound
        return np.zeros(x.shape[1:])


class Fields1D:
    def __init__(self, eq):
        self.eq, self.dx, self.w = eq, eq.dx, None

    def kappa(self, u):
        return self.eq.diffusivity(np.asarray(u))

    def speed(self, u):
        return np.abs(np.asarray(u))


def _setup(k=6):
    from integrators.scheme import rhem3 as P3
    H3, DE, FAM, as_dense = T._hoi()
    fam, kw, h = T.CELLS[0][:3]
    eq = FAM[fam](**kw)
    hist = T._history(eq, h)
    return P3, eq, as_dense, hist, h


def _run(P3, eq, as_dense, hist, h, k=6, **kw):
    tr = []
    sch = P3.RHEM3(T.Prob1D(eq, as_dense), trace=tr, **kw)
    (t0, u0), (t1, u1), (t2, u2) = hist
    S, _ = sch.exact_history(u0, u1, u2, t0, h)
    us = []
    sch.recs = []
    for _ in range(k):
        S, rec = sch.step(S, h)
        us.append(np.asarray(S["u"]))
        sch.recs.append(rec)
    return us, tr, sch


def test_zero_pass_net_is_identity():
    P3, eq, as_dense, hist, h = _setup()
    P3._F3[0] = StubF3
    try:
        opts = dict(fallback="measured", first="estimate", L_at="pred")
        ua, ta, _ = _run(P3, eq, as_dense, hist, h, **opts)
        ub, tb, sch = _run(P3, eq, as_dense, hist, h, pass_net=ZeroNet("N2", "zero_n2"), fields=Fields1D(eq), **opts)
    finally:
        P3._F3[0] = None
    d = max(float(np.linalg.norm(a - b) / np.linalg.norm(a)) for a, b in zip(ua, ub))
    same = [x[1:3] for x in ta] == [x[1:3] for x in tb]
    tot = sch.led.totals_by_key()
    print("zero pass net: max rel |du| %.2e, trace identical %s, nn calls %d, n_MAC %d"
          % (d, same, tot.get("nn[zero_n2]", 0), sch.cnt.d["n_MAC"]))
    assert same and d <= 1e-14, (d, same)
    assert tot.get("nn[zero_n2]", 0) == sch.cnt.d["n_NN"] == sum(1 for x in tb if x[2] == "picard")


def test_est_net_bounded():
    P3, eq, as_dense, hist, h = _setup()
    P3._F3[0] = StubF3
    try:
        us, tr, sch = _run(P3, eq, as_dense, hist, h, est="ml", est_net=ZeroNet("N3", "est_stub"), fields=Fields1D(eq),
                           est_check=2, fallback="measured", first="estimate")
    finally:
        P3._F3[0] = None
    assert len(sch.e_check) == 3, sch.e_check
    for r in sch.recs:
        assert abs(r["e_est"] - r["e_bound"] * 10 ** -0.5) <= 1e-14 * r["e_bound"], (r["e_est"], r["e_bound"])
        assert r["e_est"] <= r["e_bound"]
    print("learned-estimate path: %d checks, e_ml / e_sharp = %s"
          % (len(sch.e_check), ["%.2f" % (e / s) for _, s, e in sch.e_check]))


def test_records_and_tight():
    P3, eq, as_dense, hist, h = _setup()
    rec, prec = [], []
    us, tr, sch = _run(P3, eq, as_dense, hist, h, k=3, record=rec, record_passes=prec, pass_tight=1e-12,
                       fields=Fields1D(eq), fallback="measured", first="estimate")
    assert len(rec) == 3 and len(prec) >= 6, (len(rec), len(prec))
    for r in rec:
        miss = [k for k in RECORD_KEYS if k not in r]
        assert not miss, miss
    for q in prec:
        miss = [k for k in PASS_KEYS if k not in q]
        assert not miss, miss
        assert q["ustar_res"] <= 1e-11, q["ustar_res"]
    # a forced failure (pass cap 1 via an impossible stop) drops the attempt's records
    from integrators.scheme import rhem3 as P3m
    old = P3m.PASS_CAP
    P3m.PASS_CAP = 1
    n0, m0 = len(rec), len(prec)
    try:
        sch2 = P3m.RHEM3(T.Prob1D(eq, as_dense), record=rec, record_passes=prec, fields=Fields1D(eq),
                         fallback="measured", first="estimate", theta=1e-30)
        (t0, u0), (t1, u1), (t2, u2) = hist
        S, _ = sch2.exact_history(u0, u1, u2, t0, h)
        try:
            sch2.step(S, h)
            raise AssertionError("expected a StepFail")
        except P3m.StepFail as ex:
            assert ex.records and ex.records[-1]["status"] == "failed_attempt", ex.records
    finally:
        P3m.PASS_CAP = old
    assert len(rec) == n0 and len(prec) == m0, "a failed attempt left records"
    print("records: %d step records, %d pass records, max ustar_res %.1e; failed attempt leaves none"
          % (len(rec), len(prec), max(q["ustar_res"] for q in prec)))


if __name__ == "__main__":
    test_zero_pass_net_is_identity()
    test_est_net_bounded()
    test_records_and_tight()
    print("ALL PASS")
