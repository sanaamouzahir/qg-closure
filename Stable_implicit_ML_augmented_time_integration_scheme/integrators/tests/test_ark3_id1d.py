"""1-D identity of the 3-D ARK3 comparator (integrators/baseline/ark3.py) against the 1-D ARK3 of HighOrderIntegration
(integrators/competitors/imex.py, ARS(3,4,3), L_n frozen per step), laptop CPU, numpy (jax variant skipped without jax).

    python -B integrators/tests/test_ark3_id1d.py            (HOI_ROOT as in test_rhem3_id1d.py)

Both codes start from the same state (the HOI reference at t0) and take K steps of size h on the same 1-D equation,
the 3-D code through the problem interface of test_rhem3_id1d.Prob1D (dense exact shifted solves).  Asserted per step:
|u_3d - u_1d| / |u_1d| <= 1e-13 (rounding: the 1-D back-end solves with scipy, the wrapper with numpy, both LAPACK
LU), the embedded estimate equal to rounding, the counts per step (4 f, 1 L form, 8 L applications, 3 real solves) and
the ledger totals equal to the counters.  A 1e-9 change of gamma must break the identity (the test is not vacuous).
"""
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SIROOT = os.path.dirname(os.path.dirname(HERE))
if SIROOT not in sys.path:
    sys.path.insert(0, SIROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import test_rhem3_id1d as T  # noqa: E402  (HOI import, Prob1D wrapper, skip helpers)
from integrators.baseline import ark3 as A3  # noqa: E402

TOL = 1e-13
K = 10
CELLS = [("F3", dict(M=32, case="smooth", mean=1.4, amp=0.45, kappa0=0.15, n_exp=3.0), 0.01),
         ("F1", dict(M=32, S=45.0, tau=0.045, width=0.42, kappa0=0.95, n_exp=1.0), 0.002)]


def _hoi_ark3():
    T._hoi()
    from HighOrderIntegration.integrators.competitors.imex import ARK3 as H
    from HighOrderIntegration.integrators.linear.solvers import DenseExact
    from HighOrderIntegration.equations import FAMILIES
    from HighOrderIntegration.equations.banded_operator import as_dense
    return H, DenseExact, FAMILIES, as_dense


def _run(fam, kw, h, xp=np, gamma=None):
    H, DE, FAM, as_dense = _hoi_ark3()
    eq = FAM[fam](**kw)
    u0 = np.array(eq.ref_at(0.0))
    s = H(eq, backend=DE)
    s.hist = [(0.0, u0.copy())]
    s.dt = h
    ua, ea, t = [], [], 0.0
    for _ in range(K):
        u, e = s.step_est(t, h)
        t += h
        s.hist = [(t, u)]
        ua.append(np.array(u))
        ea.append(e)
    prob = T.Prob1D(eq, as_dense, xp=xp)
    old = A3.G
    if gamma is not None:
        A3.G = gamma
    try:
        sch = A3.ARK3(prob)
        u, t, ub, eb = xp.asarray(u0), 0.0, [], []
        for _ in range(K):
            u, e = sch.step_est(u, t, h)
            t += h
            ub.append(np.asarray(u))
            eb.append(e)
    finally:
        A3.G = old
    d = max(float(np.linalg.norm(a - b) / np.linalg.norm(a)) for a, b in zip(ua, ub))
    de = max(abs(a - b) / max(abs(a), 1e-300) for a, b in zip(ea, eb))
    return d, de, sch


def test_step_identity():
    for fam, kw, h in CELLS:
        d, de, sch = _run(fam, kw, h)
        tot = sch.led.totals_by_key()
        print("%s h=%g: max rel |du| %.3e, estimate rel diff %.3e, counts %s" % (fam, h, d, de, sch.c))
        assert d <= TOL, (fam, d)
        assert de <= 1e-9, (fam, de)             # the estimate is a difference of two close states: relative rounding ~ eps |u| / e
        assert sch.c["n_f"] == 4 * K and sch.c["n_Lform"] == K and sch.c["n_L"] == 8 * K and sch.c["n_S_real"] == 3 * K
        assert tot.get("f") == sch.c["n_f"] and tot.get("L_apply") == sch.c["n_L"] and tot.get("solve_r") == sch.c["n_S_real"]
        assert tot.get("L_form[3d]") == sch.c["n_Lform"]


def test_mutation_detected():
    fam, kw, h = CELLS[0]
    d, _, _ = _run(fam, kw, h, gamma=A3.G * (1 + 1e-9))
    print("mutation gamma * (1 + 1e-9): max rel |du| %.3e" % d)
    assert d > TOL, d


def test_jax_variant():
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
    except ImportError:
        T._skip("jax not installed (ORCD GPU job runs this)")
    fam, kw, h = CELLS[0]
    d, _, _ = _run(fam, kw, h, xp=jnp)
    print("jax arrays: max rel |du| %.3e" % d)
    assert d <= TOL, d


if __name__ == "__main__":
    ok = True
    for fn in (test_step_identity, test_mutation_detected, test_jax_variant):
        try:
            fn()
        except T.SkipTest as ex:
            print("SKIP %s: %s" % (fn.__name__, ex))
    print("ALL PASS")
