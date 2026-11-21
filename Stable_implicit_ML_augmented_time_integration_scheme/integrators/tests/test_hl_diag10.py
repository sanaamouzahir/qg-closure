"""test_hl_diag10.py -- the GMRES observation hook (experiments/S5_3d/hermlocked/hl_diag10.py) on the REAL GMRES routines
of integrators/rhs/jaxfluids_heat.py (numpy as the array module; no jax needed):
  (1) off by default: install() without HL_DIAG_SOLVE=1 leaves the module's routines untouched;
  (2) pass-through: the wrapped _gmres_right / _gmres_right_x0 return exactly the original's x, its, rel, nA (bit for
      bit) on a small complex system, and the record holds |b|, its, x finite;
  (3) a non-finite operator (A returns NaN): the original raises numpy's LinAlgError from lstsq (a ValueError); the
      wrapper re-raises the SAME exception type and records it with the probes (A(b) non-finite);
  (4) a zero right side: 0 iterations, returned (the early exit is recorded, no exception);
  (5) compare(): equal / unequal stored rows are told apart.
    python integrators/tests/test_hl_diag10.py"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SI)
sys.path.insert(1, os.path.join(SI, "experiments", "S5_3d", "hermlocked"))
import hl_diag10 as G  # noqa: E402
from integrators.rhs import jaxfluids_heat as JH  # noqa: E402

OK = []


def check(name, ok):
    OK.append((name, bool(ok)))
    print("%s %s" % ("OK  " if ok else "FAIL", name), flush=True)


def main():
    os.environ.pop("HL_DIAG_SOLVE", None)
    o1, o2 = JH._gmres_right, JH._gmres_right_x0
    check("(1) off by default: install() returns False, routines untouched",
          G.install(tempfile.mkdtemp()) is False and JH._gmres_right is o1 and JH._gmres_right_x0 is o2)
    r = np.random.default_rng(1)
    n = 12
    Am = np.eye(n) * 3 + 0.3 * r.standard_normal((n, n)) + 0.2j * r.standard_normal((n, n))
    b = r.standard_normal(n) + 1j * r.standard_normal(n)
    A = lambda w: Am @ w                                     # noqa: E731
    M = lambda v: v / 3.0                                    # noqa: E731
    recs = []
    w1 = G.wrap(o1, False, sink=recs.append)
    w2 = G.wrap(o2, True, sink=recs.append)
    x_a, i_a, r_a, n_a = o1(np, A, M, b, 1e-10, 40)
    x_b, i_b, r_b, n_b = w1(np, A, M, b, 1e-10, 40)
    x0 = 0.9 * x_a
    ia, ib = {}, {}
    y_a = o2(np, A, M, b, 1e-10, 40, x0, ia)
    y_b = w2(np, A, M, b, 1e-10, 40, x0, ib)
    check("(2) pass-through bit for bit: _gmres_right its %d / %d, _gmres_right_x0 its %d / %d; records %s" % (
        i_a, i_b, y_a[1], y_b[1], [(x["routine"], x["its"], x["outcome"], x["x_finite"]) for x in recs]),
        np.array_equal(x_a, x_b) and (i_a, r_a, n_a) == (i_b, r_b, n_b) and np.array_equal(y_a[0], y_b[0]) and
        y_a[1:] == y_b[1:] and ia == ib and len(recs) == 2 and recs[0]["its"] == i_a and recs[1]["x0"] is True and
        recs[0]["b_finite"] is True)
    An = lambda w: (Am @ w) * np.nan                         # noqa: E731
    recs.clear()
    e_orig = e_wrap = None
    try:
        o1(np, An, M, b, 1e-10, 40)
    except Exception as ex:                                  # noqa: BLE001
        e_orig = ex
    try:
        w1(np, An, M, b, 1e-10, 40)
    except Exception as ex:                                  # noqa: BLE001
        e_wrap = ex
    check("(3) NaN operator: original raises %s, wrapper re-raises %s; record %s" % (
        type(e_orig).__name__, type(e_wrap).__name__,
        {k: recs[0].get(k) for k in ("outcome", "exc_type", "probe_A_b_finite", "probe_M_b_finite")} if recs else None),
        e_orig is not None and type(e_orig) is type(e_wrap) and isinstance(e_wrap, ValueError) and recs and
        recs[0]["outcome"] == "raised" and recs[0]["probe_A_b_finite"] is False and recs[0]["probe_M_b_finite"] is True)
    recs.clear()
    z = w1(np, A, M, np.zeros(n, complex), 1e-10, 40)
    check("(4) zero right side: 0 iterations, returned, recorded (%s)" % recs[0].get("outcome"),
          z[1] == 0 and recs[0]["outcome"] == "returned" and recs[0]["b_norm"] == 0.0)
    t = tempfile.mkdtemp()
    for nm, err in (("a", 1e-9), ("b", 1e-9), ("c", 2e-9)):
        os.makedirs(os.path.join(t, nm))
        with open(os.path.join(t, nm, "row.json"), "w") as fh:
            json.dump(dict(err_T_rel_l2=err, err_T_scheme_norm=3e-9, ledger={"solve_r": 5, "solve_c": 5,
                                                                             "gmres_it_r": 20, "gmres_it_c": 21}), fh)
    check("(5) compare: equal rows ok, a changed error caught",
          G.compare(os.path.join(t, "a"), os.path.join(t, "b"))["ok"] and
          not G.compare(os.path.join(t, "a"), os.path.join(t, "c"))["ok"])
    nf = [n_ for n_, ok in OK if not ok]
    print("test_hl_diag10: %d/%d %s" % (len(OK) - len(nf), len(OK), "OK" if not nf else "FAILED: %s" % nf))
    return 0 if not nf else 1


if __name__ == "__main__":
    sys.exit(main())
