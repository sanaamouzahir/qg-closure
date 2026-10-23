"""Laptop checks of the warm-start option (no jax; numpy stands in for jax.numpy in the GMRES):

    python -B experiments/S5_3d/code/test_warmstart.py

1. _gmres_right_x0 with no guess == _gmres_right, bit for bit (x, its, rel, applications);
2. a good guess (the solution of a nearby right-hand side): same stopping test met (true rel <= tol), fewer
   iterations, one extra operator application counted;
3. a bad guess (|b - A x0| >= |b|): discarded, x and its bit-identical to the cold solve, the application still counted;
4. the scheme side (1-D fake problem, rhem3.RHEM3 rules '1d'): option absent == option 'off' bit for bit (state, ledger,
   counters); 'on' without an L.solve_x0 refuses; the action audit sums to n_actions and the solves to n_S_real / n_S_cplx,
   roles present: start, est_first, pass, pred, est.
The REAL 3-D path (L3D.solve_x0 on JAX-Fluids operators) is checked by test_warmstart_real.py (laptop JAX venv, 16^3
ctx16 with the real E6 / X3 modules) and on the GPU node by the job's smoke step (64^3, against the previous tree).
"""
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
from integrators.rhs import jaxfluids_heat as JH  # noqa: E402


def _system(n=60, seed=0, cplx=False):
    rng = np.random.default_rng(seed)
    A = np.eye(n) * 3.0 + 0.4 * rng.standard_normal((n, n)) / np.sqrt(n)
    if cplx:
        A = A + 0.3j * np.eye(n)
    D = 1.0 / np.diag(A)
    b = rng.standard_normal(n) + (1j * rng.standard_normal(n) if cplx else 0.0)
    return (lambda x: A @ x), (lambda r: D * r), b, A


def test_no_guess_identical():
    for cplx in (False, True):
        Af, Mf, b, _ = _system(cplx=cplx)
        x1, i1, r1, n1 = JH._gmres_right(np, Af, Mf, b, 1e-10, 80)
        info = {}
        x2, i2, r2, n2 = JH._gmres_right_x0(np, Af, Mf, b, 1e-10, 80, None, info)
        assert np.array_equal(x1, x2) and (i1, r1, n1) == (i2, r2, n2), (cplx, i1, i2, r1, r2, n1, n2)
        assert info == {"used": False, "r0_rel": None, "nA_r0": 0}
    print("no guess: bit-identical to _gmres_right (real and complex)")


def test_good_guess():
    for cplx in (False, True):
        Af, Mf, b, A = _system(cplx=cplx)
        rng = np.random.default_rng(1)
        b2 = b + 1e-3 * (rng.standard_normal(b.size) + (1j * rng.standard_normal(b.size) if cplx else 0.0))
        x0 = np.linalg.solve(A, b2)
        xc, ic, rc, nc = JH._gmres_right(np, Af, Mf, b, 1e-10, 80)
        info = {}
        xw, iw, rw, nw = JH._gmres_right_x0(np, Af, Mf, b, 1e-10, 80, x0.astype(b.dtype), info)
        assert info["used"] and info["nA_r0"] == 1 and info["r0_rel"] < 1e-2, info
        assert rw <= 1e-10 and rc <= 1e-10, (rw, rc)
        assert iw < ic, (iw, ic)
        assert np.linalg.norm(xw - xc) <= 1e-8 * np.linalg.norm(xc)
        print("good guess (%s): its %d -> %d, applications %d -> %d, true rel %.2e" % (
            "complex" if cplx else "real", ic, iw, nc, nw, rw))


def test_bad_guess():
    Af, Mf, b, A = _system()
    x0 = -5.0 * np.linalg.solve(A, b)
    xc, ic, rc, nc = JH._gmres_right(np, Af, Mf, b, 1e-10, 80)
    info = {}
    xw, iw, rw, nw = JH._gmres_right_x0(np, Af, Mf, b, 1e-10, 80, x0, info)
    assert not info["used"] and info["nA_r0"] == 1 and info["r0_rel"] >= 1.0, info
    assert np.array_equal(xc, xw) and ic == iw and rc == rw and nw == nc + 1, (ic, iw, nc, nw)
    info = {}
    JH._gmres_right_x0(np, Af, Mf, b, 1e-10, 80, x0.astype(complex), info)        # dtype mismatch: not tried
    assert info["nA_r0"] == 0 and not info["used"]
    print("bad guess: discarded, solve bit-identical to cold, +1 application counted")


def _fake_1d():
    """the 1-D wiring problem of integrators/tests/test_rhem3_id1d.py (dense heat-like L)"""
    sys.path.insert(0, os.path.join(ROOT, "integrators", "tests"))
    import test_rhem3_id1d as T
    return T


def test_scheme_off_identical_and_audit():
    T = _fake_1d()
    H3, DE, FAM, as_dense = T._hoi()
    from integrators.scheme import rhem3 as R3, march3 as M3
    fam, kw, h = T.CELLS[0][0], T.CELLS[0][1], T.CELLS[0][2]
    eq = FAM[fam](**kw)
    t0, u0 = T._history(eq, h)[0]
    nsteps = 6
    outs = []
    for opt in ({}, {"warm_start": "off"}):
        prob = T.Prob1D(eq, as_dense)
        sch = R3.RHEM3(prob, **dict(R3.RULES_1D, **opt))
        res = M3.march(sch, np.asarray(u0), t0, h, t0 + (3 + nsteps) * h, start="ramp1d", max_halvings=0)
        assert res["status"] == "ok", res["status"]
        outs.append((np.asarray(res["u"]).tobytes(), sch.led.totals_by_key(), dict(sch.cnt.d), sch.action_audit()))
    assert outs[0][0] == outs[1][0] and outs[0][1] == outs[1][1] and outs[0][2] == outs[1][2], "off != absent"
    aud, cnt = outs[0][3], outs[0][2]
    tot = aud["total"]
    assert tot["actions"] == cnt["n_actions"], (tot["actions"], cnt["n_actions"])
    assert tot["solves_r"] == cnt["n_S_real"] and tot["solves_c"] == cnt["n_S_cplx"], (tot, cnt)
    for role in ("start", "est_first", "pass", "pred", "est"):
        assert aud.get(role, {}).get("actions", 0) > 0, (role, aud)
    assert tot["actions"] == sum(d["actions"] for r, d in aud.items() if r != "total")
    sch = R3.RHEM3(T.Prob1D(eq, as_dense), **dict(R3.RULES_1D, warm_start="on"))
    try:
        M3.march(sch, np.asarray(u0), t0, h, t0 + 4 * h, start="ramp1d", max_halvings=0)
        raise AssertionError("warm 'on' must refuse an L without solve_x0")
    except TypeError as ex:
        assert "solve_x0" in str(ex)
    print("scheme (1-D %s, ramp + %d steps): option absent == 'off' bit for bit; audit sums = counters; actions by "
          "role %s" % (fam, nsteps, {r: d["actions"] for r, d in aud.items()}))


if __name__ == "__main__":
    test_no_guess_identical()
    test_good_guess()
    test_bad_guess()
    test_scheme_off_identical_and_audit()
    print("ALL PASS")
