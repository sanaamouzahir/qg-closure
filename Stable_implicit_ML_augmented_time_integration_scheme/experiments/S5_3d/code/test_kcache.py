"""Two case contexts in ONE process (laptop JAX venv, 16^3): the stale-kernel guard (kcache.py) must make the second
context's shifted solves invert ITS operator; without the guard they invert the first context's.

    python -B experiments/S5_3d/code/test_kcache.py
Check: w = L.solve(g, v, dt) must satisfy |w - g dt L.apply(w) - v| / |v| <= 1e-8 for the context that owns L, and
kcache.check(ops) must pass.  The negative arm switches the guard off for a third context build and asserts that the
residual is then large and kcache.check raises (the test is not vacuous).
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SIROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, SIROOT)


def _resid(cx, g=0.27, M=4.0):
    import jax.numpy as jnp
    from integrators.rhs import jaxfluids_heat as JH
    prob = JH.Prob3D(cx, cx.norm_weights)
    u = cx.S.u
    L = prob.Lmake(u)
    v = prob.f(u, 0.0)
    dt = M * cx.S.h_rk3
    w, _ = L.solve(g, v, dt)
    r = w - g * dt * L.apply(w) - v
    return float(jnp.linalg.norm(r) / jnp.linalg.norm(v))


def test_two_contexts():
    try:
        import jax  # noqa: F401
    except ImportError:
        print("SKIP: jax not installed")
        return
    import ctx16
    import kcache
    c1 = ctx16.make_ctx("TGV16")
    r1 = _resid(c1)
    c2 = ctx16.make_ctx("SLAB16")                          # guard on (inside make_ctx)
    r2 = _resid(c2)
    n = kcache.check(c2.ops)
    print("guard on: residual TGV16 %.1e, SLAB16 (second context) %.1e, %d cached kernel(s) owned" % (r1, r2, n))
    assert r1 <= 1e-8 and r2 <= 1e-8 and n >= 1, (r1, r2, n)
    keep = kcache.new_context
    kcache.new_context = lambda ops: []                    # negative arm: the guard switched off
    try:
        c3 = ctx16.make_ctx("TGV16")
    finally:
        kcache.new_context = keep
    r3 = _resid(c3)
    try:
        kcache.check(c3.ops)
        stale = False
    except AssertionError:
        stale = True
    print("guard off: residual of the third context %.1e, stale kernels detected %s" % (r3, stale))
    assert stale and r3 > 1e-6, ("without the guard the defect must show", r3, stale)


if __name__ == "__main__":
    test_two_contexts()
    print("ALL PASS")
