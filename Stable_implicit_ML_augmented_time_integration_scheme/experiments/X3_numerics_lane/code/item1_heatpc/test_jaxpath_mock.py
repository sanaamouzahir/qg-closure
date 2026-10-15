"""Laptop structural test of the JAX code path of x3_heatpc (jax is blocked on this laptop, spec 0.7): jax / jax.numpy /
jax.lax / e6_core are replaced by numpy shims (jit = identity, while_loop / fori_loop = python loops, e6_core._poly_B
extracted from the production source by ast), then jax_kernels(), self_check() and the MHeat _solve override logic run on
the 32^3 restriction of the H1_128 state.  This exercises the kernel assembly, argument plumbing, the self-check and the
KernProxy swap; it does NOT test XLA tracing (that is the GPU self-check's job, run in-process in every X3 cell).
    python test_jaxpath_mock.py
"""
import ast
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def install_shims():
    jax = types.ModuleType("jax")
    jnp = types.ModuleType("jax.numpy")
    lax = types.ModuleType("jax.lax")
    for k in dir(np):
        if not k.startswith("_"):
            setattr(jnp, k, getattr(np, k))
    jax.jit = lambda f, **kw: f

    def while_loop(cond, body, st):
        while cond(st):
            st = body(st)
        return st

    def fori_loop(a, b, body, st):
        for i in range(a, b):
            st = body(i, st)
        return st
    lax.while_loop, lax.fori_loop = while_loop, fori_loop
    jax.numpy, jax.lax = jnp, lax
    sys.modules.update({"jax": jax, "jax.numpy": jnp, "jax.lax": lax})
    import check_item1 as CK
    src = open(CK.E6C, encoding="utf-8").read()
    tree = ast.parse(src)
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    e6 = types.ModuleType("e6_core")
    ns = e6.__dict__
    ns.update(jnp=np, np=np)
    for nm in ("_poly_B", "jacobi_diag"):
        exec(compile(ast.Module(body=[fns[nm]], type_ignores=[]), CK.E6C, "exec"), ns)
    e6.INNER_MAXIT = 3000
    sys.modules["e6_core"] = e6
    return CK, e6


def main():
    CK, e6 = install_shims()
    import x3_heatpc as X
    u, T, kf, D, dx, nsp, info = CK.load_state(32)
    K = lambda Pm, y: nsp["Lk"](Pm[0], y)                    # noqa: E731  (production Lk, numpy)
    # the shimmed kernels must use THIS grid's Lk: production K closes over dx; here nsp was built with the 32^3 dx
    kern = X.jax_kernels(K, dx)
    Pm = (kf, D)
    dt = 1000 * CK.H_RK3
    sh = []
    for p in (4.157020644472195, complex(1.112756461670451, 5.139273716300031)):
        c = np.asarray([1.0, -1.0 / p])
        er = types.SimpleNamespace(dK=nsp["diagK"](kf), D=D)
        sh.append((c, e6.jacobi_diag(er, c, dt), dt))
    out = {}
    for arm in ("mgpc", "chebpc"):
        X.SELF.clear()
        X.SELF["done"] = False
        rows = X.self_check(kern, Pm, dx, sh, arm)
        out[arm] = rows
        print(arm, [(r["M_rel"], r["sol_rel"], r["its_jax"], r["its_np"], r["pass"]) for r in rows])
    # KernProxy swap: absent key stays absent; present key restored
    KERN = {}
    cnt = {"solves": 0, "pc_apps": 0}
    with X._swap_kern(KERN, kern["mg_cg"], cnt):
        kp = KERN["kern_picard"]
        c, dS, _ = sh[0]
        y, its, rel = kp.cg(Pm, c, dt, np.ones_like(D), np.zeros_like(D), 1e-3, 3000, dS, True)
    assert "kern_picard" not in KERN and cnt["solves"] == 1 and cnt["pc_apps"] == int(its) + 1, (KERN, cnt)
    sentinel = object()
    KERN = {"kern_picard": sentinel}
    with X._swap_kern(KERN, kern["mg_cg"], cnt):
        assert isinstance(KERN["kern_picard"], X.KernProxy)
    assert KERN["kern_picard"] is sentinel
    print("KernProxy swap: absent-stays-absent and restore OK; proxy cg its", int(its), "rel", float(rel))
    # token parsing
    assert X.split_opts(["e36", "mgpc"]) == (["mgpc"], ["e36"])
    for bad in (["mgpc", "chebpc"], ["mgpc", "mgpc"]):
        try:
            X.split_opts(bad)
            raise SystemExit("split_opts accepted %s" % bad)
        except AssertionError:
            pass
    try:
        X.split_opts(["mgpc"], others=["fftpc"])
        raise SystemExit("split_opts accepted mgpc with fftpc")
    except AssertionError:
        pass
    assert X.split_opts(["mgpcp", "mgpc"]) == (["mgpc", "mgpcp"], [])
    print("split_opts: exclusivity mgpc/chebpc/fftpc and repeats refused; mgpc+mgpcp composes")
    ok = all(r["pass"] for v in out.values() for r in v)
    print("MOCK JAX-PATH TEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
