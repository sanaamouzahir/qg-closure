"""X3 item 1, spec 8.1: the JAX path on the laptop CPU (u1venv, jax 0.11.2, x64), small sizes.

Real jax / jax.numpy / lax / jit.  The production operator text (e6_core ScalarAny.Lk and _poly_B, extracted by ast and
executed with jax.numpy) on the 32^3 restriction of the H1_128 state (MG_NC = 8 -> 3 levels); e6_core itself is shimmed
by a module holding exactly those production functions (its real import pulls the solver stack).  Runs x3_heatpc
.jax_kernels() and .self_check() for +mgpc (real + complex pole) and +chebpc (real pole) at M = 10, 450, 2600, plus the
KernProxy drop-in (the split / predictor signature) vs the numpy twin.
    PYTHONPATH=<jaxfluids src> u1venv/Scripts/python.exe test_jax_local.py
"""
import ast
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import check_item1 as CK  # noqa: E402


def main():
    src = open(CK.E6C, encoding="utf-8").read()
    tree = ast.parse(src)
    mod = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    e6 = types.ModuleType("e6_core")
    e6.__dict__.update(jnp=jnp, np=np)
    for nm in ("_poly_B", "jacobi_diag"):
        exec(compile(ast.Module(body=[mod[nm]], type_ignores=[]), CK.E6C, "exec"), e6.__dict__)
    e6.INNER_MAXIT = 3000
    sys.modules["e6_core"] = e6
    import x3_heatpc as X
    grid = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    u, T, kf, D, dx, nsn, info = CK.load_state(grid)
    nsj = CK.prod_namespace(dx, None, None, None, None)
    nsj["jnp"] = jnp
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ScalarAny"][0]
    init = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"][0]
    nested = {n.name: n for n in init.body if isinstance(n, ast.FunctionDef)}
    for nm in ("grad4", "Lk", "diagK"):
        exec(compile(ast.Module(body=[nested[nm]], type_ignores=[]), CK.E6C, "exec"), nsj)
    Lk = nsj["Lk"]
    K = lambda Pm, y: Lk(Pm[0], y)                           # noqa: E731  (picard Kr, production text, jnp)
    kern = X.jax_kernels(K, dx)
    kfj = tuple(jnp.asarray(k) for k in kf)
    Pm = (kfj, jnp.asarray(D))
    allrows, ok = [], True
    for M_ in (10, 450, 2600):
        dt = M_ * CK.H_RK3
        sh = []
        for p in (4.157020644472195, complex(1.112756461670451, 5.139273716300031)):
            c = np.asarray([1.0, -1.0 / p])
            er = types.SimpleNamespace(dK=nsj["diagK"](kfj), D=jnp.asarray(D))
            sh.append((jnp.asarray(c), jnp.asarray(e6.jacobi_diag(er, c, dt)), dt))
        for arm in ("mgpc", "chebpc"):
            X.SELF.clear()
            X.SELF["done"] = False
            try:
                rows = X.self_check(kern, Pm, dx, sh, arm)
            except AssertionError as ex:
                rows = ex.args[0][1]
                ok = False
            for r in rows:
                print("M=%5d %-6s c1=%-28s M_rel=%.2e sol_rel=%.2e its jax/np=%d/%d pass=%s"
                      % (M_, arm, r["c"][1], r["M_rel"], r["sol_rel"], r["its_jax"], r["its_np"], r["pass"]))
            allrows += [dict(r, M=M_) for r in rows]
    # drop-in proxy (split / predictor signature) vs numpy twin, M = 1000, split shift, tol 1e-10
    dt = 0.5 * 1000 * CK.H_RK3
    gs = 1.0 - 1.0 / np.sqrt(2.0)
    cn = np.asarray([1.0, -gs])
    er = types.SimpleNamespace(dK=nsj["diagK"](kfj), D=jnp.asarray(D))
    dS = jnp.asarray(e6.jacobi_diag(er, cn, dt))
    cnt = {"solves": 0, "pc_apps": 0}
    KERN = {}
    b = np.random.default_rng(5).standard_normal(D.shape)
    with X._swap_kern(KERN, kern["mg_cg"], cnt):
        y, its, rel = KERN["kern_picard"].cg(Pm, jnp.asarray(cn), dt, jnp.asarray(b), jnp.zeros(D.shape),
                                             jnp.asarray(1e-10), jnp.asarray(3000), dS, jnp.asarray(True))
    Mn, levs, st = X.mg_vcycle_np(kf, D, dx, 1.0, -gs * dt)
    yn, itn, reln, _ = X.pcg_np(lambda v: X.S4_np(kf, D, dx, 1.0, -gs * dt, v), Mn, b, np.zeros_like(b), 1e-10, 3000)
    d = float(np.linalg.norm(np.asarray(y) - yn) / np.linalg.norm(yn))
    print("proxy split-shift solve: its jax/np %d/%d rel %.2e / %.2e, solution rel diff %.2e" % (int(its), itn,
                                                                                              float(rel), reln, d))
    ok &= d <= 1e-10 and "kern_picard" not in KERN
    import json
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    json.dump({"jax": jax.__version__, "grid": grid, "rows": allrows, "proxy_rel": d, "pass": bool(ok)},
              open(os.path.join(HERE, "out", "jax_local_%d.json" % grid), "w"), indent=1, default=str)
    print("LOCAL JAX TEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
