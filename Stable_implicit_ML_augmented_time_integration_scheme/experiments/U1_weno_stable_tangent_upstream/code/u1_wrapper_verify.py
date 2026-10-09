"""Verify experiments/cost_step_count_run_stats/code/e2_weno_tangent.py after the 2026-10-08 weight-tangent rewrite:
primal bitwise vs stock, step/flat dot-product + additivity, new vs old (bak_20261008) wrapper on smooth/flat lines."""
import importlib.util, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "jaxfluids_upstream", "tests", "stencils"))
import numpy as np, jax, jax.numpy as jnp
import test_weno5z_jvp as T  # sets x64
W = os.path.join(HERE, "..", "..", "cost_step_count_run_stats", "code")

def load(path, name):
    from importlib.machinery import SourceFileLoader
    spec = importlib.util.spec_from_loader(name, SourceFileLoader(name, path))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

new = load(os.path.join(W, "e2_weno_tangent.py"), "wt_new")
old = load(os.path.join(W, "e2_weno_tangent.py.bak_20261008"), "wt_old")
WENO5Z = type("WENO5Z", (T._StockWENO5Z,), {})  # frozen stock reconstruction under the name the wrapper asserts

def inst(mod):
    rs = WENO5Z(nh=3, inactive_axes=["y", "z"])
    if mod is not None:
        mod.patch_weno5z_tangent(rs)
    return T._faces(rs)

fs, fn, fo = inst(None), inst(new), inst(old)
res = {}
for kind in ("flat", "smooth", "step"):
    r = {}
    u0 = T._line(kind)
    r["primal_bitwise_eager"] = bool(np.array_equal(np.asarray(fn(u0)), np.asarray(fs(u0))))
    r["primal_bitwise_jit"] = bool(np.array_equal(np.asarray(jax.jit(fn)(u0)), np.asarray(jax.jit(fs)(u0))))
    for nm, f in (("new", fn), ("old", fo)):
        add, hom, dot = [], [], []
        for s in range(10):
            u = T._line(kind, s); y = f(u)
            g = jax.jit(lambda uu, t, f=f: jax.jvp(f, (uu,), (t,))[1])
            rng = np.random.default_rng(s)
            v, w = T._unit(rng, u.shape), T._unit(rng, u.shape)
            Jv, Jw = g(u, v), g(u, w)
            add.append(T._rel(g(u, v + w), Jv + Jw)); hom.append(T._rel(g(u, 3.0 * v), 3.0 * Jv))
            ww = T._unit(np.random.default_rng(200 + s), y.shape)
            JTw = jax.vjp(f, u)[1](ww)[0]
            dot.append(abs(float(jnp.vdot(ww, Jv) - jnp.vdot(JTw, v))) / float(jnp.linalg.norm(ww) * jnp.linalg.norm(Jv)))
        r[nm] = {"additivity_max": max(add), "homogeneity3_max": max(hom), "dot_rel_norms_max": max(dot)}
    if kind in ("flat", "smooth"):
        d = []
        for s in range(10):
            u = T._line(kind, s); v = T._unit(np.random.default_rng(100 + s), u.shape)
            d.append(T._rel(jax.jvp(fn, (u,), (v,))[1], jax.jvp(fo, (u,), (v,))[1]))
        r["new_vs_old_jvp_rel_max"] = max(d)
    res[kind] = r
print(json.dumps(res, indent=1))
out = os.path.join(HERE, "..", "results", "u1_wrapper_verify_20261008.json")
json.dump(res, open(out, "w"), indent=1)
