"""Final clone rule (both rewrites) vs stock on flat/smooth/step lines: dot defect, additivity, jacfwd-jacrev."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "jaxfluids_upstream", "tests", "stencils"))
import numpy as np, jax, jax.numpy as jnp
import test_weno5z_jvp as T
fp = T._faces(T.WENO5Z(nh=3, inactive_axes=["y", "z"])); fs = T._faces(T._StockWENO5Z(nh=3, inactive_axes=["y", "z"]))
for kind in ("flat", "smooth", "step"):
    for nm, f in (("final", fp), ("stock", fs)):
        dots, lins = [], []
        for s in range(10):
            u = T._line(kind, s); y = f(u); r = np.random.default_rng(200 + s)
            v, w = T._unit(r, u.shape), T._unit(r, y.shape); v2 = T._unit(r, u.shape)
            jv = lambda t: jax.jvp(f, (u,), (t,))[1]
            Jv = jv(v); JTw = jax.vjp(f, u)[1](w)[0]
            dots.append(abs(float(jnp.vdot(w, Jv) - jnp.vdot(JTw, v))) / float(jnp.linalg.norm(w) * jnp.linalg.norm(Jv)))
            lins.append(T._rel(jv(v + v2), Jv + jv(v2)))
        u = T._line(kind)
        print(kind, nm, "dot %.2e additivity %.2e fwd-rev %.2e" % (max(dots), max(lins),
              float(jnp.max(jnp.abs(jax.jacfwd(f)(u) - jax.jacrev(f)(u))))))
