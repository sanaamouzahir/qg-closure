"""Issue #32 reproducer face through the final clone class (both rewrites): J(v), additivity, homogeneity."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "jaxfluids_upstream", "tests", "stencils"))
import numpy as np, jax, jax.numpy as jnp
import test_weno5z_jvp as T
u5 = 0.4 + np.array([2.0, -2.6, 0.4, -0.6, -0.5]) * 1e-14
buf = jnp.asarray(np.r_[u5, 0.4])
rng = np.random.default_rng(0)
v, w = (x / np.linalg.norm(x) for x in rng.standard_normal((2, 5)))
for nm, rs in (("final", T.WENO5Z(nh=3, inactive_axes=["y", "z"])), ("stock", T._StockWENO5Z(nh=3, inactive_axes=["y", "z"]))):
    f = lambda b: rs.reconstruct_xi(b[:, None, None], 0, 0).ravel()[0]
    J = lambda t: float(jax.jvp(f, (buf,), (jnp.asarray(np.r_[t, 0.0]),))[1])
    print(nm, "J(v) =", repr(J(v)), "additivity =", abs(J(v + w) - J(v) - J(w)) / abs(J(v) + J(w)),
          "homogeneity =", abs(J(3 * v) - 3 * J(v)) / abs(3 * J(v)))
