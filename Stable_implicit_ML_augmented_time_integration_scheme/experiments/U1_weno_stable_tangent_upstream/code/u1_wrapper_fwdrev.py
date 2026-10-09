"""jacfwd vs jacrev (eager and jit) on the step line: old wrapper (bak), new wrapper, clone patch, stock."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import u1_wrapper_verify as V  # runs the verification too (prints)
import numpy as np, jax, jax.numpy as jnp
T = V.T
fp = T._faces(T.WENO5Z(nh=3, inactive_axes=["y", "z"]))
for kind in ("step", "flat"):
    for s in (0, 1, 2):
        u = T._line(kind, s)
        for nm, f in (("old_wrapper", V.fo), ("new_wrapper", V.fn), ("clone_patch", fp), ("stock", V.fs)):
            e = float(jnp.max(jnp.abs(jax.jacfwd(f)(u) - jax.jacrev(f)(u))))
            j = float(jnp.max(jnp.abs(jax.jit(jax.jacfwd(f))(u) - jax.jit(jax.jacrev(f))(u))))
            print(kind, s, nm, "fwd-rev eager %.2e jit %.2e" % (e, j))
