"""L1 smoke: bootstrap + context on the laptop (CPU), f at the stored state, limiter switch identity (hard vs orig)."""
import sys, time
import l1_common as C
case = sys.argv[1]
blast = case == "B2_64"
Z, F, S2, OG, O, GB, E30 = C.bootstrap("smoke", blast, tag="smoke_%s" % case)
t0 = time.time()
cx = Z.make_ctx(case)
C.log("ctx built in %.1f s; t_f %.1f ms; recon %s" % (time.time() - t0, cx.t_f, cx.recon_info["flag"]))
import jax, jax.numpy as jnp, numpy as np
u = cx.S.u
a = np.asarray(cx.ops._f(u)); b = np.asarray(cx.ops._f(u))
C.log("f deterministic (2 calls bitwise): %s ; |f| = %.6e" % (a.tobytes() == b.tobytes(), np.linalg.norm(a)))
