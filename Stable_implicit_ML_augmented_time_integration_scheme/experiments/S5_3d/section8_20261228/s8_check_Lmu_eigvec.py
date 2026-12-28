"""Top eigenvector of L_mu (viscous-only Jacobian at t = 0): dominant wavenumber and component structure.
Laptop check, 16^3 (d=3) and 16^2 slab (d=2).  Usage: python eigvec_mu.py <d> <section8 dir>"""
import json
import os
import sys

d = int(sys.argv[1])
HERE = sys.argv[2]
os.environ.setdefault("S8_TEST_NSCALE", "0.25")
sys.path.insert(0, HERE)
import s8_stage2 as ST  # noqa: E402  (sets sys.path)
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import pa_ctx_s8 as X8  # noqa: E402
import s8_linear as SL  # noqa: E402
import ts_spec as TS  # noqa: E402

cx = X8.make_ctx(d, 1.0, 1.0, h=1.0, n_scale=ST.N_SCALE, law="R")
u0 = cx.S.u
lin = SL.LinOps(SL.make_prob(cx, "lambda0"))
V = lambda v: lin.V(u0, v)  # noqa: E731
dot = lambda x, y: float(jnp.real(jnp.vdot(x, y)))  # noqa: E731
rv = np.random.default_rng(7201).standard_normal(u0.shape)
if d == 2:
    rv = np.repeat(rv[..., :1], u0.shape[-1], axis=-1)
p = TS.power_ritz2(V, jnp.asarray(rv), dot, 4000, 1e-8)
y = np.asarray(p["y_re"])
dx = X8.dx_min(cx)
out = dict(d=d, shape=list(u0.shape), dx=dx, rho=p["rho"], theta=[p["theta_re"], p["theta_im"]],
           converged=p["converged"], relres=p["relres"], iters=p["iters"])
tot = float((y ** 2).sum())
out["energy_by_variable"] = [float((y[i] ** 2).sum() / tot) for i in range(y.shape[0])]
comps = []
for i in range(y.shape[0]):
    f = np.fft.fftn(y[i])
    a = np.abs(f) ** 2
    if a.sum() == 0:
        comps.append(None)
        continue
    idx = np.unravel_index(np.argmax(a), a.shape)
    k = [int(np.fft.fftfreq(n, 1.0 / n)[j]) for n, j in zip(a.shape, idx)]
    comps.append(dict(var=i, k_index=k, N=list(a.shape), frac_of_var_at_peak=float(a[idx] / a.sum())))
out["dominant_mode"] = comps
# rate in grid units: rho * dx^2 / mu (mu = 1); rho0 = mean density
out["rho_dx2"] = p["rho"] * dx * dx
out["rho0_mean"] = float(np.mean(np.asarray(u0[0])))
print(json.dumps(out, indent=1))
