"""Smoke test: jax_fvm Euler, co-rotating vortex pair (repo config corotating_merge.yaml),
coarse mesh, 50 RK2 steps via the repo's own Time_Integration entry point."""
import sys, time, numpy as np
import jax, jax.numpy as jnp
from jax_fvm.src.mesh.mesh import Mesh
from jax_fvm.src.Cases import Test_Cases
from jax_fvm.src.solvers.Euler import Euler
from jax_fvm.src.solvers import helper
import jax_fvm.src.solvers.Time_Integration as TI

print("devices:", jax.devices())
mesh = Mesh()
mesh.mesh_generator(maxV=2e-3, marker_boundary=1, bounds=[-1.5, 1.5, -1.5, 1.5])
kwargs = dict(gamma=1.4, mu=1.716e-4, R=287, k=0.30780, flag_NS=False, alpha=0.1)
P = Test_Cases.CorotatingVortices(Gamma=1.0, r0=0.18, D0=0.5, center=(0., 0.),
                                  Mach=0.02, window=False).build(mesh)
W = helper.getConserved(P, gamma=kwargs["gamma"], M=kwargs.get("M", 1.))
dt = helper.get_dt(W, mesh, CFL=0.4)
W = TI.time_step_RK2(W, dt, mesh, Euler.residual, **kwargs).block_until_ready()  # compile
t0 = time.time()
for _ in range(50):
    W = TI.time_step_RK2(W, dt, mesh, Euler.residual, **kwargs)
W.block_until_ready()
el = time.time() - t0
P = np.asarray(helper.getPrimitive(W, gamma=kwargs["gamma"], M=kwargs.get("M", 1.)))
ok = bool(np.isfinite(P).all())
print("JAX_FVM corotating: cells=%d dt=%.3e 50 RK2 steps in %.3fs rho[min,max]=(%.4f, %.4f) finite=%s"
      % (P.shape[0], float(dt), el, P[..., 0].min(), P[..., 0].max(), ok))
sys.exit(0 if ok else 1)
