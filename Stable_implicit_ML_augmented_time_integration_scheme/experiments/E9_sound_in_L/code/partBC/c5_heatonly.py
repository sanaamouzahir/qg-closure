"""C5 reference: CG iterations of today's heat-only factor (I - g L_kappa) (energy row, frozen kappa, Jacobi, the
production symmetric form (D_cv - g K) y = r) on the same 1D heater profile and the same g = theta dt as C3, so the
acoustic+heat factor cost can be compared with today's factor in L_kappa units."""
import numpy as np

import bc_common as B
import euler1d as EU
import lac1d as LA

rng = np.random.default_rng(1)
rows = []
for N in (64, 128, 256):
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    T = 1e-3 + 0.5 * np.exp(-((x - 0.5) / 0.08) ** 2)
    p = 6e-4 * np.ones(N)
    rho = p / (EU.RGAS * T)
    bg = LA.Background(rho, 0 * rho, p, dx, lambda T: 0.216 * T ** 3)
    cmax = float(np.sqrt(bg.c2.max()))
    d = bg.Dcv - LA.diagLk(bg.kf, dx) * 0  # placeholder replaced per g below
    for tc in (1.0, 5.0, 20.0, 50.0):
        g = tc * dx / cmax
        dS = bg.Dcv - g * LA.diagLk(bg.kf, dx)
        b = rng.standard_normal(N)
        y = np.zeros(N); r = b.copy(); z = r / dS; pp = z.copy(); rz = r @ z; its = 0
        while np.linalg.norm(r) > 1e-3 * np.linalg.norm(b) and its < 20000:
            q = bg.Dcv * pp - g * LA.Lk(bg.kf, pp, dx)
            al = rz / (pp @ q); y += al * pp; r -= al * q; z = r / dS; rz2 = r @ z; pp = z + rz2 / rz * pp; rz = rz2
            its += 1
        rows.append({"N": N, "theta_CFL_ac": tc, "heat_only_cg_its_tol1e-3": its})
        print(rows[-1])
B.dump("partC5_heatonly.json", {"doc": __doc__, "rows": rows})
