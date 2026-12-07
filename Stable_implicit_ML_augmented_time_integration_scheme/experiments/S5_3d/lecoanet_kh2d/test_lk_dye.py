"""test_lk_dye.py -- ruling 3 (23 Nov): the dye discretisation (lk_dye.rhs) validated ALONE against exact solutions of
advection-diffusion, before any flow run carries it.  numpy only (lk_dye is backend-generic), SSP-RK3 (rk3.ssp_rk3_step,
the baseline) at dt ~ dx^(5/3), so its time error (~dt^3 ~ dx^5) stays below the space error at every grid.
  adv1d+-   pure advection in x (nu = 0), both velocity signs (the upwind switch), N = 16, 32, 64: observed order >= 4.5
            (linear upwind-5)
  diff1d    pure diffusion (U = 0, nu = 2e-3), N = 16, 32, 64: observed order >= 1.9.  The diffusion is SECOND order,
            by construction the same as the flow solver's: the 4th-order face derivative G4 (the point-value formula) in a
            finite-volume flux difference gives d_x(rho_f G4 c) = (rho c_x)_x + O(dx^2) -- exactly JAX-Fluids' CENTRAL4
            dissipative fluxes (viscous, heat), which test_lk_transport matches to 1e-14.  Recorded, not hidden.
  adv2d / diff2d   rho = 1, box [0,1) x [0,2) x (5 cells), c = 1/2 + 0.3 exp(-nu (4 pi^2 + pi^2) t) sin(2 pi (x - U t))
            cos(pi (y - V t)), N = 16, 32, 64 (N x 2N x 5), t = 0.25: (U, V) = (0.7, -0.4), nu = 0 -> order >= 4.5;
            U = V = 0, nu = 2e-3 -> order >= 1.9.  (The operator is linear: the two parts add.)
  mass      variable rho(x, y) (static), divergence-free mass flux: int rho c dV conserved to 1e-13 relative
  const     c = 1 with that rho and mass flux: stays 1 to 1e-12 (consistency of the upwind / central pair when m is
            discretely divergence-free)
  entropy   lk_dye.entropy: S of c in {0, 1} is 0; S of uniform c* = -c* ln c* int rho"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
sys.path.insert(0, SI)
import numpy as np  # noqa: E402
import lk_dye as D  # noqa: E402
from integrators.baseline.rk3 import ssp_rk3_step  # noqa: E402

RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-8s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def grid(N, ny_fac=2, nz=5):
    nx, ny = N, ny_fac * N
    dx = (1.0 / nx, float(ny_fac) / ny, 4.0 / nx)
    x = (np.arange(nx) + 0.5) * dx[0]
    y = (np.arange(ny) + 0.5) * dx[1]
    X, Y = np.meshgrid(x, y, indexing="ij")
    return (X[:, :, None] * np.ones(nz), Y[:, :, None] * np.ones(nz)), dx


def flow_state(rho, vx, vy):
    z = 0.0 * rho
    return np.stack([rho, rho * vx, rho * vy, z, 10.0 / (2.0 / 3.0) + z])


def run(N, U, V, nu, T, two_d=True):
    (X, Y), dx = grid(N)
    ky = math.pi if two_d else 0.0
    ex = lambda t: 0.5 + 0.3 * math.exp(-nu * (4 * math.pi ** 2 + ky ** 2) * t) * np.sin(2 * math.pi * (X - U * t)) * \
        np.cos(ky * (Y - V * t))                                                       # noqa: E731
    rho = np.ones_like(X)
    u = flow_state(rho, U + 0 * X, V + 0 * X)
    q = rho * ex(0.0)
    # dt ~ dx^(5/3): the RK3 time error (~dt^3) then falls like dx^5, below the spatial error at every N
    h = min(dx[0], dx[1])
    dt = 0.05 * h * (16.0 * h) ** (2.0 / 3.0) / max(abs(U) + abs(V), 1e-3)
    dt = min(dt, 0.1 * h ** 2 / max(nu, 1e-300))
    n = int(math.ceil(T / dt))
    dt = T / n
    f = lambda qq: D.rhs(np, u, qq, dx, nu)                                            # noqa: E731
    for _ in range(n):
        q = ssp_rk3_step(f, q, dt)
    return D.l2(np, q[:, :, 0], ex(T)[:, :, 0], dx[0] * dx[1]), n


def order(errs):
    return [math.log(errs[i] / errs[i + 1], 2) for i in range(len(errs) - 1)]


def main():
    nu = 2e-3
    for U in (0.9, -0.9):
        e1 = [run(N, U, 0.0, 0.0, 0.25, two_d=False)[0] for N in (16, 32, 64)]
        o1 = order(e1)
        check("adv1d" + ("+" if U > 0 else "-"), min(o1) >= 4.5, errors=["%.2e" % e for e in e1],
              orders=["%.2f" % o for o in o1])
    e1 = [run(N, 0.0, 0.0, nu, 0.25, two_d=False)[0] for N in (16, 32, 64)]
    o1 = order(e1)
    check("diff1d", min(o1) >= 1.9, errors=["%.2e" % e for e in e1], orders=["%.2f" % o for o in o1])
    for nm, U, V, nn, want in (("adv2d", 0.7, -0.4, 0.0, 4.5), ("diff2d", 0.0, 0.0, nu, 1.9)):
        e2 = [run(N, U, V, nn, 0.25)[0] for N in (16, 32, 64)]
        o2 = order(e2)
        check(nm, min(o2) >= want, errors=["%.2e" % e for e in e2], orders=["%.2f" % o for o in o2])
    (X, Y), dx = grid(32)
    rho = 1.0 + 0.3 * np.sin(2 * math.pi * X) * np.cos(math.pi * Y)
    # a divergence-free MASS flux on the discrete level: rho v from a stream function psi, m_x = d_y psi, m_y = -d_x psi
    # with the same face operators -> choose rho u at cells such that face4(rho u) is discretely divergence-free: use a
    # mass flux that is uniform in its own direction (m_x = m_x(y), m_y = m_y(x))
    mx = 0.5 + 0.2 * np.cos(math.pi * Y)
    my = 0.3 * np.sin(2 * math.pi * X)
    u = np.stack([rho, mx, my, 0 * rho, 15.0 + 0 * rho])
    q = rho * (0.5 + 0.4 * np.sin(2 * math.pi * X) * np.sin(math.pi * Y))
    m0 = float(np.sum(q))
    f = lambda qq: D.rhs(np, u, qq, dx, nu)                                            # noqa: E731
    for _ in range(200):
        q = ssp_rk3_step(f, q, 0.002)
    check("mass", abs(float(np.sum(q)) - m0) / abs(m0) < 1e-13, rel=abs(float(np.sum(q)) - m0) / abs(m0))
    q1 = rho.copy()
    for _ in range(200):
        q1 = ssp_rk3_step(f, q1, 0.002)
    check("const", float(np.max(np.abs(q1 / rho - 1.0))) < 1e-12, max_dev=float(np.max(np.abs(q1 / rho - 1.0))))
    dV = dx[0] * dx[1] * dx[2]
    s01 = D.entropy(np, rho, np.where(X < 0.5, 0.0, 1.0), dV)[0]
    cs = 0.3
    s_u = D.entropy(np, rho, cs + 0 * rho, dV)[0]
    want = -cs * math.log(cs) * float(np.sum(rho)) * dV
    check("entropy", s01 == 0.0 and abs(s_u - want) < 1e-13 * abs(want), S01=s01, S_uniform=s_u, want=want)
    bad = [k for k, v in RES.items() if not v["ok"]]
    print("test_lk_dye: %d checks, failed %s" % (len(RES), bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
