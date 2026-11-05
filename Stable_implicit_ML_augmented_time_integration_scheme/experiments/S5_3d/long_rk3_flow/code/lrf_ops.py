"""lrf_ops.py -- the diagnostics of the long RK3 flow runs, backend-generic (numpy or jax.numpy via xp).

Nothing here touches the numerics of the step.  The state is the E31 conserved state u = (rho, rho u, rho v, rho w, E),
shape (5, N, N, N), array axes (x, y, z) as JAX-Fluids stores them.  Temperature / sound speed come from
ml3d.fields3d.Fields (the case's own gamma and R, read from the context: the units contract), never re-derived here.

  velocity(u)              (u, v, w) = momentum / rho
  ddx(f, axis, d, xp)      4th-order central difference, periodic
  vorticity(u, dx, xp)     curl of the velocity, 4th-order central differences
  scalars(u, dx, F, xp)    the per-step scalar vector, names SCALAR_NAMES (domain volume 1: integrals = sums * dV)
  ke_spectrum(u)           shell-summed spectrum of sqrt(rho) u (numpy); sum_k E(k) = mean(0.5 rho |u|^2) (Parseval)
"""
import numpy as np

SCALAR_NAMES = ("kinetic_energy",     # sum 0.5 rho |u|^2 dV
                "enstrophy",          # sum 0.5 |omega|^2 dV
                "max_speed",          # max |u|
                "T_min", "T_max",     # cell temperature (Fields.temperature; T <= 0 clamped there, see p_min)
                "rho_min", "rho_max",
                "p_min",              # (gamma - 1)(E - 0.5 rho |u|^2), unclamped (admissibility)
                "mass",               # sum rho dV
                "total_energy",       # sum E dV
                "max_wave_speed")     # max(|u| + c)  (Fields.speed)


def velocity(u):
    return u[1] / u[0], u[2] / u[0], u[3] / u[0]


def ddx(f, axis, d, xp):
    """(-f[i+2] + 8 f[i+1] - 8 f[i-1] + f[i-2]) / (12 d), periodic"""
    return (-xp.roll(f, -2, axis) + 8.0 * xp.roll(f, -1, axis)
            - 8.0 * xp.roll(f, 1, axis) + xp.roll(f, 2, axis)) / (12.0 * d)


def vorticity(u, dx, xp):
    vx, vy, vz = velocity(u)
    dxx, dyy, dzz = (float(d) for d in dx)
    wx = ddx(vz, 1, dyy, xp) - ddx(vy, 2, dzz, xp)
    wy = ddx(vx, 2, dzz, xp) - ddx(vz, 0, dxx, xp)
    wz = ddx(vy, 0, dxx, xp) - ddx(vx, 1, dyy, xp)
    return wx, wy, wz


def pressure(u, gamma):
    ke = 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / u[0]
    return (gamma - 1.0) * (u[4] - ke)


def scalars(u, dx, F, xp):
    """the vector of SCALAR_NAMES at state u (F: ml3d.fields3d.Fields of the case)"""
    dV = float(dx[0]) * float(dx[1]) * float(dx[2])
    vx, vy, vz = velocity(u)
    v2 = vx * vx + vy * vy + vz * vz
    wx, wy, wz = vorticity(u, dx, xp)
    T = F.temperature(u)
    out = [xp.sum(0.5 * u[0] * v2) * dV,
           xp.sum(0.5 * (wx * wx + wy * wy + wz * wz)) * dV,
           xp.sqrt(xp.max(v2)),
           xp.min(T), xp.max(T),
           xp.min(u[0]), xp.max(u[0]),
           xp.min(pressure(u, F.g)),
           xp.sum(u[0]) * dV,
           xp.sum(u[4]) * dV,
           xp.max(F.speed(u))]
    return xp.stack(out)


def ke_spectrum(u):
    """(k, E(k)) for integer shells k = 0..kmax of q = sqrt(rho) (u, v, w): E(k) = sum over |k| in [k-1/2, k+1/2) of
    0.5 |q_hat|^2, q_hat = fftn(q) / N^3.  Parseval: sum_k E(k) = mean(0.5 rho |u|^2) = the kinetic energy (volume 1).
    Wavenumber in units of the box: physical wavenumber = 2 pi k."""
    u = np.asarray(u)
    N = u.shape[-1]
    s = np.sqrt(u[0])
    e = np.zeros(u.shape[1:])
    for i in (1, 2, 3):
        qh = np.fft.fftn(s * (u[i] / u[0])) / float(N ** 3)
        e += 0.5 * (qh.real ** 2 + qh.imag ** 2)
    k1 = np.fft.fftfreq(N) * N
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    shell = np.rint(np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)).astype(int)
    E = np.bincount(shell.ravel(), weights=e.ravel())
    return np.arange(E.size), E
