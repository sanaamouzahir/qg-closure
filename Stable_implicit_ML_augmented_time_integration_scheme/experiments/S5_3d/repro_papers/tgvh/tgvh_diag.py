"""tgvh_diag.py -- the high-Re TGV diagnostics (spec 4), numpy or jax.numpy.  Reuses repro_diag (CENTRAL4 gradients,
spectra, face planes, block means) unchanged; adds the spec-4.1 scalars and the spec-4.3 planes.
Inputs: interior primitives (rho, u, v, w, p), (5, N, N, N), index order [x, y, z], cell centres (i + 1/2) h, h = 2 pi/N."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)
import repro_diag as D            # noqa: E402

C4 = D.C4


def scalars(xp, prim, h, gamma, R=1.0):
    rho, vel, p = prim[0], prim[1:4], prim[4]
    T = p / (rho * R)
    c = xp.sqrt(gamma * p / rho)
    q2 = xp.sum(vel * vel, axis=0)
    G = D.grad_u(xp, vel, h)
    th, om = D.theta_omega(xp, G)
    om2 = xp.sum(om * om, axis=0)
    mach = xp.sqrt(q2) / c
    dV = h ** 3
    E = p / (gamma - 1.0) + 0.5 * rho * q2
    return dict(K=xp.mean(0.5 * rho * q2), enstrophy=0.5 * xp.mean(om2), enstrophy_rho=0.5 * xp.mean(rho * om2),
                omega_max=xp.sqrt(xp.max(om2)), theta_rms=xp.sqrt(xp.mean(th * th)), pwork=xp.mean(p * th),
                mach_max=xp.max(mach), mach_mean=xp.mean(mach), u_rms=xp.sqrt(xp.mean(q2) / 3.0),
                mass=xp.sum(rho) * dV, momx=xp.sum(rho * vel[0]) * dV, momy=xp.sum(rho * vel[1]) * dV,
                momz=xp.sum(rho * vel[2]) * dV, Etot=xp.sum(E) * dV,
                rho_min=xp.min(rho), rho_max=xp.max(rho), p_min=xp.min(p), p_max=xp.max(p),
                T_min=xp.min(T), T_max=xp.max(T), p_mean=xp.mean(p))


def plane_quarter(xp, f, ax):
    """the plane x_ax = pi/2 (cell face between layers N/4 - 1 and N/4): two-cell mean"""
    N = f.shape[ax]
    return 0.5 * (xp.take(f, N // 4 - 1, axis=ax) + xp.take(f, N // 4, axis=ax))


def plane_zero(xp, f, ax):
    """the periodic face x_ax = 0 (= 2 pi), between layers N - 1 and 0: two-cell mean"""
    N = f.shape[ax]
    return 0.5 * (xp.take(f, N - 1, axis=ax) + xp.take(f, 0, axis=ax))


def planes(xp, prim, h):
    """|u|, |omega|, omega_z, rho, p on x = pi ([y, z]), z = pi/2 ([x, y]) and z = 0 ([x, y]); all two-cell means"""
    rho, vel, p = prim[0], prim[1:4], prim[4]
    G = D.grad_u(xp, vel, h)
    _, om = D.theta_omega(xp, G)
    fields = dict(umag=xp.sqrt(xp.sum(vel * vel, axis=0)), omag=xp.sqrt(xp.sum(om * om, axis=0)), omz=om[2],
                  rho=rho, p=p)
    out = {}
    for nm, f in fields.items():
        out["%s_xpi" % nm] = D.face_plane(xp, f, 0)
        out["%s_zpi2" % nm] = plane_quarter(xp, f, 2)
        out["%s_z0" % nm] = plane_zero(xp, f, 2)
    return out
