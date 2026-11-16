"""hl_diag.py -- HERMES-long diagnostics from the CONSERVED state u = (rho, rho u, rho v, rho w, E), (5, N, N, N),
index [x, y, z], box [0, 1)^3, cell centres (i + 1/2)/N, h = 1/N (grid_study's state).  numpy or jax.numpy.
Reuses repro_diag (CENTRAL4 gradients, spectra, Helmholtz, planes, block means, structure functions) unchanged.
Raw (dimensional) values here; the TGV paper scaling is applied by hl_run (spec 3).
Truth-convention columns (*_c2): 2nd-order central differences exactly as grid_study.make_diag (enstrophy = <|w|^2>,
eps_visc = <mu (2 S:S - (2/3) theta^2)>) for the information-only comparison with the stored truth scalars (rule 2)."""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)
import repro_diag as D            # noqa: E402

C4 = D.C4
KH_TC, KH_TH = 1.0, 4.0


def prim(xp, u, g, R):
    rho = u[0]
    vel = u[1:4] / rho
    p = (g - 1.0) * (u[4] - 0.5 * rho * xp.sum(vel * vel, axis=0))
    return rho, vel, p, p / (rho * R)


def _c2(xp, f, ax, h):
    return (xp.roll(f, -1, axis=ax) - xp.roll(f, 1, axis=ax)) / (2.0 * h)


def _truth_compare(xp, vel, h, mu):
    G = [[_c2(xp, vel[i], j, h) for j in range(3)] for i in range(3)]
    th = G[0][0] + G[1][1] + G[2][2]
    om = xp.stack([G[2][1] - G[1][2], G[0][2] - G[2][0], G[1][0] - G[0][1]])
    SS = sum((0.5 * (G[i][j] + G[j][i])) ** 2 for i in range(3) for j in range(3))
    return dict(enstrophy_c2=xp.mean(xp.sum(om * om, axis=0)),
                eps_visc_c2=xp.mean(mu * (2.0 * SS - (2.0 / 3.0) * th * th)))


def common(xp, u, h, g, R, mu):
    rho, vel, p, T = prim(xp, u, g, R)
    c = xp.sqrt(g * p / rho)
    q2 = xp.sum(vel * vel, axis=0)
    G = D.grad_u(xp, vel, h)
    th, om = D.theta_omega(xp, G)
    om2 = xp.sum(om * om, axis=0)
    mach = xp.sqrt(q2) / c
    dV = h ** 3
    rm = xp.mean(rho)
    out = dict(Ek=xp.mean(0.5 * rho * q2), omega2=xp.mean(om2), theta2=xp.mean(th * th),
               theta_rms=xp.sqrt(xp.mean(th * th)), omega_max=xp.sqrt(xp.max(om2)), mach_max=xp.max(mach),
               mach_mean=xp.mean(mach), pwork=xp.mean(p * th), eps_s=xp.mean(mu * om2),
               eps_c=(4.0 / 3.0) * xp.mean(mu * th * th), rho_rms=xp.sqrt(xp.mean((rho - rm) ** 2)), rho_mean=rm,
               u_rms=xp.sqrt(xp.mean(q2) / 3.0), urms=xp.sqrt(xp.mean(q2)),
               urms_rhow=xp.sqrt(xp.mean(rho * q2)) / xp.sqrt(rm),
               mass=xp.sum(rho) * dV, momx=xp.sum(u[1]) * dV, momy=xp.sum(u[2]) * dV, momz=xp.sum(u[3]) * dV,
               Etot=xp.sum(u[4]) * dV, T_min=xp.min(T), T_max=xp.max(T), rho_min=xp.min(rho), rho_max=xp.max(rho),
               p_min=xp.min(p), p_max=xp.max(p))
    out["eps"] = out["eps_s"] + out["eps_c"]
    out["enstrophy_half"] = 0.5 * out["omega2"]
    out["omega_rms_mag"] = xp.sqrt(out["omega2"])
    out.update(_truth_compare(xp, vel, h, mu))
    return out, (rho, vel, p, T, om, th)


def kh_extra(xp, u, h, g, R):
    rho, vel, p, T = prim(xp, u, g, R)
    N = rho.shape[0]
    yc = (xp.arange(N) + 0.5) / N
    w = xp.where(yc < 0.5, xp.exp(-4.0 * math.pi * xp.abs(yc - 0.25)), xp.exp(-4.0 * math.pi * xp.abs(yc - 0.75)))
    W = w[None, :, None] * xp.ones_like(rho)
    v = vel[1]
    Sd = xp.sum(W)
    M = 2.0 * xp.sqrt((xp.sum(v * xp.sin(4.0 * math.pi * yc)[:, None, None] * W) / Sd) ** 2 +
                      (xp.sum(v * xp.cos(4.0 * math.pi * yc)[:, None, None] * W) / Sd) ** 2)
    KEy = 0.5 * rho * v * v
    Tb = xp.mean(T, axis=(0, 2))
    sT = (Tb - KH_TC) / (KH_TH - KH_TC)
    return dict(M=M, KEy_max=xp.max(KEy), KEy_mean=xp.mean(KEy),
                mixing_width_T_10_90=xp.sum((sT > 0.1) & (sT < 0.9)) * h / 2.0)


def prim_stack(xp, u, g, R):
    rho, vel, p, T = prim(xp, u, g, R)
    return xp.concatenate([rho[None], vel, p[None]]), T


def spectra(xp, u, case, g, R):
    P, T = prim_stack(xp, u, g, R)
    s = D.spectra(xp, P, "TGV" if case == "TGV" else "KH")
    N = T.shape[0]
    KX, KY, KZ = D.kgrid(xp, N)
    idx = D.shell_index(xp, N, KX ** 2 + KY ** 2 + KZ ** 2)
    s["E_T"] = D.shell_sum(xp, 0.5 * xp.abs(xp.fft.fftn(T) / float(N) ** 3) ** 2, idx, D.nbins3(N))
    return s


def tgv_planes(xp, u, h, g, R):
    rho, vel, p, T = prim(xp, u, g, R)
    G = D.grad_u(xp, vel, h)
    th, om = D.theta_omega(xp, G)
    return dict(y_omega_y=D.face_plane(xp, om[1], 1), y_u=D.face_plane(xp, vel[0], 1),
                y_w=D.face_plane(xp, vel[2], 1), y_theta=D.face_plane(xp, th, 1), thetap=xp.sqrt(xp.mean(th * th)),
                x_umag=D.face_plane(xp, xp.sqrt(xp.sum(vel * vel, axis=0)), 0),
                x_omag=D.face_plane(xp, xp.sqrt(xp.sum(om * om, axis=0)), 0))


def tgv_line_x(xp, u, g, R):
    """u, u_c, u_s (x-components) along x on the line y = z = 1/2 (4-cell mean)"""
    rho, vel, p, T = prim(xp, u, g, R)
    ux, uc, us = D.helmholtz_x_fields(xp, vel)

    def line(f):
        return D.face_plane(xp, D.face_plane(xp, f, 1), 1)          # mean over y layers, then z layers -> [x]
    return dict(u=line(ux), uc=line(uc), us=line(us))


def kh_fields(xp, u, h, g, R):
    rho, vel, p, T = prim(xp, u, g, R)
    G = D.grad_u(xp, vel, h)
    _, om = D.theta_omega(xp, G)
    omm = xp.sqrt(xp.sum(om * om, axis=0))
    out = {}
    for nm, f in (("rho", rho), ("T", T)):
        out.update({"%s_xm" % nm: f[0], "%s_xp" % nm: f[-1], "%s_ym" % nm: f[:, 0], "%s_yp" % nm: f[:, -1],
                    "%s_zm" % nm: f[:, :, 0], "%s_zp" % nm: f[:, :, -1]})
    for nm, f in (("rho", rho), ("T", T), ("v", vel[1]), ("omag", omm)):
        out["%s_x05" % nm] = D.face_plane(xp, f, 0)
        out["%s_y05" % nm] = D.face_plane(xp, f, 1)
        out["%s_z05" % nm] = D.face_plane(xp, f, 2)
    return out


def snap(xp, u, g, R, m):
    rho, vel, p, T = prim(xp, u, g, R)
    return xp.stack([D.block_mean(xp, f, m) for f in (rho, vel[0], vel[1], vel[2], p, T)])


def transverse(xp, u, g, R):
    P, _ = prim_stack(xp, u, g, R)
    return D.transverse_spectra(xp, P)


def sf_m(xp, u, m):
    return D.structure_m(xp, u[1:4] / u[0], m)
