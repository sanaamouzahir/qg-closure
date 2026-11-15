"""repro_diag.py -- every on-device diagnostic of spec section 6, written once for xp = numpy (tests, post) and
xp = jax.numpy (inside jit, on the GPU).  Inputs are INTERIOR primitive fields prim = (rho, u, v, w, p), shape
(5, N, N, N), index order [x, y, z] (JAX-Fluids buffer order), cell centres x_i = lo + (i + 1/2) h.

Conventions (spec 6):
  <.> unweighted volume average over all N^3 cells (population: every cell of the periodic box; no mask exists).
  Gradients: CENTRAL4 on the periodic grid, d f/dx_i = [8 (f_{i+1} - f_{i-1}) - (f_{i+2} - f_{i-2})] / (12 h).
  FFT: f^(k) = N^-3 sum_x f(x) e^{-i k.x}, integer wavenumbers k (waves per box).
  Shells: k - 1/2 <= |k| < k + 1/2, k = 0 .. N/2 (S&M Eq. 16); modes with |k| >= N/2 + 1/2 (cube corners) are not in
  any written shell -- their energy is reported separately (corner remainder) so the Parseval check closes exactly.
  Helmholtz: u^_c = k (k . u^)/|k|^2, u^_s = u^ - u^_c, k = 0 in u^_s.
  Planes on cell faces (x = pi, y = pi for TGV; x, y, z = 0 for KH): mean of the two neighbouring cell layers.
"""
import math

C4 = "CENTRAL4: df/dx_i = [8 (f_{i+1} - f_{i-1}) - (f_{i+2} - f_{i-2})] / (12 h), periodic"


def d4(xp, f, ax, h):
    return (8.0 * (xp.roll(f, -1, axis=ax) - xp.roll(f, 1, axis=ax))
            - (xp.roll(f, -2, axis=ax) - xp.roll(f, 2, axis=ax))) / (12.0 * h)


def grad_u(xp, vel, h):
    """G[i][j] = d u_i / d x_j"""
    return [[d4(xp, vel[i], j, h) for j in range(3)] for i in range(3)]


def theta_omega(xp, G):
    th = G[0][0] + G[1][1] + G[2][2]
    om = xp.stack([G[2][1] - G[1][2], G[0][2] - G[2][0], G[1][0] - G[0][1]])
    return th, om


def mu_sutherland(xp, T):
    """the case-file lambda (spec 3.2): (1/400) 1.40417 T^1.5 / (T + 0.40417); mu(1) = 1/400"""
    return (1.0 / 400.0) * 1.40417 * T ** 1.5 / (T + 0.40417)


# ------------------------------------------------------------------------------------------------ scalars
def tgv_scalars(xp, prim, h, gamma, R):
    rho, vel, p = prim[0], prim[1:4], prim[4]
    T = p / (rho * R)
    c = xp.sqrt(gamma * p / rho)
    q2 = xp.sum(vel * vel, axis=0)
    G = grad_u(xp, vel, h)
    th, om = theta_omega(xp, G)
    om2 = xp.sum(om * om, axis=0)
    mu = mu_sutherland(xp, T)
    dV = h ** 3
    eps_s = xp.mean(mu * om2)
    eps_c = (4.0 / 3.0) * xp.mean(mu * th * th)
    rm = xp.mean(rho)
    mach = xp.sqrt(q2) / c
    E = p / (gamma - 1.0) + 0.5 * rho * q2
    return dict(Ek=xp.mean(0.5 * rho * q2), pwork=xp.mean(p * th), eps_s=eps_s, eps_c=eps_c, eps=eps_s + eps_c,
                omega2=xp.mean(om2), theta2=xp.mean(th * th),
                u_rms=xp.sqrt(xp.mean(q2) / 3.0), u_rms_mag=xp.sqrt(xp.mean(q2)),
                omega_rms=xp.sqrt(xp.mean(om2) / 3.0), rho_rms=xp.sqrt(xp.mean((rho - rm) ** 2)),
                theta_rms=xp.sqrt(xp.mean(th * th)),
                omega_max=xp.sqrt(xp.max(om2)), mach_max=xp.max(mach), mach_mean=xp.mean(mach),
                mass=xp.sum(rho) * dV, momx=xp.sum(rho * vel[0]) * dV, momy=xp.sum(rho * vel[1]) * dV,
                momz=xp.sum(rho * vel[2]) * dV, Etot=xp.sum(E) * dV,
                T_min=xp.min(T), T_max=xp.max(T), rho_min=xp.min(rho), rho_max=xp.max(rho),
                rho_mean=rm, p_min=xp.min(p), p_max=xp.max(p))


def kh_weights(xp, N):
    """(w(y), sin 4 pi x, cos 4 pi x) on the cell centres of [-1/2, 1/2]; spec 6.5 M definition"""
    yc = -0.5 + (xp.arange(N) + 0.5) / N
    w = xp.where(yc < 0.0, xp.exp(-4.0 * math.pi * xp.abs(yc + 0.25)), xp.exp(-4.0 * math.pi * xp.abs(yc - 0.25)))
    return w, xp.sin(4.0 * math.pi * yc), xp.cos(4.0 * math.pi * yc)   # x has the same centres as y


def kh_scalars(xp, prim, h, gamma):
    rho, vel, p = prim[0], prim[1:4], prim[4]
    N = rho.shape[0]
    c = xp.sqrt(gamma * p / rho)
    q2 = xp.sum(vel * vel, axis=0)
    G = grad_u(xp, vel, h)
    th, om = theta_omega(xp, G)
    om2 = xp.sum(om * om, axis=0)
    w, sx, cx = kh_weights(xp, N)
    W = w[None, :, None] * xp.ones_like(rho)
    v = vel[1]
    Sd = xp.sum(W)
    Ss = xp.sum(v * sx[:, None, None] * W)
    Sc = xp.sum(v * cx[:, None, None] * W)
    M = 2.0 * xp.sqrt((Ss / Sd) ** 2 + (Sc / Sd) ** 2)
    KEy = 0.5 * rho * v * v
    mach = xp.sqrt(q2) / c
    dV = h ** 3
    E = p / (gamma - 1.0) + 0.5 * rho * q2
    return dict(urms=xp.sqrt(xp.mean(q2)), urms_rhow=xp.sqrt(xp.mean(rho * q2)) / xp.sqrt(xp.mean(rho)),
                mach_mean=xp.mean(mach), mach_max=xp.max(mach), M=M, KEy_max=xp.max(KEy), KEy_mean=xp.mean(KEy),
                Ek=xp.mean(0.5 * rho * q2), enstrophy=xp.mean(om2), omega_max=xp.sqrt(xp.max(om2)),
                theta_rms=xp.sqrt(xp.mean(th * th)), mix=xp.mean((rho - 1.0) * (2.0 - rho)),
                mass=xp.sum(rho) * dV, momx=xp.sum(rho * vel[0]) * dV, momy=xp.sum(rho * vel[1]) * dV,
                momz=xp.sum(rho * vel[2]) * dV, Etot=xp.sum(E) * dV,
                rho_min=xp.min(rho), rho_max=xp.max(rho), p_min=xp.min(p), p_max=xp.max(p))


# ------------------------------------------------------------------------------------------------ spectra
def kgrid(xp, N):
    k1 = xp.fft.fftfreq(N, 1.0 / N)
    KX, KY, KZ = xp.meshgrid(k1, k1, k1, indexing="ij")
    return KX, KY, KZ


def shell_index(xp, N, K2):
    """floor(|k| + 1/2): shell k holds k - 1/2 <= |k| < k + 1/2"""
    return xp.floor(xp.sqrt(K2) + 0.5).astype(xp.int32).ravel()


def nbins3(N):
    return int(math.floor(math.sqrt(3.0) * N / 2.0 + 0.5)) + 1


def shell_sum(xp, e, idx, nb):
    if getattr(xp, "__name__", "") == "numpy":
        return xp.bincount(idx, weights=xp.real(e).ravel(), minlength=nb)[:nb].astype(xp.float64)
    return xp.zeros(nb).at[idx].add(xp.real(e).ravel())


def helmholtz(xp, Fh, KX, KY, KZ):
    """(Fc, Fs) of a 3-component Fourier field; k = 0 in Fs"""
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    kd = KX * Fh[0] + KY * Fh[1] + KZ * Fh[2]
    s = xp.where(K2 > 0, kd / xp.where(K2 > 0, K2, 1.0), 0.0)
    Fc = xp.stack([KX * s, KY * s, KZ * s])
    return Fc, Fh - Fc


def spectra(xp, prim, case):
    """dict of full shell arrays (length nbins3(N)) + the Parseval volume averages.  case 'TGV' | 'KH'."""
    rho, vel, p = prim[0], prim[1:4], prim[4]
    N = rho.shape[0]
    n3 = float(N) ** 3
    KX, KY, KZ = kgrid(xp, N)
    idx = shell_index(xp, N, KX ** 2 + KY ** 2 + KZ ** 2)
    nb = nbins3(N)

    def sh(e):
        return shell_sum(xp, e, idx, nb)

    def half2(F):
        return 0.5 * xp.sum(xp.abs(F) ** 2, axis=0)
    uh = xp.fft.fftn(vel, axes=(1, 2, 3)) / n3
    wv = xp.sqrt(rho)[None] * vel
    wh = xp.fft.fftn(wv, axes=(1, 2, 3)) / n3
    uc, us = helmholtz(xp, uh, KX, KY, KZ)
    rh = xp.fft.fftn(rho) / n3
    ph = xp.fft.fftn(p) / n3
    out = dict(E_u=sh(half2(uh)), E_sqrtrho_u=sh(half2(wh)), E_uc=sh(half2(uc)), E_us=sh(half2(us)))
    if case == "TGV":
        out.update(E_rho=sh(0.5 * xp.abs(rh) ** 2), E_p=sh(0.5 * xp.abs(ph) ** 2))
    else:
        wc, ws = helmholtz(xp, wh, KX, KY, KZ)
        out.update(E_wc=sh(half2(wc)), E_ws=sh(half2(ws)), Gamma_rho=sh(0.5 * xp.abs(rh) ** 2),
                   Pi_p=sh(0.5 * xp.abs(ph) ** 2))
    out.update(parseval_u=0.5 * xp.mean(xp.sum(vel * vel, axis=0)),
               parseval_sqrtrho_u=0.5 * xp.mean(xp.sum(wv * wv, axis=0)),
               parseval_rho=0.5 * xp.mean(rho * rho), parseval_p=0.5 * xp.mean(p * p))
    return out


SPEC_COLS = {"TGV": ("E_u", "E_sqrtrho_u", "E_uc", "E_us", "E_rho", "E_p"),
             "KH": ("E_u", "E_sqrtrho_u", "E_uc", "E_us", "E_wc", "E_ws", "Gamma_rho", "Pi_p")}


def helmholtz_x_fields(xp, vel):
    """real-space u (x-component), u_c, u_s from the 3-D FFT decomposition (Peng Fig. 7)"""
    N = vel.shape[1]
    KX, KY, KZ = kgrid(xp, N)
    uh = xp.fft.fftn(vel, axes=(1, 2, 3))
    uc, us = helmholtz(xp, uh, KX, KY, KZ)
    return vel[0], xp.real(xp.fft.ifftn(uc[0])), xp.real(xp.fft.ifftn(us[0]))


def transverse_spectra(xp, prim):
    """per z-plane 2-D FFT (N^-2), shells over |(kx, ky)|, z-averaged (S&M Fig. 11): (E_u, E_sqrtrho_u, nb2)"""
    rho, vel = prim[0], prim[1:4]
    N = rho.shape[0]
    k1 = xp.fft.fftfreq(N, 1.0 / N)
    KX, KY = xp.meshgrid(k1, k1, indexing="ij")
    idx = xp.floor(xp.sqrt(KX ** 2 + KY ** 2) + 0.5).astype(xp.int32).ravel()
    nb = int(math.floor(math.sqrt(2.0) * N / 2.0 + 0.5)) + 1
    uh = xp.fft.fft2(vel, axes=(1, 2)) / float(N) ** 2
    wh = xp.fft.fft2(xp.sqrt(rho)[None] * vel, axes=(1, 2)) / float(N) ** 2
    Pu = xp.mean(0.5 * xp.sum(xp.abs(uh) ** 2, axis=0), axis=2)
    Pw = xp.mean(0.5 * xp.sum(xp.abs(wh) ** 2, axis=0), axis=2)
    return shell_sum(xp, Pu, idx, nb), shell_sum(xp, Pw, idx, nb)


def structure_m(xp, vel, m):
    """(S2_L, S2_T) at separation m cells: average over the 3 axes; T also over the 2 perpendicular components"""
    sl, st = 0.0, 0.0
    for a in range(3):
        for b in range(3):
            d = xp.roll(vel[b], -m, axis=a) - vel[b]
            msq = xp.mean(d * d)
            if a == b:
                sl = sl + msq
            else:
                st = st + msq
    return sl / 3.0, st / 6.0


# ------------------------------------------------------------------------------------------------ planes / lines / blocks
def face_plane(xp, f, ax):
    """mean of cell layers N/2-1 and N/2 along ax (the plane x_ax = centre of the box, a cell face)"""
    N = f.shape[ax]
    a = xp.take(f, N // 2 - 1, axis=ax)
    b = xp.take(f, N // 2, axis=ax)
    return 0.5 * (a + b)


def centre_line_z(xp, f):
    """the line x = y = box centre, all z: mean of the 4 cells around it"""
    return face_plane(xp, face_plane(xp, f, 0), 0)


def block_mean(xp, f, m):
    """(N, N, N) -> (m, m, m) block averages"""
    N = f.shape[0]
    r = N // m
    return f.reshape(m, r, m, r, m, r).mean(axis=(1, 3, 5))


def tgv_planes(xp, prim, h):
    """every plane / line product of spec 6.3 at one time: dict name -> array"""
    vel = prim[1:4]
    G = grad_u(xp, vel, h)
    th, om = theta_omega(xp, G)
    q = xp.sqrt(xp.sum(vel * vel, axis=0))
    omm = xp.sqrt(xp.sum(om * om, axis=0))
    return dict(y_omega_y=face_plane(xp, om[1], 1), y_u=face_plane(xp, vel[0], 1), y_w=face_plane(xp, vel[2], 1),
                y_theta=face_plane(xp, th, 1), thetap=xp.sqrt(xp.mean(th * th)),
                x_umag=face_plane(xp, q, 0), x_omag=face_plane(xp, omm, 0))


def kh_fields(xp, prim, h):
    rho, vel = prim[0], prim[1:4]
    G = grad_u(xp, vel, h)
    _, om = theta_omega(xp, G)
    omm = xp.sqrt(xp.sum(om * om, axis=0))
    out = dict(rho_xm=rho[0], rho_xp=rho[-1], rho_ym=rho[:, 0], rho_yp=rho[:, -1], rho_zm=rho[:, :, 0],
               rho_zp=rho[:, :, -1])
    for nm, f in (("rho", rho), ("v", vel[1]), ("omag", omm)):
        out["%s_x0" % nm] = face_plane(xp, f, 0)
        out["%s_y0" % nm] = face_plane(xp, f, 1)
        out["%s_z0" % nm] = face_plane(xp, f, 2)
    return out
