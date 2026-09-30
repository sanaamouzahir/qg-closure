"""Derived fields from the primitive variables.

    c      = sqrt(gamma p / rho)                                   ideal gas
    M      = |v| / c
    theta  = div v, fourth-order central differences, periodic     f'_j = (-f_{j+2}+8f_{j+1}-8f_{j-1}+f_{j-2})/(12 dx), error dx^4 f^(5)/30
    S      = exp(-beta |grad rho| / max |grad rho|)                numerical Schlieren, beta sets the contrast
    shell mean <f>(r): mean over the cells with |r_i - r| <= dx/2 (min/max envelope optional)
"""
import numpy as np


def d4(f, axis, dx):
    return (-np.roll(f, -2, axis) + 8 * np.roll(f, -1, axis) - 8 * np.roll(f, 1, axis) + np.roll(f, 2, axis)) / (12 * dx)


def sound_speed(F, run):
    return np.sqrt(run["gamma"] * F["p"] / F["rho"])


def mach(F, run):
    return np.sqrt(F["u"] ** 2 + F["v"] ** 2 + F["w"] ** 2) / sound_speed(F, run)


def dilatation(F):
    dx = F["dx"]
    return d4(F["u"], 0, dx) + d4(F["v"], 1, dx) + d4(F["w"], 2, dx)


def grad_rho_mag(F):
    dx = F["dx"]
    g = [d4(F["rho"], a, dx) for a in range(3)]
    return np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)


def schlieren(F, beta=15.0):
    g = grad_rho_mag(F)
    return np.exp(-beta * g / max(g.max(), 1e-300))


def radius(F, centre=None):
    x, y, z = F["x"], F["y"], F["z"]
    if centre is None:
        b = F["box"]
        centre = (0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5]))
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    return np.sqrt((X - centre[0]) ** 2 + (Y - centre[1]) ** 2 + (Z - centre[2]) ** 2), (X, Y, Z), centre


def radial_velocity(F, XYZ, centre, r):
    X, Y, Z = XYZ
    return (F["u"] * (X - centre[0]) + F["v"] * (Y - centre[1]) + F["w"] * (Z - centre[2])) / np.maximum(r, 1e-300)


def shell_stats(r, f, dx, rmax=None):
    rmax = r.max() if rmax is None else rmax
    edges = np.arange(0, rmax + dx, dx)
    idx = np.clip(np.digitize(r.ravel(), edges) - 1, 0, len(edges) - 2)
    fv = f.ravel()
    cnt = np.bincount(idx, minlength=len(edges) - 1)
    mean = np.bincount(idx, fv, minlength=len(edges) - 1) / np.maximum(cnt, 1)
    mn = np.full(len(edges) - 1, np.inf); mx = np.full(len(edges) - 1, -np.inf)
    np.minimum.at(mn, idx, fv); np.maximum.at(mx, idx, fv)
    rc = 0.5 * (edges[1:] + edges[:-1])
    ok = cnt > 0
    return rc[ok], mean[ok], mn[ok], mx[ok]


def mid_slice(f, axis=2):
    """mid-plane slice returned as (rows = y, cols = x) for imshow with origin='lower'."""
    n = f.shape[axis]
    sl = np.take(f, n // 2, axis=axis)
    return sl.T


def velocity_gradient(F):
    """G[i][j] = d v_i / d x_j with fourth-order periodic differences."""
    dx = F["dx"]
    return [[d4(F[c], a, dx) for a in range(3)] for c in ("u", "v", "w")]


def q_criterion(F):
    """Q = (||Omega||^2 - ||S||^2)/2, S and Omega the symmetric and antisymmetric parts of grad v (Hunt, Wray & Moin 1988)."""
    G = velocity_gradient(F)
    S2 = 0.0; O2 = 0.0
    for i in range(3):
        for j in range(3):
            s = 0.5 * (G[i][j] + G[j][i]); o = 0.5 * (G[i][j] - G[j][i])
            S2 = S2 + s * s; O2 = O2 + o * o
    return 0.5 * (O2 - S2)


def vorticity_mag(F):
    G = velocity_gradient(F)
    ox = G[2][1] - G[1][2]; oy = G[0][2] - G[2][0]; oz = G[1][0] - G[0][1]
    return np.sqrt(ox ** 2 + oy ** 2 + oz ** 2)


def slice_at(f, axis, index):
    """plane `index` normal to `axis`, returned as (rows = second in-plane axis, cols = first) for imshow origin='lower'."""
    return np.take(f, index, axis=axis).T
