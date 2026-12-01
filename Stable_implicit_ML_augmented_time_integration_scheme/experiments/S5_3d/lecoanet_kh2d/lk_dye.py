"""lk_dye.py -- the passive dye of Lecoanet et al. (Eq. 3-4): d_t(rho c) = -div(rho c u) + div(rho nu_dye grad c), carried
by the VALIDATION runs only (ruling 3): it is integrated next to the flow state in the reference stepper (RK3 on the
augmented state [u (5 fields), rho c]); the flow RHS, the heat operator, HERM, ARK and every cost path never see it.
Discretisation (finite volume, periodic, face i+1/2 stored at index i), chosen to match the flow solver's stencil orders:
  mass flux       m_a = CENTRAL4 face value of (rho u_a)         (-1, 9, 9, -1)/16
  face dye        linear upwind-5 by the sign of m_a              (2, -13, 47, 27, -3)/60 (the E31 / KH flow's UPWIND5)
  diffusion       nu_dye rho_f G4_a c, rho_f CENTRAL4, G4 = (1, -27, 27, -1)/(24 dx_a)  (the heat-flux stencils)
  d_t(rho c) = -sum_a [F_a(i+1/2) - F_a(i-1/2)] / dx_a,  F_a = m_a c_f - nu_dye rho_f G4_a c
Conservative: the dye mass int rho c dV is preserved to round-off.  The mass flux is NOT the HLLC flux of the flow's
continuity equation, so c = const is preserved only to the O(dx^4) consistency error (recorded by the runs as
'dye_consistency', from a second scalar started at c = 1).  Backend-generic (xp = numpy / jax.numpy); no jax at import."""
import math


def face4(xp, a, ax):
    return (-xp.roll(a, 1, ax) + 9.0 * a + 9.0 * xp.roll(a, -1, ax) - xp.roll(a, -2, ax)) / 16.0


def grad4(xp, a, ax, d):
    return (xp.roll(a, 1, ax) - 27.0 * a + 27.0 * xp.roll(a, -1, ax) - xp.roll(a, -2, ax)) / (24.0 * d)


def up5(xp, c, ax, m):
    """face value at i+1/2: left-biased where m >= 0, right-biased where m < 0"""
    r = lambda k: xp.roll(c, -k, ax)                                    # noqa: E731  c_{i+k}
    cl = (2.0 * r(-2) - 13.0 * r(-1) + 47.0 * c + 27.0 * r(1) - 3.0 * r(2)) / 60.0
    cr = (-3.0 * r(-1) + 27.0 * c + 47.0 * r(1) - 13.0 * r(2) + 2.0 * r(3)) / 60.0
    return xp.where(m >= 0.0, cl, cr)


def rhs(xp, u, q, dx, nu_dye):
    """d_t(rho c) for the conservative flow state u (5, nx, ny, nz) and the dye q = rho c (nx, ny, nz)"""
    rho = u[0]
    c = q / rho
    out = xp.zeros_like(q)
    for ax in range(3):
        if u.shape[1 + ax] == 1:
            continue
        m = face4(xp, u[1 + ax], ax)
        F = m * up5(xp, c, ax, m) - nu_dye * face4(xp, rho, ax) * grad4(xp, c, ax, dx[ax])
        out = out - (F - xp.roll(F, 1, ax)) / dx[ax]
    return out


def make_aug(f, dx, nu_dye, jnp, nq=1):
    """the augmented RHS for [u (5), q_1 .. q_nq]: (f(u), dye rhs of each q with the same u)"""
    def faug(U):
        u = U[:5]
        out = [f(u)]
        for k in range(nq):
            out.append(rhs(jnp, u, U[5 + k], dx, nu_dye)[None])
        return jnp.concatenate(out, axis=0)
    return faug


def entropy(np, rho, c, dV):
    """S = int rho (-c ln c) dV (Eq. 5); c <= 0 contributes 0 (the -c ln c -> 0 limit); returns (S, c_min, c_max)"""
    cc = np.where(c > 0.0, c, 1.0)
    s = np.where(c > 0.0, -cc * np.log(cc), 0.0)
    return float(np.sum(rho * s) * dV), float(np.min(c)), float(np.max(c))


def l2(np, a, b, dA):
    """the paper's e(X, Y) = [int (c_X - c_Y)^2 dV]^(1/2) over the 2-D domain (dA = dx dy)"""
    return float(math.sqrt(float(np.sum((a - b) ** 2)) * dA))
