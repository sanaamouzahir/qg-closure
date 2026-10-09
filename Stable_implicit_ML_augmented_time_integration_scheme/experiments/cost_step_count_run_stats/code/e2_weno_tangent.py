"""STABLE-TANGENT VARIANT (coordinator decision 2026-09-25; production, behind the explicit flag
build_residual(..., stable_tangent=True); default OFF).  Root cause and evidence: diag/tangent/FINDING.md.
A cancellation-free tangent for
JAX-Fluids' WENO5-Z reconstruction, attached with jax.custom_jvp to ONE reconstruction-stencil instance.
JAX-Fluids is not modified: the patch replaces the bound method on the instance held by our residual object.

Primal: the original WENO5Z.reconstruct_xi (called unchanged inside the custom_jvp primal).
Tangent (algebraically identical to the stock JVP of the same float formula):
    beta_k, tau = |beta_0 - beta_2|, alpha_k = d_k (1 + tau/(beta_k + eps)), S = sum alpha, omega_k = alpha_k / S
    dalpha_k = d_k (dtau - tau dbeta_k/(beta_k+eps)) / (beta_k+eps),   dtau = sign(beta_0 - beta_2)(dbeta_0 - dbeta_2)
    domega_k = ((sum_{j!=k} omega_j) dalpha_k - omega_k sum_{j!=k} dalpha_j) / S   [2026-10-08; was (dalpha_k - omega_k dS)/S,
        which cancels when omega_k -> 1 (flat stencil next to a jump); backup e2_weno_tangent.py.bak_20261008]
    dout = domega_0 (p_0 - p_1) + domega_2 (p_2 - p_1) + sum_k omega_k dp_k
using sum_k domega_k = 0 (exact) and the primal differences computed directly from the stencil:
    p_0 - p_1 = (u_0 - u_3)/3 - (u_1 - u_2),   p_2 - p_1 = (u_1 - u_4)/6 - (u_2 - u_3)/2.
The stock JVP forms sum_k domega_k p_k with |domega_k| up to ~1e14 (beta_k ~ eps = 1e-30 in near-flat
stencils) against p_k ~ O(1): the sum-zero cancellation leaves ~1e14 * 1e-16 absolute round-off, i.e. an O(1)
non-linear (rounding-dependent) error in the output tangent.  Measured by diag_tangent.py (stages / remedy).
"""
import jax
import jax.numpy as jnp


def patch_weno5z_tangent(rs):
    """Replace rs.reconstruct_xi (a WENO5Z instance) by a custom_jvp version.  Returns the original method."""
    orig = rs.reconstruct_xi
    assert type(rs).__name__ == "WENO5Z", type(rs).__name__
    dr = rs._dr
    eps = rs.eps
    cache = {}

    def build(axis, j):
        S_ = rs.s_[j][axis]

        @jax.custom_jvp
        def rec(buf):
            return orig(buf, axis, j)

        @rec.defjvp
        def rec_jvp(primals, tangents):
            (b,), (db,) = primals, tangents
            y = rec(b)
            u0, u1, u2, u3, u4 = [b[s] for s in S_]
            d0, d1, d2, d3, d4 = [db[s] for s in S_]
            A = ((u0 - 2 * u1 + u2, d0 - 2 * d1 + d2, u0 - 4 * u1 + 3 * u2, d0 - 4 * d1 + 3 * d2),
                 (u1 - 2 * u2 + u3, d1 - 2 * d2 + d3, u1 - u3, d1 - d3),
                 (u2 - 2 * u3 + u4, d2 - 2 * d3 + d4, 3 * u2 - 4 * u3 + u4, 3 * d2 - 4 * d3 + d4))
            beta = [13.0 / 12.0 * jnp.square(p) + 1.0 / 4.0 * jnp.square(q) for p, dp, q, dq in A]
            dbeta = [13.0 / 6.0 * p * dp + 0.5 * q * dq for p, dp, q, dq in A]
            x = beta[0] - beta[2]
            tau = jnp.abs(x)
            dtau = jnp.sign(x) * (dbeta[0] - dbeta[2])
            den = [bk + eps for bk in beta]
            al = [dr[k] * (1.0 + tau / den[k]) for k in range(3)]
            dal = [dr[k] * (dtau - tau * dbeta[k] / den[k]) / den[k] for k in range(3)]
            S = al[0] + al[1] + al[2]
            dS = dal[0] + dal[1] + dal[2]
            om = [al[k] / S for k in range(3)]
            # (1 - omega_k) formed as the sum of the other weights: no cancellation as omega_k -> 1
            # (flat stencil next to a jump: al_k ~ 1/delta^2, dal_k ~ 1/delta^3).  2026-10-08, U1 step-line finding.
            dom = [((om[(k + 1) % 3] + om[(k + 2) % 3]) * dal[k]
                    - om[k] * (dal[(k + 1) % 3] + dal[(k + 2) % 3])) / S for k in range(3)]
            q0 = (u0 - u3) / 3.0 - (u1 - u2)
            q2 = (u1 - u4) / 6.0 - (u2 - u3) / 2.0
            cr = rs._cr
            dp = [cr[0][0] * d0 + cr[0][1] * d1 + cr[0][2] * d2,
                  cr[1][0] * d1 + cr[1][1] * d2 + cr[1][2] * d3,
                  cr[2][0] * d2 + cr[2][1] * d3 + cr[2][2] * d4]
            dy = dom[0] * q0 + dom[2] * q2 + (om[0] * dp[0] + om[1] * dp[1] + om[2] * dp[2])
            return y, dy

        return rec

    def new(buffer, axis, j, dx=None, **kwargs):
        k = (axis, j)
        if k not in cache:
            cache[k] = build(axis, j)
        return cache[k](buffer)

    new._e2_stable_tangent = True
    rs.reconstruct_xi = new
    return orig


def is_installed(rs) -> bool:
    return bool(getattr(rs.reconstruct_xi, "_e2_stable_tangent", False))


def install(R) -> str:
    """Install the stable tangent on residual R's convective reconstruction stencil.  Returns the rule now in
    effect, read back from the instance (never inferred from the request): 'stable_tangent' or raises."""
    ap = R.im.numerical_setup.active_physics
    assert ap.is_convective_flux, "stable_tangent requested for a set without convective flux"
    rs = R.ss.convective_flux_solver.reconstruction_stencil
    if not is_installed(rs):
        patch_weno5z_tangent(rs)
    assert is_installed(rs)
    return "stable_tangent"
