"""U1 section 2.1 - standalone reproducer (pure JAX + mpmath; no JAX-Fluids import).

One WENO5-Z cell face written exactly as in JAX-Fluids WENO5Z.reconstruct_xi (commit 819edcd):
  beta_k (Jiang-Shu), tau5 = |beta_0 - beta_2|, alpha_k = d_k (1 + tau5/(beta_k + eps)),
  one_alpha = 1/(alpha_0+alpha_1+alpha_2), omega_k = alpha_k*one_alpha, out = sum omega_k p_k,
  d = (1/10, 6/10, 3/10), eps = 1e-30, p_k with the float coefficients of WENO5Base._cr.
Stock JVP = jax.jvp of that function.  Stable JVP = custom_jvp with
  dout = domega_0 (p_0-p_1) + domega_2 (p_2-p_1) + sum omega_k dp_k,
  p_0-p_1 = (u0-u3)/3 - (u1-u2),  p_2-p_1 = (u1-u4)/6 - (u2-u3)/2   (differences taken from the cells).
Reference: the exact derivative of the SAME float formula (float64 constants taken exactly), 60 digits.
"""
import json
import sys

import numpy as np
import jax
import jax.numpy as jnp
import mpmath as mp

jax.config.update("jax_enable_x64", True)

D = (1 / 10, 6 / 10, 3 / 10)
CR = ((1 / 3, -7 / 6, 11 / 6), (-1 / 6, 5 / 6, 1 / 3), (1 / 3, 5 / 6, -1 / 6))
EPS = 1e-30


def betas(u0, u1, u2, u3, u4, sq=jnp.square):
    b0 = 13.0 / 12.0 * sq(u0 - 2 * u1 + u2) + 1.0 / 4.0 * sq(u0 - 4 * u1 + 3 * u2)
    b1 = 13.0 / 12.0 * sq(u1 - 2 * u2 + u3) + 1.0 / 4.0 * sq(u1 - u3)
    b2 = 13.0 / 12.0 * sq(u2 - 2 * u3 + u4) + 1.0 / 4.0 * sq(3 * u2 - 4 * u3 + u4)
    return b0, b1, b2


def polys(u0, u1, u2, u3, u4):
    p0 = CR[0][0] * u0 + CR[0][1] * u1 + CR[0][2] * u2
    p1 = CR[1][0] * u1 + CR[1][1] * u2 + CR[1][2] * u3
    p2 = CR[2][0] * u2 + CR[2][1] * u3 + CR[2][2] * u4
    return p0, p1, p2


def face(u):
    u0, u1, u2, u3, u4 = u[0], u[1], u[2], u[3], u[4]
    b0, b1, b2 = betas(u0, u1, u2, u3, u4)
    tau = jnp.abs(b0 - b2)
    a0 = D[0] * (1.0 + tau / (b0 + EPS))
    a1 = D[1] * (1.0 + tau / (b1 + EPS))
    a2 = D[2] * (1.0 + tau / (b2 + EPS))
    one = 1.0 / (a0 + a1 + a2)
    w0, w1, w2 = a0 * one, a1 * one, a2 * one
    p0, p1, p2 = polys(u0, u1, u2, u3, u4)
    return w0 * p0 + w1 * p1 + w2 * p2


face_stable = jax.custom_jvp(face)


@face_stable.defjvp
def _face_stable_jvp(primals, tangents):
    (u,), (du,) = primals, tangents
    y = face(u)
    u0, u1, u2, u3, u4 = [u[i] for i in range(5)]
    d0, d1, d2, d3, d4 = [du[i] for i in range(5)]
    A = ((u0 - 2 * u1 + u2, d0 - 2 * d1 + d2, u0 - 4 * u1 + 3 * u2, d0 - 4 * d1 + 3 * d2),
         (u1 - 2 * u2 + u3, d1 - 2 * d2 + d3, u1 - u3, d1 - d3),
         (u2 - 2 * u3 + u4, d2 - 2 * d3 + d4, 3 * u2 - 4 * u3 + u4, 3 * d2 - 4 * d3 + d4))
    beta = [13.0 / 12.0 * p * p + 1.0 / 4.0 * q * q for p, dp, q, dq in A]
    dbeta = [13.0 / 6.0 * p * dp + 0.5 * q * dq for p, dp, q, dq in A]
    x = beta[0] - beta[2]
    tau = jnp.abs(x)
    dtau = jnp.sign(x) * (dbeta[0] - dbeta[2])
    den = [b + EPS for b in beta]
    al = [D[k] * (1.0 + tau / den[k]) for k in range(3)]
    dal = [D[k] * (dtau - tau * dbeta[k] / den[k]) / den[k] for k in range(3)]
    one = 1.0 / (al[0] + al[1] + al[2])
    dS = dal[0] + dal[1] + dal[2]
    om = [a * one for a in al]
    dom = [(dal[k] - om[k] * dS) * one for k in range(3)]
    q0 = (u0 - u3) / 3.0 - (u1 - u2)
    q2 = (u1 - u4) / 6.0 - (u2 - u3) / 2.0
    dp = [CR[0][0] * d0 + CR[0][1] * d1 + CR[0][2] * d2,
          CR[1][0] * d1 + CR[1][1] * d2 + CR[1][2] * d3,
          CR[2][0] * d2 + CR[2][1] * d3 + CR[2][2] * d4]
    dy = dom[0] * q0 + dom[2] * q2 + (om[0] * dp[0] + om[1] * dp[1] + om[2] * dp[2])
    return y, dy


def jvp(f, u, v):
    return float(jax.jvp(f, (u,), (v,))[1])


# ---------------- 60-digit reference: exact derivative of the same float formula ----------------
mp.mp.dps = 60


def ref_jvp(u, v):
    M = lambda x: mp.mpf(float(x))
    Dm = [M(x) for x in D]
    C = [[M(x) for x in r] for r in CR]
    c1312, c14, e = M(13.0 / 12.0), M(1.0 / 4.0), M(EPS)
    U = [M(x) for x in u]
    V = [M(x) for x in v]
    # forward-mode dual numbers by hand (exact derivative of the coded formula)
    def lin(cs, idx, X):
        return sum(c * X[i] for c, i in zip(cs, idx))
    lins = (((1, -2, 1), (0, 1, 2), (1, -4, 3), (0, 1, 2)),
            ((1, -2, 1), (1, 2, 3), (1, -1), (1, 3)),
            ((1, -2, 1), (2, 3, 4), (3, -4, 1), (2, 3, 4)))
    B, dB = [], []
    for c1, i1, c2, i2 in lins:
        P, dP = lin(c1, i1, U), lin(c1, i1, V)
        Q, dQ = lin(c2, i2, U), lin(c2, i2, V)
        B.append(c1312 * P * P + c14 * Q * Q)
        dB.append(c1312 * 2 * P * dP + c14 * 2 * Q * dQ)
    x = B[0] - B[2]
    tau = abs(x)
    dtau = mp.sign(x) * (dB[0] - dB[2])
    A = [Dm[k] * (1 + tau / (B[k] + e)) for k in range(3)]
    dA = [Dm[k] * (dtau * (B[k] + e) - tau * dB[k]) / (B[k] + e) ** 2 for k in range(3)]
    S, dS = sum(A), sum(dA)
    W = [a / S for a in A]
    dW = [(dA[k] * S - A[k] * dS) / S ** 2 for k in range(3)]
    P = [C[0][0] * U[0] + C[0][1] * U[1] + C[0][2] * U[2],
         C[1][0] * U[1] + C[1][1] * U[2] + C[1][2] * U[3],
         C[2][0] * U[2] + C[2][1] * U[3] + C[2][2] * U[4]]
    dP = [C[0][0] * V[0] + C[0][1] * V[1] + C[0][2] * V[2],
          C[1][0] * V[1] + C[1][1] * V[2] + C[1][2] * V[3],
          C[2][0] * V[2] + C[2][1] * V[3] + C[2][2] * V[4]]
    out = sum(W[k] * P[k] for k in range(3))
    dout = sum(dW[k] * P[k] + W[k] * dP[k] for k in range(3))
    return dout, out, B, max(abs(t) for t in dW)


def main(seed=0):
    u = jnp.asarray(0.4 + np.array([2.0, -2.6, 0.4, -0.6, -0.5]) * 1e-14)
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(5); v /= np.linalg.norm(v)
    w = rng.standard_normal(5); w /= np.linalg.norm(w)
    v, w = jnp.asarray(v), jnp.asarray(w)
    out = {"u": [float(x) for x in u], "v": [float(x) for x in v], "w": [float(x) for x in w], "seed": seed,
           "jax": jax.__version__, "mpmath_dps": mp.mp.dps}
    yS, yT = float(face(u)), float(face_stable(u))
    out["primal_bitwise_equal"] = bool(np.float64(yS).tobytes() == np.float64(yT).tobytes())
    rv, _, B, maxdw = ref_jvp(u, v)
    rw, _, _, _ = ref_jvp(u, w)
    rvw, _, _, _ = ref_jvp(u, v + w)
    out["beta"] = [float(b) for b in B]
    out["max_abs_domega_exact"] = float(maxdw)
    for name, f in (("stock", face), ("stable", face_stable)):
        Jv, Jw, Jvw, J3v = jvp(f, u, v), jvp(f, u, w), jvp(f, u, v + w), jvp(f, u, 3.0 * v)
        out[name] = {
            "Jv": Jv, "Jw": Jw, "Jvw": Jvw, "J3v": J3v,
            "additivity_abs": abs(Jvw - Jv - Jw), "additivity_rel": abs(Jvw - Jv - Jw) / abs(Jv + Jw),
            "homogeneity_abs": abs(J3v - 3 * Jv), "homogeneity_rel": abs(J3v - 3 * Jv) / abs(3 * Jv),
            "err_vs_ref_Jv_rel": float(abs(mp.mpf(Jv) - rv) / abs(rv)),
            "err_vs_ref_Jw_rel": float(abs(mp.mpf(Jw) - rw) / abs(rw)),
            "err_vs_ref_Jvw_rel": float(abs(mp.mpf(Jvw) - rvw) / abs(rvw)),
        }
    out["ref"] = {"Jv": mp.nstr(rv, 25), "Jw": mp.nstr(rw, 25), "Jvw": mp.nstr(rvw, 25),
                  "additivity_ref_rel": float(abs(rvw - rv - rw) / abs(rv + rw))}
    return out


if __name__ == "__main__":
    res = main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    print(json.dumps(res, indent=1))
