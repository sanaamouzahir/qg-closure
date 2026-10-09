"""E9 pilot (JAX): the linearised acoustic operator L_ac in 3D and the factor solve by elimination.
State v = (drho, m_x, m_y, m_z, dE); background frozen at u_n, velocity zeroed in the Jacobian (parts B/C):
    d/dt drho = -sum_a D_a m_a,   d/dt m_a = -(gamma-1) D_a dE,   d/dt dE = -sum_a D_a (h m_a)
    h = gamma p / ((gamma-1) rho)   (internal energy: c^2 = (gamma-1) h exactly),  D_a = 6th-order central, periodic.
Factor (I - g (L_ac + K_E)) v = r, K_E = energy-row frozen-kappa heat in symmetric form D^{-1/2} L_k D^{-1/2},
D = rho c_v, L_k = the production frozen-kappa operator (e6_core.ScalarAny.Lk):
    rhs_E = r_E - g sum_a D_a (h r_m,a)
    S e   = e - g^2 (gamma-1) sum_a D_a (h D_a e) - g K_E e = rhs_E        (SPD; Jacobi-CG, jitted while_loop)
    m_a   = r_m,a - g (gamma-1) D_a e,   drho = r_rho - g sum_a D_a m_a
Verified in 1D (part C3) against a direct solve to <= 3.5e-13; e9_toy.py re-verifies this JAX version in 3D."""
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

C6 = (45.0 / 60.0, -9.0 / 60.0, 1.0 / 60.0)


def D6(v, ax, dx):
    """6th-order central derivative of a field v (spatial axes 0, 1, 2 of v) along ax."""
    out = jnp.zeros_like(v)
    for k, c in enumerate(C6, start=1):
        out = out + c * (jnp.roll(v, -k, ax) - jnp.roll(v, k, ax))
    return out / dx


def background(un, gamma):
    rho = un[0]
    ke = 0.5 * (un[1] ** 2 + un[2] ** 2 + un[3] ** 2) / rho
    p = (gamma - 1.0) * (un[4] - ke)
    h = gamma * p / ((gamma - 1.0) * rho)
    return rho, p, h


def make_ops(gamma, dx, heat_Lk=None):
    """Returns jitted (Lac, solve) closures.  heat_Lk(kf, y) = production frozen-kappa operator or None."""
    gm1 = gamma - 1.0

    def Lac(h, v):
        return jnp.stack([-(D6(v[1], 0, dx[0]) + D6(v[2], 1, dx[1]) + D6(v[3], 2, dx[2])),
                          -gm1 * D6(v[4], 0, dx[0]), -gm1 * D6(v[4], 1, dx[1]), -gm1 * D6(v[4], 2, dx[2]),
                          -(D6(h * v[1], 0, dx[0]) + D6(h * v[2], 1, dx[1]) + D6(h * v[3], 2, dx[2]))])

    def KE(kf, sD, e):
        if heat_Lk is None:
            return jnp.zeros_like(e)
        return heat_Lk(kf, e / sD) / sD

    def S(h, kf, sD, g, e):
        acc = jnp.zeros_like(e)
        for a in range(3):
            acc = acc + D6(h * D6(e, a, dx[a]), a, dx[a])
        return e - g * g * gm1 * acc - g * KE(kf, sD, e)

    def diagS(h, dK_over_D, g):
        s = jnp.zeros_like(h)
        for a in range(3):
            for k, c in enumerate(C6, start=1):
                s = s + (c / dx[a]) ** 2 * (jnp.roll(h, -k, a) + jnp.roll(h, k, a))
        return 1.0 + g * g * gm1 * s - g * dK_over_D

    def cg(h, kf, sD, dS, g, b, tol, maxit):
        bn = jnp.sqrt(jnp.sum(b * b))
        x = jnp.zeros_like(b)
        r = b
        z = r / dS
        p = z
        rz = jnp.sum(r * z)

        def cond(st):
            x, r, z, p, rz, k = st
            return (k < maxit) & (jnp.sqrt(jnp.sum(r * r)) > tol * bn) & (bn > 0)

        def body(st):
            x, r, z, p, rz, k = st
            q = S(h, kf, sD, g, p)
            al = rz / jnp.sum(p * q)
            x = x + al * p
            r = r - al * q
            z = r / dS
            rz2 = jnp.sum(r * z)
            p = z + (rz2 / rz) * p
            return (x, r, z, p, rz2, k + 1)
        x, r, z, p, rz, k = lax.while_loop(cond, body, (x, r, z, p, rz, jnp.asarray(0)))
        return x, k, jnp.sqrt(jnp.sum(r * r)) / jnp.where(bn > 0, bn, 1.0)

    def solve(h, kf, sD, dS, g, r, tol, maxit):
        rhsE = r[4] - g * (D6(h * r[1], 0, dx[0]) + D6(h * r[2], 1, dx[1]) + D6(h * r[3], 2, dx[2]))
        e, its, rel = cg(h, kf, sD, dS, g, rhsE, tol, maxit)
        m = [r[1 + a] - g * gm1 * D6(e, a, dx[a]) for a in range(3)]
        drho = r[0] - g * (D6(m[0], 0, dx[0]) + D6(m[1], 1, dx[1]) + D6(m[2], 2, dx[2]))
        return jnp.stack([drho, m[0], m[1], m[2], e]), its, rel

    return jax.jit(Lac), jax.jit(solve), jax.jit(diagS), jax.jit(S)


class AcFactor:
    """Per step: L_ac at u_n and the factor solve of (I - g (L_ac + K_E)).  ops = production Ops (ops.sc may be None:
    then no heat term)."""

    def __init__(self, ops, un, gamma):
        sc = ops.sc
        dx = tuple(float(d) for d in (sc.dx if sc is not None else ops.S.dx))
        self.gamma = gamma
        Lk = sc.Lk_pure if sc is not None else None
        key = (dx, gamma, Lk is not None)
        if key not in _CACHE:
            _CACHE[key] = make_ops(gamma, dx, Lk)
        self.Lac_f, self.solve_f, self.diagS_f, self.S_f = _CACHE[key]
        rho, p, h = background(un, gamma)
        self.h = h
        if sc is not None:
            Tn = sc.temperature(un)
            self.kf = sc.kappa_faces(Tn)
            self.D = rho * sc.cv
            self.dK_over_D = sc.diagK(self.kf) / self.D
        else:
            self.kf = tuple(jnp.zeros_like(rho) for _ in range(3))
            self.D = rho
            self.dK_over_D = jnp.zeros_like(rho)
        self.sD = jnp.sqrt(self.D)
        self._dS = {}
        self.n_L = 0

    def L(self, v):
        self.n_L += 1
        return self.Lac_f(self.h, v)

    def solve(self, r, g, tol, maxit=3000):
        g = float(g)
        if g not in self._dS:
            self._dS[g] = self.diagS_f(self.h, self.dK_over_D, g)
        x, its, rel = self.solve_f(self.h, self.kf, self.sD, self._dS[g], g, r, jnp.asarray(float(tol)),
                                   jnp.asarray(int(maxit)))
        return x, int(its), float(rel)


_CACHE = {}
