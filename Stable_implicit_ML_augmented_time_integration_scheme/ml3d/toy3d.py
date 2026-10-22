"""ml3d/toy3d.py -- a small synthetic 3-D gas problem with the problem interface of the 3-D scheme (the members of
integrators/rhs/jaxfluids_heat.Prob3D the scheme uses), for laptop tests and the 16^3 end-to-end run when no JAX-Fluids case
context is available.  NOT physics: a test bed with the same structure as the production problem.

State u = (rho, rho u, rho v, rho w, E) on N^3 periodic cells (spacing dx = 1/N), ideal gas (gamma, R), T = (gamma - 1)(E - ke)/(rho R).
  f(u) = - a . grad u  (every field advected with a constant velocity a, 2nd-order central)  +  H(u) e_E
  H(u) = div(kappa(T) grad T)  on the energy row, kappa(T) = kappa0 T^3, face kappa from the face-average temperature
  L(u_P) = the EXACT Jacobian of H at u_P (forward mode), the stiff operator of the scheme (energy row only)
  (I - g dt L) w = v: rows 0..3 are w_i = v_i; the energy row is reduced exactly to
        w_E - g dt (L [0,0,0,0,w_E])_E = v_E + g dt (L [v_0..v_3, 0])_E
  and solved by unpreconditioned GMRES (modified Gram-Schmidt, true relative residual <= 1e-12); a complex shift g
  acts on the real and imaginary parts separately through the real Jacobian (as e6_core does).
Interface: xp, w, f, jvp, hvp (nested JVP), ft, dot, norm, admissible, Lmake -> .apply / .solve(g, v, dt, cycles=None)
-> (w, iterations), solves (records as Prob3D), take(); plus fields() -> ml3d.fields3d.Fields with the SAME kappa(T), so
the nets' diffusivity channel is kappa(T) / (rho c_v) of this problem.  Needs jax (laptop venv or ORCD)."""
import math
import time

import numpy as np

from .fields3d import Fields


class ToyProb3D:
    def __init__(self, N=16, kappa0=0.05, a=(1.0, 0.5, -0.25), gamma=5.0 / 3.0, R=1.0, seed=0, amp=0.1, solve_tol=1e-12,
                 solve_maxit=200):
        import jax
        import jax.numpy as jnp
        jax.config.update('jax_enable_x64', True)
        self.jax, self.jnp, self.xp = jax, jnp, jnp
        self.N, self.kappa0, self.a, self.g_, self.R = int(N), float(kappa0), tuple(float(x) for x in a), float(gamma), float(R)
        self.dx = (1.0 / N,) * 3
        self.cv = R / (gamma - 1.0)
        self.tol, self.maxit = float(solve_tol), int(solve_maxit)
        d = 1.0 / N
        k0, g, Rg = self.kappa0, self.g_, self.R

        def temp(u):
            rho = u[0]
            ke = 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho
            return (g - 1.0) * (u[4] - ke) / (rho * Rg)

        def heat(u):
            T = temp(u)
            out = jnp.zeros_like(T)
            for ax in range(3):
                Tp = jnp.roll(T, -1, ax)
                kf = k0 * (0.5 * (T + Tp)) ** 3
                F = kf * (Tp - T) / d
                out = out + (F - jnp.roll(F, 1, ax)) / d
            return out

        def adv(u):
            out = jnp.zeros_like(u)
            for ax in range(3):
                out = out - self.a[ax] * (jnp.roll(u, -1, ax + 1) - jnp.roll(u, 1, ax + 1)) / (2.0 * d)
            return out

        def f(u):
            return adv(u).at[4].add(heat(u))

        def fheat(u):
            return jnp.zeros_like(u).at[4].set(heat(u))

        self._fpure, self._hpure = f, fheat
        self._f = jax.jit(f)
        self._jv = jax.jit(lambda u, v: jax.jvp(f, (u,), (v,))[1])
        self._hv = jax.jit(lambda u, v, w: jax.jvp(lambda uu: jax.jvp(f, (uu,), (w,))[1], (u,), (v,))[1])
        self._jH = jax.jit(lambda u, v: jax.jvp(fheat, (u,), (v,))[1])
        self._temp = jax.jit(temp)

        def adm(u):
            rho = u[0]
            p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
            return jnp.all(jnp.isfinite(u)) & jnp.all(rho > 0.0) & jnp.all(p > 0.0)
        self._adm = jax.jit(adm)
        self.u0 = self.initial(seed, amp)
        sc = jnp.maximum(jnp.max(jnp.abs(self.u0), axis=(1, 2, 3)), 1e-300)
        self.w = (1.0 / sc).reshape(5, 1, 1, 1) / math.sqrt(5 * N ** 3)
        self._dot = jax.jit(lambda x, y, ww: jnp.sum((ww * ww) * jnp.real(x) * jnp.real(y)))
        self.solves = []
        self.hess_mode = 'nested_jvp'

    def initial(self, seed=0, amp=0.1):
        jnp = self.jnp
        N = self.N
        r = np.random.default_rng(seed)
        x = np.arange(N) / N * 2 * np.pi
        X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
        ph = r.uniform(0, 2 * np.pi, 6)
        rho = 1.0 + amp * np.sin(X + ph[0]) * np.cos(Y + ph[1])
        vel = [amp * np.sin(Y + ph[2]), amp * np.sin(Z + ph[3]), amp * np.cos(X + ph[4])]
        T = 1.0 + 3 * amp * np.cos(Z + ph[5]) * np.sin(X)
        p = rho * self.R * T
        E = p / (self.g_ - 1.0) + 0.5 * rho * sum(v * v for v in vel)
        return jnp.asarray(np.stack([rho, rho * vel[0], rho * vel[1], rho * vel[2], E]))

    # ---- the problem interface
    def f(self, u, t):
        return self._f(u)

    def jvp(self, u, v, t=None):
        return self._jv(u, v)

    def hvp(self, u, v, w, t=None):
        return self._hv(u, v, w)

    def ft(self, u, t):
        return 0.0

    def dot(self, a, b):
        return float(self._dot(a, b, self.w))

    def norm(self, a):
        return math.sqrt(max(self.dot(a, a), 0.0))

    def admissible(self, u):
        return bool(self._adm(u))

    def Lmake(self, u):
        return _ToyL(self, u)

    def take(self):
        s, self.solves = self.solves, []
        return s

    def fields(self):
        k0 = self.kappa0
        return Fields.from_constants(self.g_, self.R, lambda T: k0 * T ** 3, self.dx, w=self.w)

    def h_explicit(self, cfl=0.5):
        """a step of the order of the explicit heat limit (the test's dt unit, the analogue of dt_RK3)"""
        kap = float(self.jnp.max(self.fields().kappa(self.u0)))
        return cfl * min(self.dx) ** 2 / (6.0 * kap)


class _ToyL:
    def __init__(self, prob, uP):
        self.p, self.uP = prob, uP

    def apply(self, v):
        jnp = self.p.jnp
        if jnp.iscomplexobj(v):
            return self.p._jH(self.uP, jnp.real(v)) + 1j * self.p._jH(self.uP, jnp.imag(v))
        return self.p._jH(self.uP, v)

    def solve(self, g, v, dt, cycles=None):
        jnp = self.p.jnp
        t1 = time.perf_counter()
        cz = isinstance(g, complex) or jnp.iscomplexobj(v)
        dtype = jnp.complex128 if cz else jnp.float64
        v = v.astype(dtype)
        gd = complex(g) * dt if cz else float(g) * dt
        v4 = v.at[4].set(0.0)
        rhs = v[4] + gd * self.apply(v4)[4]

        def A(wE):
            return wE - gd * self.apply(jnp.zeros_like(v).at[4].set(wE))[4]
        wE, its, rel = _gmres(jnp, A, rhs, self.p.tol, self.p.maxit)
        y = v.at[4].set(wE)
        self.p.solves.append({'g': 'c' if (isinstance(g, complex) and g.imag != 0.0) else 'r', 'vcycles': int(its),
                              'rel_true': rel, 'nB': its + 1, 'fixed': False, 'wall_s': time.perf_counter() - t1})
        return y, int(its)


def _gmres(jnp, A, b, tol, maxit):
    """unpreconditioned GMRES, no restart, MGS with one re-orthogonalisation; stops on the TRUE relative residual"""
    bn = float(jnp.sqrt(jnp.real(jnp.vdot(b, b))))
    if bn == 0.0:
        return jnp.zeros_like(b), 0, 0.0
    V = [b / bn]
    H = np.zeros((maxit + 1, maxit), dtype=complex)
    g = np.zeros(maxit + 1, dtype=complex)
    g[0] = bn
    x = jnp.zeros_like(b)
    for k in range(maxit):
        w = A(V[k])
        for _ in range(2):
            for i in range(k + 1):
                hik = complex(jnp.vdot(V[i], w))
                H[i, k] += hik
                w = w - hik * V[i]
        H[k + 1, k] = float(jnp.sqrt(jnp.real(jnp.vdot(w, w))))
        y = np.linalg.lstsq(H[:k + 2, :k + 1], g[:k + 2], rcond=None)[0]
        est = float(np.linalg.norm(g[:k + 2] - H[:k + 2, :k + 1] @ y)) / bn
        if est <= 0.5 * tol or H[k + 1, k] == 0.0 or k == maxit - 1:
            x = sum(complex(yi) * vi for yi, vi in zip(y, V[:k + 1]))
            if not jnp.iscomplexobj(b):
                x = jnp.real(x)
            r = b - A(x)
            rel = float(jnp.sqrt(jnp.real(jnp.vdot(r, r)))) / bn
            return x, k + 1, rel
        V.append(w / H[k + 1, k])
    return x, maxit, float('nan')
