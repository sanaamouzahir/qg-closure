"""v2_toy.py -- a small JAX problem with the 3-D problem's STRUCTURE (5 conserved fields on an n^3 periodic grid; the
implicit L = the heat Jacobian, non-zero only in the energy row, depending on rho and E), the Prob3D / L3D surface rhem3
uses (f, jvp, hvp, ft, dot, norm, admissible, Lmake -> apply / solve / solve_x0 / solve_tx / dS, _jG), dense solves.
Laptop tests only (v2 tests run the REAL rhem3 / hermlocked / eq_arms / features modules on it)."""
import math

import numpy as np


def make(n=6, kappa=0.05, seed=0, adv=0.3):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    dx = 2 * math.pi / n

    def lap(a):
        out = 0.0
        for ax in (-3, -2, -1):
            out = out + (jnp.roll(a, 1, ax) - 2 * a + jnp.roll(a, -1, ax)) / dx ** 2
        return out

    def ddx(a, ax):
        return (jnp.roll(a, -1, ax) - jnp.roll(a, 1, ax)) / (2 * dx)

    def Gheat(u):                                        # heat part: only the energy row
        T = u[4] / u[0]
        return jnp.zeros_like(u).at[4].set(kappa * lap(T + 0.1 * T ** 3))

    def Adv(u):                                          # explicit part (all rows)
        vx = u[1] / u[0]
        return -adv * jnp.stack([ddx(u[i] * vx, -3) for i in range(5)])

    f = jax.jit(lambda u: Gheat(u) + Adv(u))
    jG = jax.jit(lambda uP, v: jax.jvp(Gheat, (uP,), (v,))[1])
    jC = jax.jit(lambda u, v: jax.jvp(lambda x: Gheat(x) + Adv(x), (u,), (v,))[1])
    hv = jax.jit(lambda u, v, w: jax.jvp(lambda uu: jax.jvp(lambda x: Gheat(x) + Adv(x), (uu,), (w,))[1], (u,), (v,))[1])

    def Lmat(uP):
        m = uP.size
        J = jax.jacfwd(lambda v: jG(uP, v.reshape(uP.shape)).reshape(-1))(jnp.zeros(m))
        return J

    class ToyL(object):
        def __init__(self, p, uP):
            self.p, self.uP, self.dS = p, uP, {}
            p.ops.un = uP                                # SHARED STATE, as L3D.__init__ (prob.ops.un = uP)
            p.n_heat_jvp_in_solves += 1

        @property
        def M(self):
            return Lmat(self.p.ops.un)                   # read at solve time, as EnergyRow.coupling reads ops.un

        def apply(self, v):
            if jnp.iscomplexobj(v):
                return jG(self.uP, jnp.real(v)) + 1j * jG(self.uP, jnp.imag(v))
            return jG(self.uP, v)

        def _solve(self, g, v, dt):
            self.dS[(complex(g), float(dt))] = True
            A = jnp.eye(self.M.shape[0]) - g * dt * self.M
            cz = isinstance(g, complex) or jnp.iscomplexobj(v)
            b = v.reshape(-1).astype(jnp.complex128 if cz else jnp.float64)
            return jnp.linalg.solve(A.astype(b.dtype), b).reshape(v.shape)

        def _rec(self, kind, tol=None, warm=False):
            r = {"g": kind, "vcycles": 1, "rel_true": 0.0, "nB": 1, "fixed": False, "wall_s": 0.0, "warm": warm,
                 "warm_used": warm, "nA_r0": int(warm)}
            if tol is not None:
                r["tol"] = tol
            self.p.solves.append(r)

        def solve(self, g, v, dt, cycles=None):
            self._rec("c" if isinstance(g, complex) else "r")
            return self._solve(g, v, dt), 1

        def solve_x0(self, g, v, dt, x0=None):
            self._rec("c" if isinstance(g, complex) else "r", warm=x0 is not None)
            return self._solve(g, v, dt), 1

        def solve_tx(self, g, v, dt, tol, x0=None, warm=False):
            self._rec("c" if isinstance(g, complex) else "r", float(tol), warm=bool(warm and x0 is not None))
            return self._solve(g, v, dt), 1

    class ToyProb(object):
        xp = jnp

        def __init__(self):
            import types
            self.solves = []
            self.ops = types.SimpleNamespace(un=None, force_exact_5field=False)
            self.n_heat_jvp_in_solves = 0
            self._jG = jG
            self.n, self.dxs = n, (dx, dx, dx)

        def f(self, u, t=None):
            return f(u)

        def jvp(self, u, v, t=None):
            return jC(u, v)

        def hvp(self, u, v, w, t=None):
            return hv(u, v, w)

        def ft(self, u, t):
            return 0.0

        def dot(self, a, b):
            return float(jnp.sum(jnp.real(a) * jnp.real(b)))

        def norm(self, a):
            return math.sqrt(max(self.dot(a, a), 0.0))

        def admissible(self, u):
            return bool(jnp.all(jnp.isfinite(u)) & jnp.all(u[0] > 0))

        def Lmake(self, u):
            return ToyL(self, u)

        def take(self):
            s, self.solves = self.solves, []
            return s

    def solve(g, uP, y, h):
        return ToyL(ToyProb(), uP)._solve(g, y, h)

    def solve_T(gT, uP, b, h):
        M = Lmat(uP)
        A = jnp.eye(M.shape[0]) - gT * h * M.T
        cz = isinstance(gT, complex) or jnp.iscomplexobj(b)
        bb = b.reshape(-1).astype(jnp.complex128 if cz else jnp.float64)
        return jnp.linalg.solve(A.astype(bb.dtype), bb).reshape(b.shape)

    def kappa_field(u):
        T = u[4] / u[0]
        return kappa * (1.0 + 0.3 * T ** 2)

    rng = np.random.default_rng(seed)
    x = np.arange(n) * dx
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")

    def state(ph):
        rho = 1.0 + 0.1 * np.sin(X + ph) * np.cos(Y)
        mx = 0.2 * np.cos(Z + ph)
        my = 0.1 * np.sin(X)
        mz = 0.05 * np.cos(Y + 2 * ph)
        E = 2.5 + 0.2 * np.cos(X + Y + ph) + 0.05 * rng.standard_normal(X.shape) * 0
        return jnp.asarray(np.stack([rho, mx, my, mz, E]))

    def history(h, t=1.0):
        uq, um, un = state(0.0), state(h * 0.7), state(2 * h * 0.7)
        S = dict(u=un, um=um, uq=uq, f=f(un), fm=f(um), fq=f(uq), t=t)
        S["Jf"] = jC(un, S["f"])
        return S

    return dict(Prob=ToyProb, f=f, jG=jG, jC=jC, solve=solve, solve_T=solve_T, kappa=kappa_field, state=state,
                history=history, dx=(dx, dx, dx), Lmat=Lmat)


def ops_of(T, gamma=1.4, prob=None):
    """the toy's Ops; prob given = solves through THAT problem's shared state, under v2_guard.guarded (as Ops3D)"""
    import v2_unroll as U
    if prob is None:
        return U.Ops(T["f"], T["jG"], T["solve"], T["solve_T"], w=None, kappa=T["kappa"], gamma=gamma, dx=T["dx"])
    from v2_guard import guarded

    def solve(g, uP, y, h):
        with guarded(prob):
            return prob.Lmake(uP)._solve(g, y, h)

    def solve_T(gT, uP, b, h):
        with guarded(prob):
            prob.Lmake(uP)
            return T["solve_T"](gT, uP, b, h)
    return U.Ops(T["f"], T["jG"], solve, solve_T, w=None, kappa=T["kappa"], gamma=gamma, dx=T["dx"])
